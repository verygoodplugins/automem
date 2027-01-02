from __future__ import annotations

from dataclasses import dataclass
from threading import Event, Lock, Thread
from time import sleep
from typing import Any, Callable, Optional

from automem.embedding.provider_init import embedding_provider_is_outdated
from automem.embedding.provider_init import (
    init_embedding_provider as _init_embedding_provider_runtime,
)
from automem.embedding.provider_init import reselect_embedding_provider
from automem.service_runtime import get_memory_graph as _get_memory_graph_runtime
from automem.service_runtime import get_qdrant_client as _get_qdrant_client_runtime
from automem.service_runtime import init_openai as _init_openai_runtime
from automem.stores.runtime_clients import (
    ensure_qdrant_collection as _ensure_qdrant_collection_runtime,
)
from automem.stores.runtime_clients import init_falkordb as _init_falkordb_runtime
from automem.stores.runtime_clients import init_qdrant as _init_qdrant_runtime

# After a late Qdrant connection, requests wait this long for a matching provider. Loading a
# local model from the cache usually fits in, downloading one does not.
PROVIDER_WAIT_SECONDS = 5.0
# Pause before a failed choice is repeated.
RESELECT_RETRY_SECONDS = 60.0
# Pause before missing vectors are repaired. The request that connected may still be storing a
# vector that its caller sent, and the worker may be failing with the old provider.
REPAIR_DELAY_SECONDS = 2.0


@dataclass(frozen=True)
class ServiceRuntimeBindings:
    init_openai: Callable[[], None]
    init_embedding_provider: Callable[[], None]
    init_falkordb: Callable[[], None]
    init_qdrant: Callable[[], None]
    ensure_qdrant_collection: Callable[[], None]
    get_memory_graph: Callable[[], Any]
    get_qdrant_client: Callable[[], Any]


def create_service_runtime(
    *,
    get_state_fn: Callable[[], Any],
    logger: Any,
    openai_cls: Any,
    get_env_fn: Callable[[str], str | None],
    vector_size_config_fn: Callable[[], int],
    embedding_model_fn: Callable[[], str],
    falkordb_cls: Any,
    graph_name: str,
    falkordb_port: int,
    qdrant_client_cls: Any,
    collection_name: str,
    get_effective_vector_size_fn: Callable[[], int],
    vector_params_cls: Any,
    hnsw_config_diff_cls: Any,
    distance_enum: Any,
    payload_schema_type_enum: Any,
    get_init_falkordb_fn: Callable[[], Callable[[], None]],
    get_init_qdrant_fn: Callable[[], Callable[[], None]],
    run_sync_check_fn: Optional[Callable[[], None]] = None,
    thread_cls: Any = Thread,
) -> ServiceRuntimeBindings:
    def init_openai() -> None:
        _init_openai_runtime(
            state=get_state_fn(),
            logger=logger,
            openai_cls=openai_cls,
            get_env_fn=get_env_fn,
        )

    provider_init_lock = Lock()

    def init_embedding_provider() -> None:
        # A cold multi-query request can otherwise load several copies of a
        # local embedding model. The initializer rechecks the cache under lock.
        with provider_init_lock:
            _init_embedding_provider_runtime(
                state=get_state_fn(),
                logger=logger,
                vector_size_config=vector_size_config_fn(),
                embedding_model=embedding_model_fn(),
            )
        if embedding_provider_is_outdated(get_state_fn()):
            recovery = start_late_qdrant_recovery()
            if not recovery.wait(timeout=PROVIDER_WAIT_SECONDS):
                # It takes long, so later requests need not find that out again.
                recovery.set()

    def init_falkordb() -> None:
        _init_falkordb_runtime(
            state=get_state_fn(),
            logger=logger,
            falkordb_cls=falkordb_cls,
            graph_name=graph_name,
            falkordb_port=falkordb_port,
        )

    def ensure_qdrant_collection() -> None:
        _ensure_qdrant_collection_runtime(
            state=get_state_fn(),
            logger=logger,
            collection_name=collection_name,
            vector_size_config=vector_size_config_fn(),
            get_effective_vector_size_fn=get_effective_vector_size_fn,
            vector_params_cls=vector_params_cls,
            hnsw_config_diff_cls=hnsw_config_diff_cls,
            distance_enum=distance_enum,
            payload_schema_type_enum=payload_schema_type_enum,
        )

    def init_qdrant() -> None:
        state = get_state_fn()
        was_connected = state.qdrant is not None
        _init_qdrant_runtime(
            state=state,
            logger=logger,
            qdrant_client_cls=qdrant_client_cls,
            ensure_collection_fn=ensure_qdrant_collection,
        )
        # Startup connects to Qdrant before it chooses a provider, so a provider that is
        # already there means that Qdrant was late.
        if not was_connected and state.qdrant is not None and state.embedding_provider is not None:
            start_late_qdrant_recovery()

    recovery_start_lock = Lock()

    def start_late_qdrant_recovery() -> Event:
        """Recover in the background, because any request can connect, also /health."""
        state = get_state_fn()
        with recovery_start_lock:
            if state.embedding_provider_recovery is not None:
                return state.embedding_provider_recovery
            recovery = state.embedding_provider_recovery = Event()
        thread_cls(target=lambda: recover_from_late_qdrant(state, recovery), daemon=True).start()
        return recovery

    def recover_from_late_qdrant(state: Any, recovery: Event) -> None:
        """Do what startup could not do without Qdrant."""
        try:
            while not reselect_embedding_provider(
                state=state, logger=logger, embedding_model=embedding_model_fn()
            ):
                recovery.set()
                sleep(RESELECT_RETRY_SECONDS)
            recovery.set()
            # Memories stored without Qdrant were not queued for a vector, and others used up
            # their attempts while no provider fitted. Queue them now and not at the next
            # hourly check. No sync worker means no auto-repair.
            if run_sync_check_fn is not None and state.sync_thread is not None:
                sleep(REPAIR_DELAY_SECONDS)
                run_sync_check_fn()
        except Exception:
            logger.exception("Recovery after a late Qdrant connection failed")
        finally:
            recovery.set()
            state.embedding_provider_recovery = None

    def get_memory_graph() -> Any:
        return _get_memory_graph_runtime(
            state=get_state_fn(),
            init_falkordb_fn=lambda: get_init_falkordb_fn()(),
        )

    def get_qdrant_client() -> Any:
        return _get_qdrant_client_runtime(
            state=get_state_fn(),
            init_qdrant_fn=lambda: get_init_qdrant_fn()(),
        )

    return ServiceRuntimeBindings(
        init_openai=init_openai,
        init_embedding_provider=init_embedding_provider,
        init_falkordb=init_falkordb,
        init_qdrant=init_qdrant,
        ensure_qdrant_collection=ensure_qdrant_collection,
        get_memory_graph=get_memory_graph,
        get_qdrant_client=get_qdrant_client,
    )
