import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.support import isolation  # noqa: E402 - needs the path above

# First, because automem.config reads its settings when it is imported.
isolation.install()


def _install_falkordb_stub() -> None:
    module = ModuleType("falkordb")

    class FalkorDB:  # pragma: no cover - simple stub
        def __init__(self, *args, **kwargs):
            pass

        def select_graph(self, name: str) -> SimpleNamespace:
            def _noop_query(*args, **kwargs):
                return SimpleNamespace(result_set=[])

            return SimpleNamespace(query=_noop_query)

    module.FalkorDB = FalkorDB
    sys.modules.setdefault("falkordb", module)


def _install_qdrant_stub() -> None:
    client_module = ModuleType("qdrant_client")

    class QdrantClient:  # pragma: no cover - simple stub
        def __init__(self, *args, **kwargs):
            self._collections = []

        def get_collections(self):
            return SimpleNamespace(collections=self._collections)

        def create_collection(self, *args, **kwargs):
            self._collections.append(
                SimpleNamespace(name=kwargs.get("collection_name", "memories"))
            )

        def upsert(self, *args, **kwargs):
            return None

        def search(self, *args, **kwargs):
            return []

        def delete(self, *args, **kwargs):
            return None

    client_module.QdrantClient = QdrantClient
    sys.modules.setdefault("qdrant_client", client_module)

    models_module = ModuleType("qdrant_client.models")

    class Distance:
        COSINE = "Cosine"

    class VectorParams:
        def __init__(self, size: int, distance: str, on_disk=None):
            self.size = size
            self.distance = distance
            self.on_disk = on_disk

    class OptimizersConfigDiff:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    class HnswConfigDiff:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    class PointStruct:
        def __init__(self, id, vector, payload):
            self.id = id
            self.vector = vector
            self.payload = payload

    class MatchAny:
        def __init__(self, any):
            self.any = any

    class MatchValue:
        def __init__(self, value):
            self.value = value

    class MatchExcept:
        def __init__(self, **kwargs):
            self.except_values = kwargs["except"]

    class FieldCondition:
        def __init__(self, key: str, match=None, values_count=None):
            self.key = key
            self.match = match
            self.values_count = values_count

    class HasIdCondition:
        def __init__(self, has_id):
            self.has_id = has_id

    class PayloadField:
        def __init__(self, key: str):
            self.key = key

    class IsEmptyCondition:
        def __init__(self, is_empty):
            self.is_empty = is_empty

    class ValuesCount:
        def __init__(self, gte=None, lte=None):
            self.gte = gte
            self.lte = lte

    class Filter:
        def __init__(self, must=None, should=None, must_not=None):
            self.must = must or []
            self.should = should or []
            self.must_not = must_not or []

    class PointIdsList:
        def __init__(self, points):
            self.points = points

    models_module.Distance = Distance
    models_module.VectorParams = VectorParams
    models_module.OptimizersConfigDiff = OptimizersConfigDiff
    models_module.HnswConfigDiff = HnswConfigDiff
    models_module.PointStruct = PointStruct
    models_module.MatchAny = MatchAny
    models_module.MatchValue = MatchValue
    models_module.MatchExcept = MatchExcept
    models_module.FieldCondition = FieldCondition
    models_module.HasIdCondition = HasIdCondition
    models_module.PayloadField = PayloadField
    models_module.IsEmptyCondition = IsEmptyCondition
    models_module.ValuesCount = ValuesCount
    models_module.Filter = Filter
    models_module.PointIdsList = PointIdsList
    sys.modules.setdefault("qdrant_client.models", models_module)


def _install_openai_stub() -> None:
    module = ModuleType("openai")

    class _Embeddings:
        def create(self, *args, **kwargs):  # pragma: no cover - deterministic stub
            raise RuntimeError("OpenAI client not configured")

    class _Completions:
        def create(self, *args, **kwargs):  # pragma: no cover - deterministic stub
            # Return a mock response for chat completions
            from types import SimpleNamespace

            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"type": "Context", "confidence": 0.7}')
                    )
                ]
            )

    class _Chat:
        def __init__(self):
            self.completions = _Completions()

    class OpenAI:  # pragma: no cover - simple stub
        def __init__(self, *args, **kwargs):
            self.embeddings = _Embeddings()
            self.chat = _Chat()

    module.OpenAI = OpenAI
    sys.modules.setdefault("openai", module)


if "falkordb" not in sys.modules:
    _install_falkordb_stub()

if "qdrant_client" not in sys.modules:
    _install_qdrant_stub()

if "openai" not in sys.modules:
    _install_openai_stub()


from tests.support.fake_graph import FakeGraph  # noqa: E402 - after stubs installed


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item):
    opt_in = any(item.get_closest_marker(name) for name in ("integration", "live"))
    with isolation.settings_for_test(opt_in=opt_in):
        return (yield)


@pytest.fixture(autouse=True)
def fail_on_outside_calls():
    """Fail a test that called another machine, even if the code under test hid the error."""
    yield
    calls = isolation.take_outside_calls()
    if calls:
        pytest.fail(f"Outside calls: {', '.join(calls)}", pytrace=False)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Fail the run for calls that no test could be failed for, such as late threads."""
    calls = isolation.take_outside_calls()
    if calls:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print(f"\nOutside calls after the last check: {', '.join(calls)}")


@pytest.fixture()
def dummy_graph() -> FakeGraph:
    """Provide a fresh FakeGraph for tests that need a simple graph mock."""
    return FakeGraph()


@pytest.fixture()
def seeded_enrichment_graph() -> FakeGraph:
    """Provide a FakeGraph pre-seeded with enrichment fixture data."""
    return FakeGraph(seed_enrichment_fixture=True)


def pytest_collection_modifyitems(  # pragma: no cover - collection-time behavior
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    del config
    for item in items:
        marker_names = {marker.name for marker in item.iter_markers()}
        nodeid = item.nodeid.replace("\\\\", "/")

        # Benchmark and long-running suites are opt-in live tests.
        if "tests/benchmarks/" in nodeid and "live" not in marker_names:
            item.add_marker(pytest.mark.live)
            marker_names.add("live")

        # Any unclassified test defaults to unit.
        if (
            "unit" not in marker_names
            and "integration" not in marker_names
            and "live" not in marker_names
        ):
            item.add_marker(pytest.mark.unit)


def pytest_report_header(config):  # pragma: no cover - cosmetic output
    msgs = []
    if not os.getenv("AUTOMEM_RUN_INTEGRATION_TESTS"):
        msgs.append("Integration tests: disabled (set AUTOMEM_RUN_INTEGRATION_TESTS=1 to enable).")
    else:
        base = os.getenv("AUTOMEM_TEST_BASE_URL", "http://localhost:8001")
        msgs.append(f"Integration tests: enabled (base_url={base}).")
        if base.startswith("http://localhost") or base.startswith("http://127.0.0.1"):
            if os.getenv("AUTOMEM_START_DOCKER") == "1":
                msgs.append("Docker: will start via 'docker compose up -d'.")
        else:
            if os.getenv("AUTOMEM_ALLOW_LIVE") == "1":
                msgs.append("Live mode: enabled (AUTOMEM_ALLOW_LIVE=1). Use with caution.")
            else:
                msgs.append(
                    "Live mode: blocked (set AUTOMEM_ALLOW_LIVE=1 to run against non-local endpoints)."
                )
    return "\n".join(msgs)
