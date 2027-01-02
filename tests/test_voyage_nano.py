"""The Nano opt-in only affects queries against the supported Voyage index."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from automem.embedding.voyage import VoyageEmbeddingProvider
from automem.embedding.voyage_nano import NanoQueries, _install


def provider(**options):
    return VoyageEmbeddingProvider(api_key="test-key", **{"query_input_type": "query", **options})


@pytest.mark.parametrize(
    "flag,options",
    [
        ("0", {}),
        ("1", {"model": "voyage-3"}),
        ("1", {"dimension": 512}),
        ("1", {"query_input_type": None}),
    ],
)
def test_inactive_or_incompatible_uses_hosted_queries(flag, options, monkeypatch):
    monkeypatch.setenv("VOYAGE_NANO_QUERIES", flag)
    with patch("automem.embedding.voyage_nano.NanoQueries") as nano, provider(**options) as p:
        p._make_request = Mock(return_value=[[1]])
        assert p.generate_query_embedding("question") == [1]
        nano.assert_not_called()


def test_only_query_uses_local_model(monkeypatch):
    monkeypatch.setenv("VOYAGE_NANO_QUERIES", "1")
    with patch("automem.embedding.voyage_nano.NanoQueries") as nano, provider() as p:
        p._make_request = Mock(return_value=[[2]])
        nano.return_value.embed.return_value = [1]
        assert p.generate_query_embedding("question") == [1]
        p._make_request.assert_not_called()
        assert p.generate_embedding("document") == [2]
        assert p._make_request.call_args.args == (["document"],)
        assert p.generate_embeddings_batch(["batch"]) == [[2]]
        p._make_request.assert_called_with(["batch"])
        nano.return_value.embed.assert_called_once_with("question")
        assert p.provider_name() == "voyage:voyage-4"


@pytest.mark.parametrize("failure", ["load", "inference", "busy"])
def test_failed_nano_uses_normal_hosted_query(monkeypatch, failure):
    monkeypatch.setenv("VOYAGE_NANO_QUERIES", "1")
    with patch("automem.embedding.voyage_nano.NanoQueries") as nano:
        if failure == "load":
            nano.side_effect = OSError
        elif failure == "inference":
            nano.return_value.embed.side_effect = RuntimeError
        else:
            nano.return_value.embed.return_value = None
        with provider() as p:
            p._make_request = Mock(return_value=[[2]])
            assert p.generate_query_embedding("question") == [2]
            p._make_request.assert_called_once()
            assert p._make_request.call_args.args == (["question"],)
            assert p._make_request.call_args.kwargs["input_type"] == "query"


def test_nano_uses_query_prefix_and_normalizes_after_dimension_cut():
    from threading import BoundedSemaphore

    nano = NanoQueries.__new__(NanoQueries)
    nano.slots = BoundedSemaphore(1)
    nano.tokenizer = Mock()
    nano.tokenizer.encode.return_value = SimpleNamespace(ids=[1, 2], attention_mask=[1, 1])
    nano.session = Mock()
    output = np.zeros((1, 2048))
    output[0, [0, 1, 1024]] = [3, 4, 17]
    nano.session.run.return_value = [output]
    result = nano.embed("sky")
    nano.tokenizer.encode.assert_called_once_with(
        "Represent the query for retrieving supporting documents: sky"
    )
    assert result == [0.6, 0.8] + [0.0] * 1022
    with nano.slots:
        assert nano.embed("busy") is None
    assert nano.embed("x" * 2049) is None
    nano.tokenizer.encode.return_value = SimpleNamespace(ids=[1] * 513)
    assert nano.embed("tokens") is None
    nano.session.run.assert_called_once()


@pytest.mark.parametrize("bad", [np.zeros((1, 2048)), np.full((1, 2048), np.nan), np.ones((1, 1))])
def test_bad_output_releases_capacity(bad):
    from threading import BoundedSemaphore

    nano = NanoQueries.__new__(NanoQueries)
    nano.slots = BoundedSemaphore(1)
    nano.tokenizer = Mock()
    nano.tokenizer.encode.return_value = SimpleNamespace(ids=[1], attention_mask=[1])
    nano.session = Mock()
    nano.session.run.return_value = [bad]
    with pytest.raises(ValueError):
        nano.embed("sky")
    assert nano.slots.acquire(blocking=False)


def test_build_rejects_modified_artifact(tmp_path):
    with patch("requests.get") as get:
        get.return_value.__enter__.return_value.iter_content.return_value = [b"invalid"]
        with pytest.raises(ValueError, match="digest"):
            _install(tmp_path)
    assert not list(tmp_path.iterdir())
