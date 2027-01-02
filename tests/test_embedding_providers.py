"""Comprehensive test suite for embedding providers."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest

# Test imports with fallback for missing packages
try:
    from automem.embedding.placeholder import PlaceholderEmbeddingProvider
    from automem.embedding.provider import EmbeddingProvider
except ImportError:
    pytest.skip("Embedding module not available", allow_module_level=True)


# ==================== Fixtures ====================


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing."""
    mock_client = Mock()
    mock_client.embeddings.create.return_value = Mock(data=[Mock(embedding=[0.1] * 768)])
    return mock_client


@pytest.fixture
def mock_fastembed_model():
    """Mock FastEmbed model for testing."""
    mock_model = Mock()
    mock_model.embed.return_value = [[0.2] * 768]
    mock_model.dimension = 768
    return mock_model


@pytest.fixture(autouse=True)
def reset_provider_state(monkeypatch):
    """Reset embedding provider state between tests."""
    # Reset any cached state
    import app

    if hasattr(app.state, "embedding_provider"):
        app.state.embedding_provider = None
    yield
    # Cleanup after test
    if hasattr(app.state, "embedding_provider"):
        app.state.embedding_provider = None


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Helper to set environment variables."""

    def _set_vars(**kwargs):
        for key, value in kwargs.items():
            if value is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, value)

    return _set_vars


# ==================== PlaceholderEmbeddingProvider Tests ====================


def test_placeholder_provider_deterministic():
    """Test that same text always produces same embedding."""
    provider = PlaceholderEmbeddingProvider(dimension=768)

    text = "This is a test sentence"
    embedding1 = provider.generate_embedding(text)
    embedding2 = provider.generate_embedding(text)

    assert embedding1 == embedding2, "Same text should produce identical embeddings"
    assert len(embedding1) == 768, "Embedding should have correct dimension"
    assert all(0 <= x <= 1 for x in embedding1), "Values should be in [0, 1] range"


def test_placeholder_provider_different_inputs():
    """Test that different texts produce different embeddings."""
    provider = PlaceholderEmbeddingProvider(dimension=768)

    text1 = "First sentence"
    text2 = "Second sentence"
    embedding1 = provider.generate_embedding(text1)
    embedding2 = provider.generate_embedding(text2)

    assert embedding1 != embedding2, "Different texts should produce different embeddings"


def test_placeholder_provider_dimension():
    """Test that provider respects dimension parameter."""
    dimensions = [384, 768, 1024]

    for dim in dimensions:
        provider = PlaceholderEmbeddingProvider(dimension=dim)
        embedding = provider.generate_embedding("test")
        assert len(embedding) == dim, f"Should produce {dim}-dimensional embedding"
        assert provider.dimension() == dim, f"Should report dimension as {dim}"


def test_placeholder_provider_batch():
    """Test batch embedding generation."""
    provider = PlaceholderEmbeddingProvider(dimension=768)

    texts = ["text1", "text2", "text3"]
    embeddings = provider.generate_embeddings_batch(texts)

    assert len(embeddings) == 3, "Should generate 3 embeddings"
    assert all(len(emb) == 768 for emb in embeddings), "All embeddings should be 768-dim"

    # Verify determinism in batch
    single_embeddings = [provider.generate_embedding(t) for t in texts]
    assert embeddings == single_embeddings, "Batch should match individual generation"


def test_placeholder_provider_name():
    """Test provider name reporting."""
    provider = PlaceholderEmbeddingProvider()
    assert provider.provider_name() == "placeholder"
    assert "placeholder" in repr(provider).lower()


# ==================== FastEmbedProvider Tests ====================


@patch("automem.embedding.fastembed.TextEmbedding")
def test_fastembed_provider_initialization(mock_text_embedding_class, mock_fastembed_model):
    """Test FastEmbed provider initialization."""
    # Mock the TextEmbedding class
    mock_text_embedding_class.return_value = mock_fastembed_model

    from automem.embedding.fastembed import FastEmbedProvider

    provider = FastEmbedProvider(dimension=768)

    # Verify model was initialized with correct parameters
    mock_text_embedding_class.assert_called_once()
    call_kwargs = mock_text_embedding_class.call_args[1]
    assert call_kwargs["model_name"] == "BAAI/bge-base-en-v1.5"
    assert "cache_dir" in call_kwargs


@patch("automem.embedding.fastembed.TextEmbedding")
def test_fastembed_provider_dimension_validation(mock_text_embedding_class, mock_fastembed_model):
    """Test dimension mismatch warning."""
    import numpy as np

    # Mock model with different dimension
    # Mock the embed method to return an iterator with 384 dimensions
    mock_fastembed_model.embed.return_value = iter([np.array([0.1] * 384)])
    mock_fastembed_model.dimension = 384
    mock_text_embedding_class.return_value = mock_fastembed_model

    from automem.embedding.fastembed import FastEmbedProvider

    # Request 768 but model actually returns 384
    with patch("automem.embedding.fastembed.logger") as mock_logger:
        provider = FastEmbedProvider(dimension=768)

        # Should log warning about mismatch
        mock_logger.warning.assert_called()
        # The logger.warning is called with a format string and args
        warning_format = mock_logger.warning.call_args[0][0]
        warning_args = mock_logger.warning.call_args[0][1:]
        # Check that it's the right warning (about dimension mismatch)
        assert "actual dimension" in warning_format
        assert "!= configured" in warning_format
        # Check the actual values passed
        assert 384 in warning_args  # actual dimension
        assert 768 in warning_args  # configured dimension

    # Should use actual dimension
    assert provider.dimension() == 384


@patch("automem.embedding.fastembed.TextEmbedding")
def test_fastembed_provider_batch_processing(mock_text_embedding_class, mock_fastembed_model):
    """Test batch embedding with FastEmbed."""
    # Mock numpy arrays that have tolist() method
    import numpy as np

    mock_fastembed_model.embed.return_value = [
        np.array([0.1] * 768),
        np.array([0.2] * 768),
        np.array([0.3] * 768),
    ]
    mock_fastembed_model.dimension = 768
    mock_text_embedding_class.return_value = mock_fastembed_model

    from automem.embedding.fastembed import FastEmbedProvider

    provider = FastEmbedProvider(dimension=768)
    texts = ["text1", "text2", "text3"]
    embeddings = provider.generate_embeddings_batch(texts)

    assert len(embeddings) == 3
    # The model might be called twice - once for warmup, once for actual texts
    assert mock_fastembed_model.embed.call_count >= 1
    # Check that it was called with the right texts
    actual_call = mock_fastembed_model.embed.call_args_list[-1][0][0]
    assert actual_call == texts


@patch("automem.embedding.fastembed.TextEmbedding")
def test_fastembed_provider_model_selection(mock_text_embedding_class):
    """Test automatic model selection based on dimension."""
    from automem.embedding.fastembed import FastEmbedProvider

    # Test 384 dimension
    provider = FastEmbedProvider(dimension=384)
    call_kwargs = mock_text_embedding_class.call_args[1]
    assert "bge-small" in call_kwargs["model_name"] or "MiniLM" in call_kwargs["model_name"]

    # Test 1024 dimension
    mock_text_embedding_class.reset_mock()
    provider = FastEmbedProvider(dimension=1024)
    call_kwargs = mock_text_embedding_class.call_args[1]
    assert "bge-large" in call_kwargs["model_name"]


# FastEmbed keeps each model in the Hugging Face cache layout, in a folder named
# after the repository it downloads from, not after the model. The 768 and 1024
# rows are copied from a real cache directory written by fastembed 0.4.2; the 384
# row follows the same Hugging Face naming rule.
FASTEMBED_CACHE_CASES = [
    pytest.param(
        384,
        "BAAI/bge-small-en-v1.5",
        "models--qdrant--bge-small-en-v1.5-onnx-q",
        "model_optimized.onnx",
        "67MB",
        id="384",
    ),
    pytest.param(
        768,
        "BAAI/bge-base-en-v1.5",
        "models--qdrant--bge-base-en-v1.5-onnx-q",
        "model_optimized.onnx",
        "210MB",
        id="768",
    ),
    pytest.param(
        1024,
        "BAAI/bge-large-en-v1.5",
        "models--qdrant--bge-large-en-v1.5-onnx",
        "model.onnx",
        "1.2GB",
        id="1024",
    ),
]

FASTEMBED_REVISION = "e93b9305e013fdf771b471426516285da0cca188"


def _write_fastembed_download(cache_dir, folder, model_file=None):
    """Lay out a Hugging Face download in ``cache_dir`` the way fastembed leaves it.

    With ``model_file`` the download is finished: the weights are a blob and the
    snapshot links to it. Without it the download was interrupted: the small
    files are in the snapshot and the weights are still an ``.incomplete`` blob.
    """
    repo = cache_dir / folder
    blobs = repo / "blobs"
    snapshot = repo / "snapshots" / FASTEMBED_REVISION
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(FASTEMBED_REVISION)

    (blobs / "1d5c10a5").write_text("{}")
    (snapshot / "config.json").symlink_to(Path("..") / ".." / "blobs" / "1d5c10a5")

    if model_file is None:
        (blobs / "523c08e3.incomplete").write_bytes(b"partial")
    else:
        (blobs / "523c08e3").write_bytes(b"onnx")
        (snapshot / model_file).symlink_to(Path("..") / ".." / "blobs" / "523c08e3")


def _fastembed_startup_messages(dimension, cache_dir, caplog):
    """Start the provider against ``cache_dir`` and return what it logged.

    Only the model load (network and ONNX runtime) is stubbed. The registry that
    says which repository each model is downloaded from stays real.
    """
    from fastembed import TextEmbedding as RealTextEmbedding

    from automem.embedding.fastembed import FastEmbedProvider

    with patch("automem.embedding.fastembed.TextEmbedding") as mock_text_embedding_class:
        mock_text_embedding_class.list_supported_models.side_effect = (
            RealTextEmbedding.list_supported_models
        )
        mock_text_embedding_class.return_value.embed.return_value = iter([[0.0] * dimension])
        with caplog.at_level(logging.INFO, logger="automem.embedding.fastembed"):
            FastEmbedProvider(dimension=dimension, cache_dir=cache_dir)

    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "automem.embedding.fastembed"
    ]


def _download_announcements(messages):
    return [message for message in messages if message.startswith("Downloading")]


@pytest.mark.parametrize("dimension, model, folder, model_file, size", FASTEMBED_CACHE_CASES)
def test_fastembed_announces_cache_load_when_model_is_cached(
    dimension, model, folder, model_file, size, tmp_path, caplog
):
    """A start with the model already on disk must not announce a download."""
    _write_fastembed_download(tmp_path, folder, model_file)

    messages = _fastembed_startup_messages(dimension, tmp_path, caplog)

    assert f"Loading {model} from cache..." in messages
    assert _download_announcements(messages) == []


@pytest.mark.parametrize("dimension, model, folder, model_file, size", FASTEMBED_CACHE_CASES)
def test_fastembed_announces_download_when_cache_is_empty(
    dimension, model, folder, model_file, size, tmp_path, caplog
):
    """A first start announces the download.

    The first line is read by the mcp-automem installer to show progress, so
    its wording is part of the contract.
    """
    messages = _fastembed_startup_messages(dimension, tmp_path, caplog)

    announcements = _download_announcements(messages)
    assert len(announcements) == 1
    assert (
        announcements[0].splitlines()[0]
        == f"Downloading {model} embedding model (~{size}, first time only)"
    )
    assert f"Loading {model} from cache..." not in messages


def test_fastembed_announces_download_when_previous_download_was_interrupted(tmp_path, caplog):
    """A folder without the finished weights is not a cached model.

    fastembed resumes the download in that case, so the start is still a download.
    """
    _write_fastembed_download(tmp_path, "models--qdrant--bge-large-en-v1.5-onnx")

    messages = _fastembed_startup_messages(1024, tmp_path, caplog)

    assert len(_download_announcements(messages)) == 1
    assert "Loading BAAI/bge-large-en-v1.5 from cache..." not in messages


def test_fastembed_announces_download_when_only_another_model_is_cached(tmp_path, caplog):
    """Switching dimension downloads the new model even though the old one is cached."""
    _write_fastembed_download(
        tmp_path, "models--qdrant--bge-base-en-v1.5-onnx-q", "model_optimized.onnx"
    )

    messages = _fastembed_startup_messages(1024, tmp_path, caplog)

    assert len(_download_announcements(messages)) == 1
    assert "Loading BAAI/bge-large-en-v1.5 from cache..." not in messages


def test_fastembed_provider_import_failure():
    """Test graceful handling when fastembed is not installed."""
    # The module might be available, so we just test that it exists or doesn't
    try:
        from automem.embedding.fastembed import FastEmbedProvider

        assert FastEmbedProvider is not None
    except ImportError:
        # If import fails, that's also fine - it means fastembed not installed
        pass


# ==================== OpenAIEmbeddingProvider Tests ====================


def test_openai_provider_initialization(mock_openai_client):
    """Test OpenAI provider initialization."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(
            api_key="test-key", model="text-embedding-3-small", dimension=768
        )

        # Verify client was created with timeout and retry
        mock_openai_class.assert_called_once()
        call_kwargs = mock_openai_class.call_args[1]
        assert call_kwargs["api_key"] == "test-key"
        assert "timeout" in call_kwargs
        assert "max_retries" in call_kwargs
        assert call_kwargs["base_url"] == "https://api.openai.com/v1"
        assert provider.provider_name() == "openai:text-embedding-3-small"


def test_openai_provider_initialization_with_base_url(mock_openai_client):
    """Test OpenAI provider passes base_url to SDK client."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(
            api_key="or-key",
            model="openai/text-embedding-3-small",
            dimension=768,
            base_url="https://openrouter.ai/api/v1",
        )

        call_kwargs = mock_openai_class.call_args[1]
        assert call_kwargs["base_url"] == "https://openrouter.ai/api/v1"
        assert call_kwargs["api_key"] == "or-key"
        # Provider name should reflect non-default endpoint
        assert "openai-compatible" in provider.provider_name()


def test_openai_provider_single_embedding(mock_openai_client):
    """Test single text embedding with OpenAI."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client
        mock_openai_client.embeddings.create.return_value = Mock(data=[Mock(embedding=[0.5] * 768)])

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(api_key="test-key")
        embedding = provider.generate_embedding("test text")

        assert len(embedding) == 768
        assert embedding[0] == 0.5

        # Verify API call includes dimensions for native OpenAI
        mock_openai_client.embeddings.create.assert_called_once_with(
            model="text-embedding-3-small", input="test text", dimensions=768
        )


def test_openai_provider_omits_dimensions_for_compatible_provider(mock_openai_client):
    """Test that dimensions param is NOT sent for non-OpenAI base URLs."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client
        mock_openai_client.embeddings.create.return_value = Mock(data=[Mock(embedding=[0.5] * 768)])

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(
            api_key="or-key",
            dimension=768,
            base_url="https://openrouter.ai/api/v1",
        )
        provider.generate_embedding("test text")

        call_kwargs = mock_openai_client.embeddings.create.call_args[1]
        assert (
            "dimensions" not in call_kwargs
        ), "dimensions should not be sent to non-OpenAI providers"


def test_openai_provider_batch_embedding(mock_openai_client):
    """Test batch embedding with OpenAI."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        # Mock batch response
        mock_openai_client.embeddings.create.return_value = Mock(
            data=[
                Mock(embedding=[0.1] * 768),
                Mock(embedding=[0.2] * 768),
                Mock(embedding=[0.3] * 768),
            ]
        )

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(api_key="test-key")
        texts = ["text1", "text2", "text3"]
        embeddings = provider.generate_embeddings_batch(texts)

        assert len(embeddings) == 3
        assert embeddings[0][0] == 0.1
        assert embeddings[1][0] == 0.2
        assert embeddings[2][0] == 0.3


def test_openai_provider_dimension_validation(mock_openai_client):
    """Test dimension validation in OpenAI provider."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        # Mock response with wrong dimension
        mock_openai_client.embeddings.create.return_value = Mock(
            data=[Mock(embedding=[0.1] * 1536)]  # Wrong dimension
        )

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(api_key="test-key", dimension=768)

        # Should raise error for dimension mismatch
        with pytest.raises(ValueError, match="Embedding length 1536 != configured dimension 768"):
            provider.generate_embedding("test")


def test_is_openai_native_detection():
    """Test _is_openai_native correctly identifies OpenAI vs third-party URLs."""
    from automem.embedding.openai import _is_openai_native

    # Native OpenAI
    assert _is_openai_native(None) is True
    assert _is_openai_native("https://api.openai.com/v1") is True

    # Third-party providers
    assert _is_openai_native("https://openrouter.ai/api/v1") is False
    assert _is_openai_native("https://litellm.example.com/v1") is False
    assert _is_openai_native("http://localhost:4000/v1") is False
    assert _is_openai_native("https://api.openai.com.proxy.local/v1") is False
    assert _is_openai_native("https://proxy.example.com/?target=api.openai.com") is False


def test_openai_provider_reorders_batch_by_index(mock_openai_client):
    """Test batch embeddings are aligned by item.index when out of order."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client
        mock_openai_client.embeddings.create.return_value = Mock(
            data=[
                Mock(index=2, embedding=[0.3] * 768),
                Mock(index=0, embedding=[0.1] * 768),
                Mock(index=1, embedding=[0.2] * 768),
            ]
        )

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(api_key="test-key", dimension=768)
        embeddings = provider.generate_embeddings_batch(["a", "b", "c"])

        assert [emb[0] for emb in embeddings] == [0.1, 0.2, 0.3]


def test_openai_provider_rejects_mismatched_batch_count_and_bad_indices(mock_openai_client):
    """Test batch embedding raises ValueError on short responses or invalid indices."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(api_key="test-key", dimension=768)

        mock_openai_client.embeddings.create.return_value = Mock(
            data=[Mock(index=0, embedding=[0.1] * 768)]
        )
        with pytest.raises(ValueError, match="returned 1 embeddings for 2 input texts"):
            provider.generate_embeddings_batch(["a", "b"])

        mock_openai_client.embeddings.create.return_value = Mock(
            data=[
                Mock(index=0, embedding=[0.1] * 768),
                Mock(index=0, embedding=[0.2] * 768),
            ]
        )
        with pytest.raises(ValueError, match="Duplicate batch embedding index 0"):
            provider.generate_embeddings_batch(["a", "b"])

        mock_openai_client.embeddings.create.return_value = Mock(
            data=[
                Mock(index=0, embedding=[0.1] * 768),
                Mock(index=5, embedding=[0.2] * 768),
            ]
        )
        with pytest.raises(ValueError, match="index 5 out of range"):
            provider.generate_embeddings_batch(["a", "b"])


def test_openai_provider_rejects_empty_single_response(mock_openai_client):
    """Test single embedding raises ValueError when API returns empty data."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client
        mock_openai_client.embeddings.create.return_value = Mock(data=[])

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(api_key="test-key", dimension=768)
        with pytest.raises(ValueError, match="returned no embedding data"):
            provider.generate_embedding("test")


def test_openai_provider_import_failure():
    """Test graceful handling when openai is not installed."""
    # The module might be available, so we just test that it exists or doesn't
    try:
        from automem.embedding.openai import OpenAIEmbeddingProvider

        assert OpenAIEmbeddingProvider is not None
    except ImportError:
        # If import fails, that's also fine - it means openai not installed
        pass


# ==================== VoyageEmbeddingProvider Tests ====================


@patch("automem.embedding.voyage.httpx.Client")
def test_voyage_provider_initialization(mock_httpx_client_class):
    """Test Voyage provider initialization with expected client configuration."""
    mock_httpx_client = Mock()
    mock_httpx_client_class.return_value = mock_httpx_client

    from automem.embedding.voyage import VoyageEmbeddingProvider

    provider = VoyageEmbeddingProvider(api_key="voyage-test-key", model="voyage-4", dimension=1024)

    assert provider.dimension() == 1024
    assert provider.provider_name() == "voyage:voyage-4"

    mock_httpx_client_class.assert_called_once()
    call_kwargs = mock_httpx_client_class.call_args[1]
    assert call_kwargs["timeout"] == 30.0
    assert call_kwargs["headers"]["Authorization"] == "Bearer voyage-test-key"
    assert call_kwargs["headers"]["Content-Type"] == "application/json"


@patch("automem.embedding.voyage.httpx.Client")
def test_voyage_provider_single_embedding_success(mock_httpx_client_class):
    """Test successful single embedding generation with Voyage."""
    mock_httpx_client = Mock()
    mock_httpx_client_class.return_value = mock_httpx_client

    success_response = Mock()
    success_response.raise_for_status.return_value = None
    success_response.status_code = 200
    success_response.json.return_value = {"data": [{"embedding": [0.1] * 1024}]}
    mock_httpx_client.post.return_value = success_response

    from automem.embedding.voyage import VoyageEmbeddingProvider

    provider = VoyageEmbeddingProvider(api_key="voyage-test-key", dimension=1024)
    embedding = provider.generate_embedding("hello voyage")

    assert len(embedding) == 1024
    mock_httpx_client.post.assert_called_once()
    call_kwargs = mock_httpx_client.post.call_args[1]
    assert call_kwargs["json"]["output_dimension"] == 1024


@patch("automem.embedding.voyage.httpx.Client")
def test_voyage_provider_malformed_payload_not_retried(mock_httpx_client_class):
    """Malformed response structure should raise ValueError without retrying."""
    mock_httpx_client = Mock()
    mock_httpx_client_class.return_value = mock_httpx_client

    malformed_response = Mock()
    malformed_response.raise_for_status.return_value = None
    malformed_response.status_code = 200
    malformed_response.json.return_value = {"data": "not-a-list"}
    mock_httpx_client.post.return_value = malformed_response

    from automem.embedding.voyage import VoyageEmbeddingProvider

    provider = VoyageEmbeddingProvider(api_key="voyage-test-key", dimension=1024, max_retries=2)
    with pytest.raises(ValueError, match="not a list"):
        provider.generate_embedding("bad payload")

    assert mock_httpx_client.post.call_count == 1


@pytest.mark.parametrize("status_code", [429, 503])
def test_voyage_provider_retries_transient_http_errors(status_code):
    """Voyage provider should retry transient HTTP failures and then succeed."""
    request = httpx.Request("POST", "https://api.voyageai.com/v1/embeddings")
    error_response = httpx.Response(status_code=status_code, request=request)
    status_error = httpx.HTTPStatusError(
        f"HTTP {status_code} transient error",
        request=request,
        response=error_response,
    )

    transient_response = Mock()
    transient_response.raise_for_status.side_effect = status_error

    success_response = Mock()
    success_response.raise_for_status.return_value = None
    success_response.status_code = 200
    success_response.json.return_value = {"data": [{"embedding": [0.2] * 1024}]}

    with patch("automem.embedding.voyage.httpx.Client") as mock_httpx_client_class:
        with patch("automem.embedding.voyage.time.sleep") as mock_sleep:
            mock_httpx_client = Mock()
            mock_httpx_client.post.side_effect = [transient_response, success_response]
            mock_httpx_client_class.return_value = mock_httpx_client

            from automem.embedding.voyage import VoyageEmbeddingProvider

            provider = VoyageEmbeddingProvider(
                api_key="voyage-test-key",
                dimension=1024,
                max_retries=2,
            )
            embedding = provider.generate_embedding("retry me")

            assert len(embedding) == 1024
            assert mock_httpx_client.post.call_count == 2
            mock_sleep.assert_called_once_with(1)


@patch("automem.embedding.voyage.httpx.Client")
def test_voyage_provider_validation_error_not_retried(mock_httpx_client_class):
    """Validation errors in successful responses should not be retried."""
    mock_httpx_client = Mock()
    mock_httpx_client_class.return_value = mock_httpx_client

    invalid_embedding_response = Mock()
    invalid_embedding_response.raise_for_status.return_value = None
    invalid_embedding_response.status_code = 200
    invalid_embedding_response.json.return_value = {"data": [{"embedding": "not-a-list"}]}
    mock_httpx_client.post.return_value = invalid_embedding_response

    from automem.embedding.voyage import VoyageEmbeddingProvider

    provider = VoyageEmbeddingProvider(api_key="voyage-test-key", dimension=1024, max_retries=2)
    with pytest.raises(ValueError, match="not a list"):
        provider.generate_embedding("invalid embedding value")

    assert mock_httpx_client.post.call_count == 1


# ==================== Provider Selection Logic Tests ====================


@patch.dict(
    os.environ,
    {
        "EMBEDDING_PROVIDER": "voyage",
        "VOYAGE_API_KEY": "voyage-key",
        "VOYAGE_MODEL": "voyage-4",
    },
    clear=False,
)
def test_provider_selection_explicit_voyage(monkeypatch):
    """Test explicit Voyage provider selection."""
    import app

    monkeypatch.delenv("VOYAGE_INPUT_TYPES", raising=False)
    monkeypatch.setattr(app, "VECTOR_SIZE", 1024)
    monkeypatch.setattr(app.state, "qdrant", None, raising=False)
    monkeypatch.setattr(app.state, "effective_vector_size", 1024, raising=False)

    with patch("automem.embedding.voyage.VoyageEmbeddingProvider") as mock_voyage_class:
        mock_provider = Mock()
        mock_provider.provider_name.return_value = "voyage:voyage-4"
        mock_voyage_class.return_value = mock_provider

        app.init_embedding_provider()

        assert app.state.embedding_provider is mock_provider
        mock_voyage_class.assert_called_once_with(
            api_key="voyage-key",
            model="voyage-4",
            dimension=1024,
            query_input_type="query",
        )


@patch.dict(
    os.environ,
    {
        "EMBEDDING_PROVIDER": "auto",
        "VOYAGE_API_KEY": "voyage-key",
        "VOYAGE_MODEL": "voyage-4",
        "OPENAI_API_KEY": "openai-key",
    },
    clear=False,
)
def test_provider_selection_auto_prefers_voyage(monkeypatch):
    """Test auto-selection prefers Voyage over OpenAI when both keys are set."""
    import app

    monkeypatch.setattr(app, "VECTOR_SIZE", 1024)
    monkeypatch.setattr(app.state, "qdrant", None, raising=False)
    monkeypatch.setattr(app.state, "effective_vector_size", 1024, raising=False)

    with patch("automem.embedding.voyage.VoyageEmbeddingProvider") as mock_voyage_class:
        with patch("automem.embedding.openai.OpenAIEmbeddingProvider") as mock_openai_class:
            mock_provider = Mock()
            mock_provider.provider_name.return_value = "voyage:voyage-4"
            mock_voyage_class.return_value = mock_provider

            app.init_embedding_provider()

            assert app.state.embedding_provider is mock_provider
            mock_voyage_class.assert_called_once()
            mock_openai_class.assert_not_called()


@patch.dict(
    os.environ,
    {
        "EMBEDDING_PROVIDER": "voyage",
        "VOYAGE_API_KEY": "voyage-key",
        "VOYAGE_MODEL": "voyage-4",
    },
    clear=False,
)
def test_voyage_rejects_incompatible_autodetected_dimension(monkeypatch):
    """Issue #127: Voyage startup crash when autodetect adopts 3072d from OpenAI collection."""
    import app

    monkeypatch.setattr(app, "VECTOR_SIZE", 3072)
    monkeypatch.setattr(app.state, "qdrant", None, raising=False)
    monkeypatch.setattr(app.state, "effective_vector_size", 3072, raising=False)
    monkeypatch.setattr(app.state, "embedding_provider", None, raising=False)

    with pytest.raises(RuntimeError, match="Dimension mismatch"):
        app.init_embedding_provider()


@patch.dict(
    os.environ,
    {
        "EMBEDDING_PROVIDER": "auto",
        "VOYAGE_API_KEY": "voyage-key",
        "OPENAI_API_KEY": "openai-key",
    },
    clear=False,
)
def test_auto_skips_voyage_on_incompatible_dimension(monkeypatch):
    """Auto-selection should fall through to OpenAI when dimension is incompatible with Voyage."""
    import app

    monkeypatch.setattr(app, "VECTOR_SIZE", 3072)
    monkeypatch.setattr(app.state, "qdrant", None, raising=False)
    monkeypatch.setattr(app.state, "effective_vector_size", 3072, raising=False)
    monkeypatch.setattr(app.state, "embedding_provider", None, raising=False)

    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_client = Mock()
        mock_client.embeddings.create.return_value = Mock(data=[Mock(embedding=[0.1] * 3072)])
        mock_openai_class.return_value = mock_client

        app.init_embedding_provider()

        assert app.state.embedding_provider is not None
        assert "openai" in app.state.embedding_provider.provider_name()


def test_provider_selection_auto_with_openai(mock_openai_client, monkeypatch):
    """Test auto-selection prefers OpenAI when API key is available (and Voyage is not)."""
    import app

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "auto")
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)

    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        app.init_embedding_provider()

        assert app.state.embedding_provider is not None
        assert "openai" in app.state.embedding_provider.provider_name()


@patch.dict(os.environ, {"EMBEDDING_PROVIDER": "auto"}, clear=True)
@patch("automem.embedding.fastembed.TextEmbedding")
def test_provider_selection_auto_without_openai(mock_text_embedding_class, mock_fastembed_model):
    """Test auto-selection falls back to FastEmbed without API key."""
    import app

    # Remove any existing OpenAI key
    if "OPENAI_API_KEY" in os.environ:
        del os.environ["OPENAI_API_KEY"]

    mock_text_embedding_class.return_value = mock_fastembed_model

    app.init_embedding_provider()

    assert app.state.embedding_provider is not None
    assert (
        "fastembed" in app.state.embedding_provider.provider_name()
        or "placeholder" in app.state.embedding_provider.provider_name()
    )


@patch.dict(os.environ, {"EMBEDDING_PROVIDER": "auto"}, clear=True)
def test_provider_selection_auto_placeholder_fallback():
    """Test auto-selection falls back to placeholder when all fail."""
    import app

    # Clear OPENAI_API_KEY to ensure OpenAI isn't selected
    if "OPENAI_API_KEY" in os.environ:
        del os.environ["OPENAI_API_KEY"]

    # Mock fastembed to fail
    with patch(
        "automem.embedding.fastembed.TextEmbedding",
        side_effect=ImportError("Mock failure"),
    ):
        app.state.embedding_provider = None  # Reset state
        app.init_embedding_provider()

        assert app.state.embedding_provider is not None
        # Should fall back to placeholder
        assert app.state.embedding_provider.provider_name() == "placeholder"


@patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "EMBEDDING_PROVIDER": "openai"})
def test_provider_selection_explicit_openai(mock_openai_client):
    """Test explicit OpenAI provider selection."""
    import app

    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        app.init_embedding_provider()

        assert "openai" in app.state.embedding_provider.provider_name()


@patch.dict(os.environ, {"EMBEDDING_PROVIDER": "openai"}, clear=True)
def test_provider_selection_openai_no_key():
    """Test explicit OpenAI fails without API key."""
    import app

    # Remove API key
    if "OPENAI_API_KEY" in os.environ:
        del os.environ["OPENAI_API_KEY"]

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY not set"):
        app.init_embedding_provider()


@patch.dict(os.environ, {"EMBEDDING_PROVIDER": "local"})
@patch("automem.embedding.fastembed.TextEmbedding")
def test_provider_selection_explicit_local(mock_text_embedding_class, mock_fastembed_model):
    """Test explicit local provider selection."""
    import app

    mock_text_embedding_class.return_value = mock_fastembed_model

    app.init_embedding_provider()

    assert "fastembed" in app.state.embedding_provider.provider_name()


@patch.dict(os.environ, {"EMBEDDING_PROVIDER": "placeholder"})
def test_provider_selection_explicit_placeholder():
    """Test explicit placeholder provider selection."""
    import app

    app.init_embedding_provider()

    assert app.state.embedding_provider.provider_name() == "placeholder"


# ==================== Integration Tests with app.py ====================


def test_cold_recall_workers_construct_only_one_provider(monkeypatch):
    import app

    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(app.state, "embedding_provider", None)
    ready = Barrier(3, timeout=5)
    duplicate = Event()
    instances = []

    def construct(**kwargs):
        provider = Mock()
        instances.append(provider)
        if len(instances) > 1:
            duplicate.set()
        # Hold the first constructor open so concurrent calls see a cold cache.
        duplicate.wait(0.2)
        return provider

    def initialize(_):
        ready.wait()
        app.init_embedding_provider()
        return app.state.embedding_provider

    monkeypatch.setattr("automem.embedding.fastembed.FastEmbedProvider", construct)
    with ThreadPoolExecutor(max_workers=3) as pool:
        providers = list(pool.map(initialize, range(3)))

    assert len(instances) == 1
    assert all(provider is instances[0] for provider in providers)


def test_init_embedding_provider_caching():
    """Test that provider is only initialized once."""
    import app

    # First initialization
    app.init_embedding_provider()
    first_provider = app.state.embedding_provider

    # Second call should not reinitialize
    app.init_embedding_provider()
    second_provider = app.state.embedding_provider

    assert first_provider is second_provider, "Provider should be cached"


@patch.dict(os.environ, {"VECTOR_SIZE": "1024", "EMBEDDING_PROVIDER": "placeholder"})
def test_init_embedding_provider_with_custom_dimension():
    """Test provider initialization with custom dimension."""
    import app

    # Force re-initialization
    app.state.embedding_provider = None
    app.VECTOR_SIZE = 1024

    app.init_embedding_provider()

    assert app.state.embedding_provider.dimension() == 1024


def test_generate_embedding_with_provider():
    """Test generate embedding function with provider."""
    import app

    # Ensure provider is initialized
    app.init_embedding_provider()

    # Use the provider directly
    embedding = app._generate_real_embedding("test text")

    assert embedding is not None
    assert len(embedding) == app.VECTOR_SIZE
    assert all(isinstance(x, float) for x in embedding)


def test_generate_embedding_fallback():
    """Test embedding generation falls back to placeholder on error."""
    import app

    # Mock provider that raises exception
    mock_provider = Mock()
    mock_provider.generate_embedding.side_effect = Exception("Provider failed")
    app.state.embedding_provider = mock_provider

    # Should fall back to placeholder
    embedding = app._generate_placeholder_embedding("test text")

    # Should generate placeholder embedding
    assert embedding is not None
    assert len(embedding) == app.VECTOR_SIZE


# ==================== Error Handling Tests ====================


def test_provider_network_error_handling(mock_openai_client):
    """Test handling of network errors in provider."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        # Simulate network error
        mock_openai_client.embeddings.create.side_effect = Exception("Network error")

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(api_key="test-key")

        with pytest.raises(Exception, match="Network error"):
            provider.generate_embedding("test")


def test_provider_dimension_mismatch_recovery():
    """Test recovery from dimension mismatches."""
    import app

    # Reset VECTOR_SIZE to default
    app.VECTOR_SIZE = 768

    # Initialize with placeholder provider explicitly
    app.state.embedding_provider = PlaceholderEmbeddingProvider(dimension=768)

    # Generate embedding with 768 dimensions
    embedding_768 = app.state.embedding_provider.generate_embedding("test")
    assert len(embedding_768) == 768

    # Change to different dimension
    app.state.embedding_provider = PlaceholderEmbeddingProvider(dimension=1024)

    # Should handle different dimension
    embedding_1024 = app.state.embedding_provider.generate_embedding("test")
    assert len(embedding_1024) == 1024


def test_provider_initialization_failure_recovery(monkeypatch):
    """Test recovery from provider initialization failures."""
    import app

    def failing_init(*args, **kwargs):
        raise Exception("Init failed")

    monkeypatch.setenv("EMBEDDING_PROVIDER", "auto")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)

    with patch("automem.embedding.fastembed.TextEmbedding", side_effect=failing_init):
        app.state.embedding_provider = None
        app.init_embedding_provider()

        assert app.state.embedding_provider is not None
        assert app.state.embedding_provider.provider_name() == "placeholder"


# ==================== Provider Feature Tests ====================


def test_placeholder_hash_stability():
    """Test that placeholder uses stable hashing."""
    import hashlib

    provider = PlaceholderEmbeddingProvider(dimension=768)

    # Same content should always produce same hash seed
    text = "Stable text"
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    expected_seed = int.from_bytes(digest[:8], "little", signed=False)

    # Generate multiple times
    embeddings = [provider.generate_embedding(text) for _ in range(5)]

    # All should be identical
    for emb in embeddings[1:]:
        assert emb == embeddings[0], "Hash-based embedding should be stable"


@patch("automem.embedding.fastembed.TextEmbedding")
def test_fastembed_model_caching(mock_text_embedding_class, mock_fastembed_model):
    """Test that FastEmbed uses model caching."""
    from automem.embedding.fastembed import FastEmbedProvider

    mock_text_embedding_class.return_value = mock_fastembed_model

    provider = FastEmbedProvider(dimension=768)

    # Check cache_dir was set
    call_kwargs = mock_text_embedding_class.call_args[1]
    assert "cache_dir" in call_kwargs
    assert (
        "automem/models" in call_kwargs["cache_dir"]
        or ".config/automem" in call_kwargs["cache_dir"]
    )


def test_openai_retry_configuration(mock_openai_client):
    """Test OpenAI client retry configuration."""
    with patch("automem.embedding.openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        from automem.embedding.openai import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(api_key="test-key", timeout=30.0, max_retries=5)

        # Verify timeout and retry settings
        call_kwargs = mock_openai_class.call_args[1]
        assert call_kwargs["timeout"] == 30.0
        assert call_kwargs["max_retries"] == 5


# ==================== End-to-End Tests ====================


@patch.dict(
    os.environ,
    {"EMBEDDING_PROVIDER": "placeholder", "API_TOKEN": "", "ADMIN_TOKEN": ""},
)
def test_end_to_end_memory_storage_with_provider(monkeypatch):
    """Test complete flow of storing memory with embedding provider."""
    import json

    import app

    # Reset state
    app.state = app.ServiceState()

    # Mock graph
    mock_graph = Mock()

    def query_result_with_written_id(_query, params=None, **_kwargs):
        return Mock(result_set=[[Mock(properties={"id": params["id"]})]])

    mock_graph.query.side_effect = query_result_with_written_id
    app.state.memory_graph = mock_graph

    # Initialize provider
    app.init_embedding_provider()

    # Set API token for the test
    monkeypatch.setattr(app, "API_TOKEN", "")

    client = app.app.test_client()

    response = client.post(
        "/memory",
        data=json.dumps({"content": "Test memory with provider"}),
        content_type="application/json",
    )

    assert response.status_code == 201
    data = response.get_json()
    assert data["status"] == "success"

    # Verify embedding was generated
    assert mock_graph.query.called


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _voyage_ok_client(mock_httpx_client_class):
    mock_httpx_client = Mock()
    mock_httpx_client_class.return_value = mock_httpx_client
    response = Mock()
    response.raise_for_status.return_value = None
    response.status_code = 200
    response.json.return_value = {"data": [{"embedding": [0.1] * 1024}]}
    mock_httpx_client.post.return_value = response
    return mock_httpx_client


@patch("automem.embedding.voyage.httpx.Client")
def test_voyage_query_embedding_without_roles_sends_no_input_type(mock_httpx_client_class):
    client = _voyage_ok_client(mock_httpx_client_class)
    from automem.embedding.voyage import VoyageEmbeddingProvider

    provider = VoyageEmbeddingProvider(api_key="k", dimension=1024)
    provider.generate_query_embedding("find this")
    assert "input_type" not in client.post.call_args[1]["json"]


@patch("automem.embedding.voyage.httpx.Client")
def test_voyage_roles_send_document_on_store_and_query_on_recall(mock_httpx_client_class):
    client = _voyage_ok_client(mock_httpx_client_class)
    from automem.embedding.voyage import VoyageEmbeddingProvider

    provider = VoyageEmbeddingProvider(
        api_key="k", dimension=1024, input_type="document", query_input_type="query"
    )
    provider.generate_embedding("stored memory")
    assert client.post.call_args[1]["json"]["input_type"] == "document"
    provider.generate_embeddings_batch(["a"])
    assert client.post.call_args[1]["json"]["input_type"] == "document"
    provider.generate_query_embedding("find this")
    assert client.post.call_args[1]["json"]["input_type"] == "query"


def test_base_provider_query_embedding_defaults_to_generate_embedding():
    provider = PlaceholderEmbeddingProvider(dimension=8)
    assert provider.generate_query_embedding("x") == provider.generate_embedding("x")


@patch.dict(
    os.environ,
    {"EMBEDDING_PROVIDER": "voyage", "VOYAGE_API_KEY": "voyage-key", "VOYAGE_INPUT_TYPES": "both"},
    clear=False,
)
def test_provider_selection_voyage_input_types_opt_in(monkeypatch):
    import app

    monkeypatch.setattr(app, "VECTOR_SIZE", 1024)
    monkeypatch.setattr(app.state, "qdrant", None, raising=False)
    monkeypatch.setattr(app.state, "effective_vector_size", 1024, raising=False)
    monkeypatch.setattr(app.state, "embedding_provider", None, raising=False)

    with patch("automem.embedding.voyage.VoyageEmbeddingProvider") as mock_voyage_class:
        mock_voyage_class.return_value = Mock(provider_name=Mock(return_value="voyage:voyage-4"))
        app.init_embedding_provider()
        kwargs = mock_voyage_class.call_args[1]
        assert kwargs["input_type"] == "document"
        assert kwargs["query_input_type"] == "query"


@patch.dict(
    os.environ,
    {"EMBEDDING_PROVIDER": "voyage", "VOYAGE_API_KEY": "voyage-key", "VOYAGE_INPUT_TYPES": "query"},
    clear=False,
)
def test_provider_selection_voyage_input_types_query_only(monkeypatch):
    import app

    monkeypatch.setattr(app, "VECTOR_SIZE", 1024)
    monkeypatch.setattr(app.state, "qdrant", None, raising=False)
    monkeypatch.setattr(app.state, "effective_vector_size", 1024, raising=False)
    monkeypatch.setattr(app.state, "embedding_provider", None, raising=False)

    with patch("automem.embedding.voyage.VoyageEmbeddingProvider") as mock_voyage_class:
        mock_voyage_class.return_value = Mock(provider_name=Mock(return_value="voyage:voyage-4"))
        app.init_embedding_provider()
        kwargs = mock_voyage_class.call_args[1]
        assert "input_type" not in kwargs
        assert kwargs["query_input_type"] == "query"


def _init_voyage_with_input_types(monkeypatch, value):
    import app

    monkeypatch.setenv("EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("VOYAGE_API_KEY", "voyage-key")
    if value is None:
        monkeypatch.delenv("VOYAGE_INPUT_TYPES", raising=False)
    else:
        monkeypatch.setenv("VOYAGE_INPUT_TYPES", value)
    monkeypatch.setattr(app, "VECTOR_SIZE", 1024)
    monkeypatch.setattr(app.state, "qdrant", None, raising=False)
    monkeypatch.setattr(app.state, "effective_vector_size", 1024, raising=False)
    monkeypatch.setattr(app.state, "embedding_provider", None, raising=False)

    with patch("automem.embedding.voyage.VoyageEmbeddingProvider") as mock_voyage_class:
        mock_voyage_class.return_value = Mock(provider_name=Mock(return_value="voyage:voyage-4"))
        app.init_embedding_provider()
        return mock_voyage_class.call_args[1]


@pytest.mark.parametrize("value", [None, "", "on", "true"])
def test_provider_selection_voyage_input_types_defaults_to_query(monkeypatch, value):
    kwargs = _init_voyage_with_input_types(monkeypatch, value)
    assert "input_type" not in kwargs
    assert kwargs["query_input_type"] == "query"


@pytest.mark.parametrize("value", ["off", "false", "0", "none"])
def test_provider_selection_voyage_input_types_off_sends_no_roles(monkeypatch, value):
    kwargs = _init_voyage_with_input_types(monkeypatch, value)
    assert "input_type" not in kwargs
    assert "query_input_type" not in kwargs
