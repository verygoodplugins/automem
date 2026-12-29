"""Optional, query-only Voyage 4 Nano inference. No network access at runtime."""

import hashlib
from pathlib import Path
from threading import BoundedSemaphore
from typing import Optional

_MODEL_DIR = Path("/opt/automem/voyage-4-nano")
_REVISION = "fb6f32cceb63b6eac92e1fdc08e00d03c41cdf5a"  # pragma: allowlist secret
_FILES = {
    "tokenizer.json": "c40c3736449ad0f4084a187dfe16f6850b2a2933dfe041394f850608b2890140",  # pragma: allowlist secret
    "onnx/model.onnx": "71197bbd7550b266ebe3d38be66bb3f96493bf4a4f8ef1337f46489db45f5d24",  # pragma: allowlist secret
    "onnx/model.onnx_data": "637c07c9e7bdca172af40b203822d3c247826954af9138f2f6a363bc67595e13",  # pragma: allowlist secret
}
_QUERY_PREFIX = "Represent the query for retrieving supporting documents: "


def _install(directory: Path) -> None:
    """Download only pinned data files into the optional Docker layer."""
    import requests

    for name, checksum in _FILES.items():
        url = f"https://huggingface.co/onnx-community/voyage-4-nano-ONNX/resolve/{_REVISION}/{name}"
        path = directory / Path(name).name
        digest = hashlib.sha256()
        with requests.get(url, stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            with path.open("wb") as file:
                for chunk in response.iter_content(1024 * 1024):
                    digest.update(chunk)
                    file.write(chunk)
        if digest.hexdigest() != checksum:
            path.unlink()
            raise ValueError(f"Unexpected Voyage Nano artifact digest for {name}")


class NanoQueries:
    """Share one ONNX session across concurrent queries in this process."""

    def __init__(self, directory: Path = _MODEL_DIR) -> None:
        import onnxruntime as rt
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        options = rt.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.disable_prepacking", "1")
        self.session = rt.InferenceSession(
            str(directory / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.slots = BoundedSemaphore(3)

    def embed(self, text: str) -> Optional[list[float]]:
        import numpy as np

        # Preserve the full text through the hosted path for longer inputs and
        # bound concurrent work to a single default three-query recall.
        if len(text) > 2048 or not self.slots.acquire(blocking=False):
            return None
        try:
            tokens = self.tokenizer.encode(_QUERY_PREFIX + text)
            if len(tokens.ids) > 512:
                return None
            inputs = {
                "input_ids": np.asarray([tokens.ids], dtype=np.int64),
                "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
            }
            output = self.session.run(["pooler_output"], inputs)[0]
            if output.shape != (1, 2048):
                raise ValueError("Unexpected Voyage Nano output shape")
            # Match the 1024-dimensional hosted index before normalizing.
            vector = output[0, :1024]
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("Invalid Voyage Nano embedding")
            return (vector / norm).tolist()
        finally:
            self.slots.release()


if __name__ == "__main__":
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _install(_MODEL_DIR)
    if NanoQueries(_MODEL_DIR).embed("test") is None:
        raise RuntimeError("Voyage Nano build check failed")
