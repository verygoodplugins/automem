"""Stateful services must not float on a mutable image tag."""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"
RAILWAY_FALKORDB_DOCKERFILE = REPO_ROOT / ".railway" / "falkordb.Dockerfile"
SEMVER_TAG = re.compile(r"^v?\d+\.\d+\.\d+$")


def _image_tag(repository: str) -> str:
    text = COMPOSE_FILE.read_text(encoding="utf-8")
    match = re.search(rf"^\s*image:\s*{re.escape(repository)}:(\S+)\s*$", text, re.MULTILINE)
    assert match, f"{repository} image not found in docker-compose.yml"
    return match.group(1)


def _dockerfile_from_tag(dockerfile: Path, repository: str) -> str:
    text = dockerfile.read_text(encoding="utf-8")
    match = re.search(rf"^\s*FROM\s+{re.escape(repository)}:(\S+)\s*$", text, re.MULTILINE)
    assert match, f"{repository} FROM image not found in {dockerfile.relative_to(REPO_ROOT)}"
    return match.group(1)


@pytest.mark.parametrize("repository", ["falkordb/falkordb", "qdrant/qdrant"])
def test_stateful_service_images_use_an_exact_version(repository: str) -> None:
    assert SEMVER_TAG.match(_image_tag(repository))


def test_railway_falkordb_dockerfile_uses_an_exact_version() -> None:
    tag = _dockerfile_from_tag(RAILWAY_FALKORDB_DOCKERFILE, "falkordb/falkordb")
    assert SEMVER_TAG.match(tag), f"Expected exact semver tag, got {tag!r}"
    assert tag == _image_tag("falkordb/falkordb")


def test_openai_base_url_is_only_passed_when_set() -> None:
    """``${OPENAI_BASE_URL:-}`` would hand the server an empty address (see compose comment)."""
    text = COMPOSE_FILE.read_text(encoding="utf-8")
    assert re.search(r"^\s*OPENAI_BASE_URL:\s*$", text, re.MULTILINE)
