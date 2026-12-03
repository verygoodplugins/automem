"""Tests for the standalone prebuilt GHCR Docker Compose profile."""

from __future__ import annotations

from pathlib import Path

import yaml

COMPOSE_PATH = Path(__file__).resolve().parent.parent / "docker-compose.prebuilt.yml"


def _load_compose() -> dict:
    return yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))


def test_prebuilt_compose_uses_ghcr_without_source_bind_mount() -> None:
    data = _load_compose()
    api = data["services"]["flask-api"]

    assert "build" not in api
    assert api["image"].startswith("ghcr.io/verygoodplugins/automem:")

    volumes = api.get("volumes", [])
    assert not any(str(v).startswith(".:/app") for v in volumes)
    assert "fastembed_models:/root/.config/automem/models" in volumes


def test_prebuilt_compose_hardens_loopback_and_defaults_768d() -> None:
    data = _load_compose()
    api = data["services"]["flask-api"]
    env = api["environment"]

    ports = [str(p) for p in api.get("ports", [])]
    assert any("127.0.0.1" in p and p.endswith(":8001") for p in ports)
    assert str(env["FLASK_DEBUG"]) == "0"
    assert env["FLASK_ENV"] == "production"
    assert env["VECTOR_SIZE"] == "${VECTOR_SIZE:-768}"


def test_prebuilt_compose_pins_database_images() -> None:
    data = _load_compose()
    assert data["services"]["falkordb"]["image"] == "falkordb/falkordb:v4.20.7"
    assert data["services"]["qdrant"]["image"] == "qdrant/qdrant:v1.11.3"
