"""FalkorDB in Compose must enforce FALKORDB_PASSWORD, not just carry it around.

The image starts redis-server from REDIS_ARGS and reads no password variable,
so the password only counts when it reaches REDIS_ARGS as --requirepass.
"""

from pathlib import Path

from tests.test_docker_compose_port_security import _compose_config

PERSISTENCE = ["--save", "60", "1", "--appendonly", "yes", "--appendfsync", "everysec"]


def _redis_args(config: dict) -> list[str]:
    return config["services"]["falkordb"]["environment"]["REDIS_ARGS"].split()


def test_falkordb_requires_the_password_when_one_is_set(tmp_path: Path) -> None:
    config = _compose_config(tmp_path, {"FALKORDB_PASSWORD": "localOnly123"})
    assert _redis_args(config) == PERSISTENCE + ["--requirepass", "localOnly123"]


def test_falkordb_starts_without_a_password_flag_by_default(tmp_path: Path) -> None:
    assert _redis_args(_compose_config(tmp_path)) == PERSISTENCE
    assert _redis_args(_compose_config(tmp_path, {"FALKORDB_PASSWORD": ""})) == PERSISTENCE


def test_custom_redis_args_still_get_the_password(tmp_path: Path) -> None:
    config = _compose_config(
        tmp_path,
        {"FALKORDB_REDIS_ARGS": "--maxmemory 512mb", "FALKORDB_PASSWORD": "localOnly123"},
    )
    assert _redis_args(config) == ["--maxmemory", "512mb", "--requirepass", "localOnly123"]


def test_api_and_healthcheck_use_the_same_password(tmp_path: Path) -> None:
    config = _compose_config(tmp_path, {"FALKORDB_PASSWORD": "localOnly123"})
    assert config["services"]["flask-api"]["environment"]["FALKORDB_PASSWORD"] == "localOnly123"
    assert config["services"]["falkordb"]["environment"]["REDIS_PASSWORD"] == "localOnly123"
