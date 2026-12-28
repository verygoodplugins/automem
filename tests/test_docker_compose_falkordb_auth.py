"""FalkorDB in Compose must enforce FALKORDB_PASSWORD, not just carry it around.

The image starts redis-server from REDIS_ARGS and reads no password variable,
so the password only counts when it reaches REDIS_ARGS as --requirepass.
"""

import subprocess
from pathlib import Path

import pytest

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


def _password_check(config: dict) -> str:
    """The entrypoint's shell script, with the hand-off to the image stubbed out."""
    shell, flag, script = config["services"]["falkordb"]["entrypoint"]
    assert (shell, flag) == ("/bin/sh", "-c")
    script = script.replace("$$", "$")
    assert script.count("exec /bin/sh -f /var/lib/falkordb/bin/run.sh") == 1
    return script.replace("exec /bin/sh -f /var/lib/falkordb/bin/run.sh", "exit 0")


@pytest.mark.parametrize(
    "password",
    ["", "localOnly123", "a.b_c-d9", "pa+ss", 'quo"te', "star*", "back\\slash", "$dollar", "-dash"],
)
def test_falkordb_starts_with_a_password_redis_args_can_carry(
    tmp_path: Path, password: str
) -> None:
    script = _password_check(_compose_config(tmp_path))
    result = subprocess.run(
        ["/bin/sh", "-c", script], env={"REDIS_PASSWORD": password}, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("password", ["qxzv wkjp", "qxzv\twkjp", "qxzv\nwkjp", " "])
def test_falkordb_refuses_a_password_redis_args_would_mangle(tmp_path: Path, password: str) -> None:
    script = _password_check(_compose_config(tmp_path))
    result = subprocess.run(
        ["/bin/sh", "-c", script], env={"REDIS_PASSWORD": password}, capture_output=True, text=True
    )
    assert result.returncode == 1
    assert "FALKORDB_PASSWORD" in result.stderr
    assert all(part not in result.stderr + result.stdout for part in password.split())


def test_a_wildcard_password_reaches_redis_unchanged(tmp_path: Path) -> None:
    """run.sh expands REDIS_ARGS unquoted: "/b?n" must not turn into "/bin"."""
    _shell, _flag, script = _compose_config(tmp_path)["services"]["falkordb"]["entrypoint"]
    stand_in = tmp_path / "run.sh"
    stand_in.write_text('#!/bin/sh\nfor arg in ${REDIS_ARGS}; do printf "%s\\n" "$arg"; done\n')
    stand_in.chmod(0o755)
    script = script.replace("$$", "$")
    assert script.count("/var/lib/falkordb/bin/run.sh") == 1
    result = subprocess.run(
        ["/bin/sh", "-c", script.replace("/var/lib/falkordb/bin/run.sh", str(stand_in))],
        env={"REDIS_PASSWORD": "/b?n", "REDIS_ARGS": "--requirepass /b?n"},
        capture_output=True,
        text=True,
    )
    assert result.stdout.split() == ["--requirepass", "/b?n"], result.stderr
