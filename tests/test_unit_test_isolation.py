"""Unit tests use no developer settings and make no outside calls (tests/support/isolation.py).

A second pytest run loads the real conftest.py with made-up keys, one set in the shell and one
in a ``.env`` file. 192.0.2.0/24 is reserved for documentation, so nothing answers there.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# These tests read settings with os.getenv, or list names only. An assertion on os.environ
# would print the developer's real keys when it fails.
INNER_TESTS = '''
import contextlib
import os
import socket

import pytest

from automem import config


def outside_call(host):
    """Call out and hide the failure, as the server does when a provider is down."""
    with contextlib.suppress(Exception):
        socket.create_connection((host, 443), timeout=0.1)


@pytest.fixture(scope="module")
def late_call():
    yield
    outside_call("192.0.2.2")


@pytest.mark.parametrize("method", ["connect", "connect_ex"])
def test_connects_without_a_lookup(method):
    with socket.socket() as client, contextlib.suppress(Exception):
        client.settimeout(0.1)
        getattr(client, method)(("192.0.2.1", 443))


def test_sends_without_a_connection():
    with socket.socket(type=socket.SOCK_DGRAM) as client, contextlib.suppress(Exception):
        client.sendto(b"data", ("192.0.2.3", 9))


def test_looks_up_a_name():
    outside_call("provider.invalid")


def test_may_use_this_machine():
    with socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection(("localhost", server.getsockname()[1]), timeout=5).close()


def test_unit_settings():
    import app

    settings = "VOYAGE_API_KEY OPENAI_API_KEY OPENAI_BASE_URL AUTOMEM_API_TOKEN FROM_ENV_FILE"
    assert [name for name in settings.split() if name in os.environ] == []
    assert config.COLLECTION_NAME == "memories"
    app.init_embedding_provider()
    assert app.state.embedding_provider.provider_name() == "placeholder"


@pytest.mark.parametrize("marker", ["first", "second"])
def test_a_key_set_by_one_test_does_not_reach_the_next(marker):
    assert os.getenv("OPENAI_API_KEY") is None
    os.environ["OPENAI_API_KEY"] = "left-behind"


def test_reads_opt_in_switches_from_the_env_file():
    assert os.getenv("AUTOMEM_TEST_BASE_URL") == "http://localhost:1"


@pytest.mark.parametrize("kind", [
    pytest.param("integration", marks=pytest.mark.integration),
    pytest.param("live", marks=pytest.mark.live),
])
def test_opt_in_settings(kind):
    from tests.support import isolation

    assert os.getenv("VOYAGE_API_KEY") == "shell-key"
    assert os.getenv("EMBEDDING_PROVIDER") == "auto"
    assert os.getenv("FROM_ENV_FILE") == "yes"
    assert isolation.is_active() is False


def test_unit_settings_are_back(late_call):
    from tests.support import isolation

    assert os.getenv("VOYAGE_API_KEY") is None
    assert os.getenv("EMBEDDING_PROVIDER") == "placeholder"
    assert isolation.is_active() is True
'''


@pytest.fixture(scope="module")
def run_inner_tests(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    env_file = home / ".config" / "automem" / ".env"
    env_file.parent.mkdir(parents=True)
    env_file.write_text(
        "OPENAI_API_KEY=file-key\n"
        "QDRANT_COLLECTION=from-env-file\n"
        "FROM_ENV_FILE=yes\n"
        "PORT_SET_IN_SHELL_TOO=2\n"
        "AUTOMEM_TEST_BASE_URL=http://localhost:${PORT_SET_IN_SHELL_TOO}\n"
    )
    test_file = tmp_path_factory.mktemp("inner") / "test_inner.py"
    test_file.write_text(INNER_TESTS)
    command = [sys.executable, "-m", "pytest", "-c", str(ROOT / "pytest.ini")]
    command += ["-p", "tests.conftest", "-p", "no:cacheprovider", "-rA", str(test_file)]
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "AUTOMEM_API_TOKEN": "shell-token",
        "VOYAGE_API_KEY": "shell-key",
        "OPENAI_BASE_URL": "https://provider.invalid/v1",
        "EMBEDDING_PROVIDER": "auto",
        "PORT_SET_IN_SHELL_TOO": "1",
    }

    def run(*options):
        return subprocess.run(
            [*command, *options], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
        )

    return run


@pytest.fixture(scope="module")
def inner_run(run_inner_tests):
    return run_inner_tests()


def _results(run, outcome):
    return set(re.findall(rf"^{outcome} \S*::(\S+)", run.stdout, flags=re.MULTILINE))


def test_an_outside_call_fails_the_test_that_hid_it(inner_run):
    assert _results(inner_run, "ERROR") == {
        "test_connects_without_a_lookup[connect]",
        "test_connects_without_a_lookup[connect_ex]",
        "test_sends_without_a_connection",
        "test_looks_up_a_name",
    }
    assert "Outside calls: 192.0.2.1" in inner_run.stdout
    assert "Outside calls: provider.invalid" in inner_run.stdout


def test_an_outside_call_after_the_last_test_fails_the_run(run_inner_tests):
    run = run_inner_tests("-k", "test_unit_settings_are_back")

    assert _results(run, "PASSED") == {"test_unit_settings_are_back"}
    assert _results(run, "FAILED") | _results(run, "ERROR") == set()
    assert "Outside calls after the last check: 192.0.2.2" in run.stdout
    assert run.returncode == 1


def test_settings_reach_only_the_tests_that_opt_in(inner_run):
    assert _results(inner_run, "FAILED") == set(), inner_run.stdout
    assert {
        "test_unit_settings",
        "test_a_key_set_by_one_test_does_not_reach_the_next[second]",
        "test_reads_opt_in_switches_from_the_env_file",
        "test_opt_in_settings[integration]",
        "test_opt_in_settings[live]",
        "test_unit_settings_are_back",
        "test_may_use_this_machine",
    } <= _results(inner_run, "PASSED")
