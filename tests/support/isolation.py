"""Keep unit tests away from a developer's settings and from the network.

``automem.config`` loads the nearest ``.env`` on import. That search walks up the folders, so a
worktree finds the main checkout's file too. With a real provider key in it, unit tests sent
their texts to the provider, and passed all the same, because the server uses placeholder
vectors when a call fails. Without a key, FastEmbed asked huggingface.co for its model.

Isolation is on by default, so it also covers imports, fixtures and background threads:

* ``.env`` files, provider settings and API tokens are ignored, and embeddings are placeholders.
* A call to another machine is refused. It is also recorded, because the server hides the error.

It is off while an ``integration`` or ``live`` test runs. Those get the shell's settings, and
the ``.env`` files that the code under test has loaded.

Child processes and native libraries such as gRPC are not watched. Nor is a thread that a unit
test leaves behind, for as long as an ``integration`` or ``live`` test of the same run lasts.
"""

import ipaddress
import os
import socket
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List

import dotenv

_USER_ENV_FILE = Path.home() / ".config" / "automem" / ".env"
# Dropped from the shell as well: .envrc exports the file above.
_DEVELOPER_PREFIXES = (
    "ADMIN_API_TOKEN",
    "AUTOMEM_API_TOKEN",
    "CLASSIFICATION_",
    "EMBEDDING_",
    "OLLAMA_",
    "OPENAI_",
    "VOYAGE_",
)
# Settings of the integration tests. They are read on import, and .env.example lists them.
_OPT_IN_PREFIXES = (
    "AUTOMEM_ALLOW_LIVE",
    "AUTOMEM_RUN_",
    "AUTOMEM_START_DOCKER",
    "AUTOMEM_STOP_DOCKER",
    "AUTOMEM_TEST_",
)

_real_load_dotenv = dotenv.load_dotenv
_real_getaddrinfo = socket.getaddrinfo
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_sendto = socket.socket.sendto

_active = False
_opt_in_settings: Dict[str, str] = {}
_outside_calls: List[str] = []


class OutsideCallError(RuntimeError):
    """A unit test tried to reach another machine."""


def install() -> None:
    """Turn isolation on. Call this before anything imports ``automem.config``."""
    global _active

    _opt_in_settings.update(os.environ)
    for name in _opt_in_settings:
        if name.startswith(_DEVELOPER_PREFIXES) or name.endswith("_API_KEY"):
            del os.environ[name]
    os.environ["EMBEDDING_PROVIDER"] = "placeholder"

    dotenv.load_dotenv = _load_dotenv
    socket.getaddrinfo = _getaddrinfo
    socket.socket.connect = _connect
    socket.socket.connect_ex = _connect_ex
    socket.socket.sendto = _sendto
    _active = True


def is_active() -> bool:
    return _active


@contextmanager
def settings_for_test(*, opt_in: bool) -> Iterator[None]:
    """Give one test its settings, and undo what it leaves in ``os.environ``."""
    global _active

    before = dict(os.environ)
    if opt_in:
        _set_environ(_opt_in_settings)
        _active = False
    try:
        yield
    finally:
        _active = True
        _set_environ(before)


def take_outside_calls() -> List[str]:
    """Return the hosts that were refused since the last call."""
    calls = _outside_calls[:]
    del _outside_calls[: len(calls)]
    return calls


def _set_environ(values: Dict[str, str]) -> None:
    for name in set(os.environ) - set(values):
        os.environ.pop(name, None)
    os.environ.update(values)


def _load_dotenv(dotenv_path: Any = None, stream: Any = None, *args: Any, **kwargs: Any) -> bool:
    """Keep the developer's files for opt-in tests. Load a file that a test names itself."""
    if stream is None and (dotenv_path is None or Path(dotenv_path) == _USER_ENV_FILE):
        _load_for_opt_in_tests(dotenv_path, *args, **kwargs)
        if _active:
            return False
    return _real_load_dotenv(dotenv_path, stream, *args, **kwargs)


def _load_for_opt_in_tests(dotenv_path: Any, *args: Any, **kwargs: Any) -> None:
    """Load a file as the real function does, on top of the settings that opt-in tests have."""
    before = dict(os.environ)
    _set_environ(_opt_in_settings)
    try:
        _real_load_dotenv(dotenv_path, None, *args, **kwargs)
        _opt_in_settings.update(os.environ)
    finally:
        _set_environ(before)
    for name, value in _opt_in_settings.items():
        if name.startswith(_OPT_IN_PREFIXES):
            os.environ.setdefault(name, value)


def _check_host(host: Any) -> None:
    if not _active or _is_this_machine(host):
        return
    _outside_calls.append(str(host))
    raise OutsideCallError(f"Unit tests must not call other machines: {host}")


def _is_this_machine(host: Any) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not host or host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
    _check_host(host)
    return _real_getaddrinfo(host, *args, **kwargs)


def _check_address(client: socket.socket, address: Any) -> None:
    if client.family in (socket.AF_INET, socket.AF_INET6):
        _check_host(address[0])


def _connect(self: socket.socket, address: Any) -> None:
    _check_address(self, address)
    return _real_connect(self, address)


def _connect_ex(self: socket.socket, address: Any) -> int:
    _check_address(self, address)
    return _real_connect_ex(self, address)


def _sendto(self: socket.socket, data: Any, *flags_and_address: Any) -> int:
    _check_address(self, flags_and_address[-1])
    return _real_sendto(self, data, *flags_and_address)
