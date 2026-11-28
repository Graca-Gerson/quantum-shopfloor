"""Shared fixtures: the whole suite runs without network access, and loads scripts by path.

The network guard is session-wide and automatic. Any attempt to resolve a remote host name or
to connect an internet socket raises :class:`NetworkBlockedError`, so no test can reach IBM (or
anything else) by accident, even through a library deep in the stack. Loopback and Unix-domain
sockets stay allowed: notebook kernels and other local processes talk over them.
"""

from __future__ import annotations

import importlib.util
import ipaddress
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_INTERNET_FAMILIES = (socket.AF_INET, socket.AF_INET6)


class NetworkBlockedError(RuntimeError):
    """Raised when a test tries to use the network."""


def _is_loopback(host) -> bool:
    if host in (None, "localhost"):
        return True
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False  # a host name other than localhost would need a DNS lookup


def _guarded_connect(original):
    def connect(self, address, *args, **kwargs):
        if self.family in _INTERNET_FAMILIES and not _is_loopback(address[0]):
            raise NetworkBlockedError(f"network access attempted in a test: {address[0]}")
        return original(self, address, *args, **kwargs)

    return connect


def _guarded_getaddrinfo(original):
    def getaddrinfo(host, *args, **kwargs):
        if not _is_loopback(host):
            raise NetworkBlockedError(f"host name lookup attempted in a test: {host}")
        return original(host, *args, **kwargs)

    return getaddrinfo


@pytest.fixture(scope="session", autouse=True)
def no_network():
    """Block remote connections and host name lookups for the whole test session."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", _guarded_connect(socket.socket.connect))
        patch.setattr(socket.socket, "connect_ex", _guarded_connect(socket.socket.connect_ex))
        patch.setattr(socket, "getaddrinfo", _guarded_getaddrinfo(socket.getaddrinfo))
        yield


def load_script(name: str):
    """Import ``scripts/<name>.py`` from its path (scripts are not part of the package).

    Parameters
    ----------
    name : str
        Script name without the ``.py`` suffix.

    Returns
    -------
    module
        The imported script.
    """
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run_ibm():
    """Import the hardware script."""
    return load_script("run_ibm")


@pytest.fixture(scope="module")
def run_notebooks():
    """Import the notebook runner."""
    return load_script("run_notebooks")
