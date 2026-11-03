"""Privacy guard: refuse every outgoing connection except to the model servers.

The agent's only network calls go to the Ollama hosts in OLLAMA_URL / OLLAMA_EMBED_URL
(default: this machine). install() patches socket connections for the whole process, so a
library that tries to send data anywhere else (telemetry, an update check, a hosted API)
fails loudly instead of leaking. Extra hosts can be allowed with DOCAGENT_ALLOWED_HOSTS
(comma separated). This is a second line of defence: in production the agent runs on a
network that has no route to the internet.
"""
from __future__ import annotations

import os
import socket
from urllib.parse import urlparse

_installed = False
_real_connect = socket.socket.connect
_real_create_connection = socket.create_connection


class BlockedConnection(ConnectionRefusedError):
    pass


def allowed_hosts() -> set[str]:
    hosts = {"127.0.0.1", "localhost", "::1"}
    for var in ("OLLAMA_URL", "OLLAMA_EMBED_URL"):
        if os.environ.get(var):
            hosts.add(urlparse(os.environ[var]).hostname or "")
    hosts |= {h.strip() for h in os.environ.get("DOCAGENT_ALLOWED_HOSTS", "").split(",") if h.strip()}
    resolved = set()
    for h in hosts:  # allow both the name and its addresses
        try:
            resolved |= {a[4][0] for a in socket.getaddrinfo(h, None)}
        except OSError:
            pass
    return hosts | resolved


def _check(host: str, allowed: set[str]) -> None:
    if host not in allowed:
        raise BlockedConnection(f"docagent netguard: outgoing connection to {host!r} blocked "
                                f"(allowed: model servers only)")


def install() -> set[str]:
    global _installed
    allowed = allowed_hosts()
    if _installed:
        return allowed

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _check(str(address[0]), allowed)
        return _real_connect(self, address)

    def create_connection(address, *args, **kwargs):
        _check(str(address[0]), allowed)
        return _real_create_connection(address, *args, **kwargs)

    socket.socket.connect = connect
    socket.create_connection = create_connection
    _installed = True
    return allowed
