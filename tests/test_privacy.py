"""The privacy guard blocks every outgoing connection except to the model servers."""
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docagent import netguard  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def guard():
    netguard.install()


def test_internet_is_blocked():
    with pytest.raises(netguard.BlockedConnection):
        socket.create_connection(("93.184.215.14", 443), timeout=2)  # a public address


def test_raw_socket_is_blocked():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with pytest.raises(netguard.BlockedConnection):
        s.connect(("1.1.1.1", 80))
    s.close()


def test_urllib_is_blocked():
    import urllib.request
    with pytest.raises(Exception) as e:
        urllib.request.urlopen("http://93.184.215.14/", timeout=2)
    assert "blocked" in repr(e.value)


def test_localhost_is_allowed():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.create_connection(server.getsockname(), timeout=2)  # must not raise
    client.close()
    server.close()
