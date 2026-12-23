"""vxdb.Client contract: return shapes, errors, timeouts, keep-alive, threads.

Up to 0.6.10 the client sent requests with httpx; it now uses the standard
library. These tests pin what callers see so it holds across that swap. Tests
against a fake server (http.server on a thread) always run; tests against the
real vxdb-server skip when the binary is missing.
"""

import base64
import http.server
import json
import math
import socket
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_server_client import find_server_binary
from vxdb.client import Client, RemoteCollection, VexClientError, _proxy_for

PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "request_method")


@pytest.fixture(autouse=True)
def no_proxy_env(monkeypatch):
    for name in PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server_url():
    binary = find_server_binary()
    if binary is None:
        pytest.skip("vxdb-server binary not found; run 'cargo build -p vxdb-server' first")
    port = free_port()
    proc = subprocess.Popen(
        [binary, "--host", "127.0.0.1", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    else:
        proc.kill()
        pytest.fail("vxdb-server did not start")
    yield f"http://127.0.0.1:{port}"
    proc.terminate()
    proc.wait(timeout=5)


@pytest.fixture
def client(server_url):
    c = Client(server_url)
    yield c
    c.close()
    with Client(server_url) as cleanup:
        for name in cleanup.list_collections():
            cleanup.delete_collection(name)


class FakeHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, like vxdb-server

    def setup(self):
        super().setup()
        self.server.connections += 1

    def reply(self):
        srv = self.server
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        srv.requests.append((self.command, self.path, self.headers, body))
        time.sleep(srv.delay)
        if srv.hangups:  # read the request, then hang up without answering
            srv.hangups -= 1
            self.close_connection = True
            return
        status, payload = srv.reply(self.command, self.path, body) if callable(srv.reply) else srv.reply
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        self.close_connection = srv.drop  # close without saying so, like a restarted server

    do_GET = do_POST = do_DELETE = do_CONNECT = reply

    def log_message(self, *args):
        pass


@pytest.fixture
def fake():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    srv.requests, srv.connections, srv.delay, srv.drop, srv.hangups = [], 0, 0, False, 0
    srv.reply = (200, b'{"collections": ["a"]}')
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def no_httpx(monkeypatch):
    monkeypatch.setitem(sys.modules, "httpx", None)  # `import httpx` now raises ImportError


# Real server: every public method and what it returns


def test_methods_and_return_shapes(client):
    coll = client.create_collection("shapes", dimension=3, metric="cosine", index="flat")
    assert isinstance(coll, RemoteCollection) and coll.name == "shapes"
    assert repr(coll) == "RemoteCollection(name='shapes')"
    assert client.list_collections() == ["shapes"]
    assert client.get_collection("shapes").count() == 0

    upserted = coll.upsert(
        ids=["a", "b"],
        vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        metadata=[{"color": "red"}, {"color": "green"}],
        documents=["red apple", "green pear"],
    )
    assert upserted == {"upserted": 2}
    assert coll.upsert(ids=["c"], vectors=[[0.0, 0.0, 1.0]]) == {"upserted": 1}
    assert coll.count() == 3

    hits = coll.query(vector=[1.0, 0.0, 0.0], top_k=2)
    assert [h["id"] for h in hits] == ["a", "b"]
    assert hits[0] == {
        "id": "a",
        "score": hits[0]["score"],
        "distance": hits[0]["score"],
        "metadata": {"color": "red"},
        "document": "red apple",
    }
    assert isinstance(hits[0]["score"], float)
    assert coll.query(vector=[0.0, 0.0, 1.0], top_k=1)[0] == {"id": "c", "score": 0.0, "distance": 0.0, "metadata": {}}
    assert [h["id"] for h in coll.query(vector=[1.0, 0.0, 0.0], filter={"color": {"$eq": "green"}})] == ["b"]
    assert [h["id"] for h in coll.keyword_search("pear")] == ["b"]
    assert coll.hybrid_query(vector=[1.0, 0.0, 0.0], query="apple", top_k=1)[0]["id"] == "a"

    assert coll.delete(ids=["a", "zzz"]) == [True, False]
    assert client.delete_collection("shapes") is None
    assert client.list_collections() == []


def test_server_errors_raise_vexclienterror(client):
    client.create_collection("dup", dimension=3)
    coll = client.get_collection("dup")
    with pytest.raises(VexClientError, match=r"^409: .*dup"):
        client.create_collection("dup", dimension=3)
    with pytest.raises(VexClientError, match=r"^400: "):
        client.create_collection("bad", dimension=3, metric="nope")
    with pytest.raises(VexClientError, match=r"^404: .*missing"):
        client.get_collection("missing").count()
    with pytest.raises(VexClientError, match=r"^404: .*missing"):
        client.delete_collection("missing")
    with pytest.raises(VexClientError, match=r"^400: "):
        coll.upsert(ids=["a"], vectors=[[1.0, 0.0]])  # wrong dimension
    # axum rejects a body it cannot deserialize with 422 and a plain-text reason
    with pytest.raises(VexClientError, match=r"^422: Failed to deserialize the JSON body"):
        coll.query(vector=[1.0, 0.0, 0.0], top_k=-1)


def test_collection_names_with_spaces_and_unicode(client):
    for name in ("my docs", "café", "50%off"):
        coll = client.create_collection(name, dimension=3)
        coll.upsert(ids=["a"], vectors=[[1.0, 0.0, 0.0]])
        assert coll.count() == 1
        client.delete_collection(name)
    assert client.list_collections() == []


def test_collection_names_with_url_delimiters(client):
    # 0.6.10 sent these raw, so the server saw a different path; now they are escaped
    for name in ("a?b", "a#b"):
        coll = client.create_collection(name, dimension=3)
        assert coll.count() == 0
        client.delete_collection(name)
    assert client.list_collections() == []


def test_one_client_shared_by_threads(client):
    coll = client.create_collection("threads", dimension=3)

    def work(t):
        for i in range(25):
            coll.upsert(ids=[f"{t}-{i}"], vectors=[[1.0, t + 1.0, i + 1.0]])
            assert coll.query(vector=[1.0, t + 1.0, i + 1.0], top_k=1)[0]["id"] == f"{t}-{i}"

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))
    assert coll.count() == 200


# Fake server: request format, error details, connections, transport errors


def test_request_format_and_base_url(fake):
    fake.reply = (200, b'{"upserted": 1}')
    with Client(fake.url + "/prefix/") as c:
        assert repr(c) == f"Client(base_url='{fake.url}/prefix')"
        c.get_collection("docs").upsert(ids=["a"], vectors=[[0.5, 1.0]], documents=["é"])
    method, path, headers, body = fake.requests[0]
    assert (method, path) == ("POST", "/prefix/collections/docs/upsert")
    assert headers["Content-Type"] == "application/json"
    assert "Authorization" not in headers
    assert json.loads(body) == {"ids": ["a"], "vectors": [[0.5, 1.0]], "documents": ["é"]}


def test_userinfo_in_base_url_sends_basic_auth(fake):
    host = fake.url.removeprefix("http://")
    with Client(f"http://user:p%40ss@{host}") as c:
        c.list_collections()
    assert fake.requests[0][2]["Authorization"] == "Basic " + base64.b64encode(b"user:p@ss").decode()


def test_default_url_and_timeout():
    c = Client()
    assert repr(c) == "Client(base_url='http://localhost:8080')"
    assert c._timeout == 30.0
    c.close()


def test_base_url_without_http_scheme_is_rejected():
    for url in ("localhost:8080", "ftp://localhost", "http://"):
        with pytest.raises(ValueError):
            Client(url)


@pytest.mark.parametrize(
    "status, body, detail",
    [
        (500, b'{"error": "boom"}', "boom"),
        (500, b'{"error": null}', "None"),
        (500, b'{"message": "x"}', '{"message": "x"}'),
        (500, b'["x"]', '["x"]'),
        (502, b"Bad Gateway", "Bad Gateway"),
        (503, b"", ""),
        (404, b"\xff", "�"),
    ],
)
def test_error_status_and_detail(fake, status, body, detail):
    fake.reply = (status, body)
    with Client(fake.url) as c:
        for call in (c.list_collections, lambda: c.create_collection("x", 3), lambda: c.delete_collection("x")):
            with pytest.raises(VexClientError) as e:
                call()
            assert str(e.value) == f"{status}: {detail}"


def test_no_content_and_non_json_bodies(fake):
    fake.reply = (204, b"")
    with Client(fake.url) as c:
        assert c.get_collection("x").upsert(ids=["a"], vectors=[[1.0]]) == {}
        assert c.delete_collection("x") is None
        fake.reply = (200, b"not json")
        with pytest.raises(json.JSONDecodeError):
            c.list_collections()


def test_nan_is_refused_before_sending(fake):
    with Client(fake.url) as c, pytest.raises(ValueError):
        c.get_collection("x").upsert(ids=["a"], vectors=[[math.nan]])
    assert fake.requests == []


def test_keeps_one_connection_alive(fake):
    with Client(fake.url) as c:
        for _ in range(20):
            assert c.list_collections() == ["a"]
    assert fake.connections == 1


def test_reconnects_when_server_drops_idle_connection(fake):
    fake.drop = True
    with Client(fake.url) as c:
        for _ in range(3):
            assert c.list_collections() == ["a"]
    assert fake.connections == 3
    assert len(fake.requests) == 3


def test_dropped_idle_connection_never_repeats_a_delete(fake):
    deleted = set()

    def reply(method, path, body):
        ids = json.loads(body)["ids"]
        found = [i not in deleted for i in ids]
        deleted.update(ids)
        return 200, json.dumps({"deleted": found}).encode()

    fake.reply, fake.drop = reply, True  # the server closes each connection after answering
    with Client(fake.url) as c:
        coll = c.get_collection("x")
        assert coll.delete(["a"]) == [True]
        for _ in range(3):
            time.sleep(0.05)  # idle long enough for the server's close to arrive
            assert coll.delete(["a"]) == [False]
    assert len(fake.requests) == 4
    assert fake.connections == 4


def test_retries_only_requests_safe_to_repeat(fake, no_httpx):
    with Client(fake.url) as c:
        c.list_collections()  # leaves a kept-alive connection
        fake.hangups = 1  # the server reads the next request, then hangs up
        assert c.list_collections() == ["a"]  # safe to repeat: resent on a new connection
        assert len(fake.requests) == 3
        for call in (
            lambda: c.get_collection("x").delete(["a"]),
            lambda: c.create_collection("x", 3),
            lambda: c.delete_collection("x"),
        ):
            sent = len(fake.requests)
            fake.hangups = 1
            with pytest.raises(ConnectionError):
                call()  # may have been applied: never resent
            assert len(fake.requests) == sent + 1
            c.list_collections()  # reopen a kept-alive connection for the next call


def test_threads_share_a_pool(fake):
    fake.delay = 0.01
    with Client(fake.url) as c, ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda _: c.list_collections(), range(40))) == [["a"]] * 40
    assert 1 <= fake.connections <= 4


def test_context_manager_and_close(fake):
    c = Client(fake.url)
    with c as entered:
        assert entered is c
        c.list_collections()
    with pytest.raises(RuntimeError, match="closed"):
        c.list_collections()
    c.close()  # a second close is fine


def test_transport_errors_are_stdlib_types(fake, no_httpx):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with Client(fake.url) as c:
            assert c.list_collections() == ["a"]
        with pytest.raises(ConnectionRefusedError) as e:
            Client(f"http://127.0.0.1:{free_port()}").list_collections()
        assert type(e.value) is ConnectionRefusedError

        c = Client(fake.url)
        c._timeout, fake.delay = 0.2, 1
        with pytest.raises(TimeoutError):
            c.list_collections()

        fake.delay, fake.hangups = 0, 1
        with pytest.raises(ConnectionError):
            Client(fake.url).list_collections()


def test_import_vxdb_loads_no_http_stack():
    code = "import sys, vxdb; print([m for m in ('httpx', 'http.client', 'ssl') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


# Until 0.7: with httpx installed, transport errors also match the httpx types 0.6.10 raised


def test_transport_errors_still_match_httpx_types(fake):
    httpx = pytest.importorskip("httpx")
    with pytest.warns(DeprecationWarning, match="httpx") as w, pytest.raises(httpx.ConnectError) as e:
        Client(f"http://127.0.0.1:{free_port()}").list_collections()
    assert isinstance(e.value, ConnectionRefusedError)
    assert w[0].filename == __file__  # the warning points at the caller

    c = Client(fake.url)
    c._timeout, fake.delay = 0.2, 1
    with pytest.warns(DeprecationWarning), pytest.raises(httpx.ReadTimeout) as e:
        c.get_collection("x").count()
    assert isinstance(e.value, TimeoutError)

    fake.delay, fake.hangups = 0, 1
    with pytest.warns(DeprecationWarning), pytest.raises(httpx.RemoteProtocolError) as e:
        Client(fake.url).list_collections()
    assert isinstance(e.value, ConnectionError)


# Proxies: HTTP_PROXY, HTTPS_PROXY, ALL_PROXY and NO_PROXY, picked the way httpx picks them


def test_http_goes_through_proxy_with_absolute_url(fake, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", fake.url.replace("http://", "http://user:p%40ss@"))
    with Client("http://vxdb.example:9/pre") as c:
        assert c.list_collections() == ["a"]
    method, path, headers, _ = fake.requests[0]
    assert (method, path) == ("GET", "http://vxdb.example:9/pre/collections")
    assert headers["Host"] == "vxdb.example:9"
    assert headers["Proxy-Authorization"] == "Basic " + base64.b64encode(b"user:p@ss").decode()


def test_https_goes_through_connect_tunnel(fake, monkeypatch, no_httpx):
    monkeypatch.setenv("https_proxy", fake.url.replace("http://", "http://user:pw@"))
    fake.reply = (407, b"")
    with pytest.raises(OSError, match="407"), Client("https://vxdb.example:8443") as c:
        c.list_collections()
    method, path, headers, _ = fake.requests[0]
    assert (method, path) == ("CONNECT", "vxdb.example:8443")
    assert headers["Proxy-Authorization"] == "Basic " + base64.b64encode(b"user:pw").decode()


def test_no_proxy_bypasses_the_proxy(fake, monkeypatch, no_httpx):
    monkeypatch.setenv("ALL_PROXY", f"http://127.0.0.1:{free_port()}")  # nothing listens there
    monkeypatch.setenv("NO_PROXY", "other.example, 127.0.0.1")
    with Client(fake.url) as c:
        assert c.list_collections() == ["a"]
    monkeypatch.setenv("NO_PROXY", "other.example")
    with pytest.raises(ConnectionRefusedError), Client(fake.url) as c:
        c.list_collections()


H = "db.example.com"


@pytest.mark.parametrize(
    "env, scheme, host, port, expected",
    [
        ({}, "http", H, None, None),
        ({"HTTP_PROXY": "p:1"}, "http", H, None, "p:1"),
        ({"HTTP_PROXY": "p:1"}, "https", H, None, None),
        ({"ALL_PROXY": "a:1"}, "https", H, None, "a:1"),
        ({"HTTP_PROXY": "p:1", "ALL_PROXY": "a:1"}, "http", H, None, "p:1"),
        ({"http_proxy": "l:1", "HTTP_PROXY": "u:1"}, "http", H, None, "l:1"),
        ({"http_proxy": "", "HTTP_PROXY": "u:1"}, "http", H, None, None),
        ({"HTTP_PROXY": "p:1", "REQUEST_METHOD": "GET"}, "http", H, None, None),
        ({"http_proxy": "p:1", "REQUEST_METHOD": "GET"}, "http", H, None, "p:1"),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "*"}, "http", H, None, None),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "example.com"}, "http", H, None, None),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "EXAMPLE.com"}, "http", "example.com", None, None),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": ".example.com"}, "http", H, None, None),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": ".example.com"}, "http", "example.com", None, "p:1"),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "xample.com"}, "http", H, None, "p:1"),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "other.org, example.com"}, "http", H, None, None),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "example.com:8080"}, "http", H, 8080, None),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "example.com:8080"}, "http", H, 9, "p:1"),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "http://example.com"}, "http", H, None, "p:1"),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "http://*.example.com"}, "http", H, None, None),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "http://*"}, "http", H, None, "p:1"),  # ties with the proxy; httpx keeps it
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "https://db.example.com"}, "http", H, None, "p:1"),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "*.example.com"}, "http", H, None, "p:1"),  # httpx matches nothing
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "127.0.0.1"}, "http", "127.0.0.1", None, None),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "10.0.0.0/8"}, "http", "10.1.2.3", None, "p:1"),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "::1"}, "http", "::1", None, None),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "localhost"}, "http", "localhost", None, None),
        ({"HTTP_PROXY": "p:1", "NO_PROXY": "localhost"}, "http", "app.localhost", None, "p:1"),
        ({"HTTP_PROXY": "p:1", "no_proxy": "", "NO_PROXY": "*"}, "http", H, None, "p:1"),
    ],
)
def test_proxy_selection(monkeypatch, env, scheme, host, port, expected):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert _proxy_for(scheme, host, port) == expected


def test_unsupported_proxies_are_refused(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "https://proxy.example:3128")
    with pytest.raises(ValueError, match="unsupported proxy"):
        Client("https://vxdb.example")
    monkeypatch.setenv("HTTP_PROXY", "socks5://proxy.example:1080")
    with pytest.raises(ValueError, match="unsupported proxy"):
        Client("http://vxdb.example")
