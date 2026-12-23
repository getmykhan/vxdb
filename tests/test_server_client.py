"""Integration tests: Python client against vxdb HTTP server.

These tests start the server binary, run client operations, and verify results.
They require:
  - the `vxdb-server` binary on PATH (``pip install vxdb-server``) or built
    locally (``cargo build -p vxdb-server``); the suite auto-skips otherwise;
  - the `vxdb` package importable (installed wheel, or ``PYTHONPATH=python``).
"""

import os
import shutil
import signal
import subprocess
import time
import urllib.request

import pytest


def find_server_binary():
    """Locate the vxdb-server binary.

    Prefers a binary already on PATH (i.e. installed from the ``vxdb-server``
    wheel via ``pip install vxdb-server``), so this suite validates the shipped
    artifact. Falls back to the cargo target directory for local-from-source
    runs (``cargo build -p vxdb-server``).
    """
    on_path = shutil.which("vxdb-server")
    if on_path:
        return on_path

    base = os.path.join(os.path.dirname(__file__), "..")
    candidates = [
        os.path.join(base, "target", "debug", "vxdb-server"),
        os.path.join(base, "target", "release", "vxdb-server"),
    ]
    # Also check CARGO_TARGET_DIR env var
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.insert(0, os.path.join(cargo_target, "debug", "vxdb-server"))
        candidates.insert(1, os.path.join(cargo_target, "release", "vxdb-server"))

    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


SERVER_PORT = 18932  # random high port to avoid conflicts


@pytest.fixture(scope="module")
def server():
    """Start the vxdb server and yield. Kill it after tests."""
    binary = find_server_binary()
    if binary is None:
        pytest.skip("vxdb-server binary not found; run 'cargo build -p vxdb-server' first")

    proc = subprocess.Popen(
        [binary, "--host", "127.0.0.1", "--port", str(SERVER_PORT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Wait for server to be ready
    import urllib.request

    for _ in range(30):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/collections", timeout=1.0).close()
            break
        except Exception:
            time.sleep(0.1)
    else:
        proc.kill()
        pytest.fail("Server did not start in time")

    yield proc

    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=5)


@pytest.fixture
def client(server):
    from vxdb.client import Client

    c = Client(f"http://127.0.0.1:{SERVER_PORT}")
    yield c
    # Clean up collections after each test
    for name in c.list_collections():
        c.delete_collection(name)
    c.close()


def test_create_and_list(client):
    client.create_collection("test_col", dimension=3)
    names = client.list_collections()
    assert "test_col" in names


def test_upsert_and_query(client):
    coll = client.create_collection("docs", dimension=3, metric="cosine")
    coll.upsert(
        ids=["a", "b", "c"],
        vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.1, 0.0]],
    )
    assert coll.count() == 3

    results = coll.query(vector=[1.0, 0.0, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0]["id"] == "a"
    assert all(r["distance"] == r["score"] for r in results)


def test_upsert_with_metadata(client):
    coll = client.create_collection("meta", dimension=3)
    coll.upsert(
        ids=["a"],
        vectors=[[1.0, 0.0, 0.0]],
        metadata=[{"color": "red", "price": 42}],
    )
    results = coll.query(vector=[1.0, 0.0, 0.0], top_k=1)
    assert results[0]["metadata"]["color"] == "red"
    assert results[0]["metadata"]["price"] == 42


def test_filtered_query(client):
    coll = client.create_collection("filtered", dimension=3)
    coll.upsert(
        ids=["a", "b", "c"],
        vectors=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.8, 0.2, 0.0]],
        metadata=[{"color": "red"}, {"color": "blue"}, {"color": "red"}],
    )
    results = coll.query(
        vector=[1.0, 0.0, 0.0],
        top_k=10,
        filter={"color": {"$eq": "red"}},
    )
    assert len(results) == 2
    assert all(r["metadata"]["color"] == "red" for r in results)


def test_delete_vectors(client):
    coll = client.create_collection("deltest", dimension=3)
    coll.upsert(
        ids=["a", "b"],
        vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    deleted = coll.delete(ids=["a"])
    assert deleted == [True]
    assert coll.count() == 1


def test_delete_collection(client):
    client.create_collection("to_delete", dimension=3)
    client.delete_collection("to_delete")
    assert "to_delete" not in client.list_collections()


# --- Persistence: vxdb-server --path -----------------------------------------
# Each test runs its own server on PATH_PORT over a tmp store and stops it with a
# signal, so the in-memory module fixture above never sees these collections.

PATH_PORT = SERVER_PORT + 1


def _start_path_server(args, env=None):
    binary = find_server_binary()
    if binary is None:
        pytest.skip("vxdb-server binary not found; run 'cargo build -p vxdb-server' first")
    proc = subprocess.Popen(
        [binary, "--host", "127.0.0.1", "--port", str(PATH_PORT), *args],
        env={**os.environ, **(env or {})},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    url = f"http://127.0.0.1:{PATH_PORT}"
    for _ in range(200):
        try:
            urllib.request.urlopen(url + "/collections", timeout=1).read()
            return proc, url
        except OSError:
            if proc.poll() is not None:
                break
            time.sleep(0.05)
    proc.kill()
    pytest.fail(f"server did not start: {proc.communicate()[1].decode()}")


def _stop(proc, sig=signal.SIGTERM):
    proc.send_signal(sig)
    return proc.wait(timeout=10)


NOTES = dict(
    ids=["a", "b", "c", "d"],
    vectors=[[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [0.9, 0.1]],
    metadata=[{"n": 0}, {"n": 1}, {"n": 2}, {"n": 3}],
    documents=["apple pie", "banana bread", "cherry tart", "apple crumble"],
)


def _assert_notes(coll):
    assert coll.count() == 4
    top = coll.query(vector=[1.0, 0.0], top_k=1)[0]
    assert (top["id"], top["document"], top["metadata"]) == ("a", "apple pie", {"n": 0})
    assert {r["id"] for r in coll.keyword_search("apple", top_k=10)} == {"a", "d"}


def test_path_survives_sigterm_restart(tmp_path):
    from vxdb.client import Client

    store = tmp_path / "store"
    proc, url = _start_path_server(["--path", str(store)])
    try:
        with Client(url) as c:
            coll = c.create_collection("notes", dimension=2, index="hnsw")
            coll.upsert(**NOTES)
            _assert_notes(coll)
    finally:
        rc = _stop(proc)
    assert rc == 0, proc.stderr.read().decode()
    # Shutdown closed the store like an embedded close: both indexes saved.
    assert (store / "collections" / "notes" / "index.vxs").exists()
    assert (store / "collections" / "notes" / "text.vxs").exists()

    proc, url = _start_path_server(["--path", str(store)])
    try:
        with Client(url) as c:
            assert c.list_collections() == ["notes"]
            _assert_notes(c.get_collection("notes"))
    finally:
        _stop(proc)


def test_path_survives_kill_9(tmp_path):
    from vxdb.client import Client

    env = {"VXDB_PATH": str(tmp_path / "store")}
    proc, url = _start_path_server([], env=env)
    try:
        with Client(url) as c:
            c.create_collection("notes", dimension=2, index="hnsw").upsert(**NOTES)
    finally:
        _stop(proc, signal.SIGKILL)

    proc, url = _start_path_server([], env=env)
    try:
        with Client(url) as c:
            _assert_notes(c.get_collection("notes"))
    finally:
        _stop(proc)


def test_path_server_and_embedded_share_a_store(tmp_path):
    import vxdb
    from vxdb.client import Client

    store = str(tmp_path / "store")
    every = {"s1", "s2", "s3", "e1", "e2"}
    proc, url = _start_path_server(["--path", store])
    try:
        with Client(url) as c:
            srv = c.create_collection("shared", dimension=2)
            srv.upsert(ids=["s1", "s2"], vectors=[[1.0, 0.0], [0.9, 0.1]], documents=["server one", "server two"])
            db = vxdb.Database(path=store)
            db.get_collection("shared").upsert(
                ids=["e1", "e2"], vectors=[[0.0, 1.0], [0.1, 0.9]], documents=["embedded one", "embedded two"]
            )
            db.close()
            srv.upsert(ids=["s3"], vectors=[[0.7, 0.3]], documents=["server three"])
    finally:
        rc = _stop(proc)
    assert rc == 0

    db = vxdb.Database(path=store)
    coll = db.get_collection("shared")
    assert coll.count() == 5
    assert {r["id"] for r in coll.query(vector=[1.0, 0.0], top_k=10)} == every
    assert {r["id"] for r in coll.keyword_search("one", top_k=10)} == {"s1", "e1"}
    db.close()

    proc, url = _start_path_server(["--path", store])
    try:
        with Client(url) as c:
            coll = c.get_collection("shared")
            assert coll.count() == 5
            assert {r["id"] for r in coll.query(vector=[1.0, 0.0], top_k=10)} == every
            assert {r["id"] for r in coll.keyword_search("embedded", top_k=10)} == {"e1", "e2"}
    finally:
        _stop(proc)


def test_path_unusable_exits_with_a_message(tmp_path):
    binary = find_server_binary()
    if binary is None:
        pytest.skip("vxdb-server binary not found; run 'cargo build -p vxdb-server' first")
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("")
    r = subprocess.run(
        [binary, "--port", str(PATH_PORT), "--path", str(not_a_dir)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert r.returncode == 1
    assert str(not_a_dir) in r.stderr
    assert "panicked" not in r.stderr
