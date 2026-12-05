"""End-to-end tests for vxdb embedded mode (PyO3 bindings)."""

import subprocess
import sys

import pytest
import vxdb


def test_create_database():
    db = vxdb.Database()
    assert repr(db) == "Database(collections=0)"


def test_create_collection():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3, metric="cosine")
    assert repr(coll) == "Collection(name='docs')"
    assert coll.count() == 0


def test_list_collections():
    db = vxdb.Database()
    db.create_collection("a", dimension=3)
    db.create_collection("b", dimension=3)
    names = sorted(db.list_collections())
    assert names == ["a", "b"]


def test_delete_collection():
    db = vxdb.Database()
    db.create_collection("docs", dimension=3)
    db.delete_collection("docs")
    assert db.list_collections() == []


def test_duplicate_collection_raises():
    db = vxdb.Database()
    db.create_collection("docs", dimension=3)
    with pytest.raises(ValueError, match="already exists"):
        db.create_collection("docs", dimension=3)


def test_upsert_and_query():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3, metric="cosine")

    coll.upsert(
        ids=["a", "b", "c"],
        vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.1, 0.0]],
    )
    assert coll.count() == 3

    results = coll.query(vector=[1.0, 0.0, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0]["id"] == "a"
    assert results[0]["score"] < 0.01  # near-zero distance


def test_upsert_with_metadata():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3)

    coll.upsert(
        ids=["a"],
        vectors=[[1.0, 0.0, 0.0]],
        metadata=[{"color": "red", "price": 42}],
    )

    results = coll.query(vector=[1.0, 0.0, 0.0], top_k=1)
    assert results[0]["metadata"]["color"] == "red"
    assert results[0]["metadata"]["price"] == 42


def test_filtered_query():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3)

    coll.upsert(
        ids=["a", "b", "c"],
        vectors=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.8, 0.2, 0.0]],
        metadata=[
            {"color": "red"},
            {"color": "blue"},
            {"color": "red"},
        ],
    )

    results = coll.query(
        vector=[1.0, 0.0, 0.0],
        top_k=10,
        filter={"color": {"$eq": "red"}},
    )
    assert len(results) == 2
    assert all(r["metadata"]["color"] == "red" for r in results)


def test_filtered_query_numeric():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3)

    coll.upsert(
        ids=["cheap", "mid", "expensive"],
        vectors=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.8, 0.2, 0.0]],
        metadata=[{"price": 10}, {"price": 50}, {"price": 200}],
    )

    results = coll.query(
        vector=[1.0, 0.0, 0.0],
        top_k=10,
        filter={"price": {"$lte": 50}},
    )
    assert len(results) == 2
    assert all(r["metadata"]["price"] <= 50 for r in results)


def test_delete_vectors():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3)

    coll.upsert(
        ids=["a", "b"],
        vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    assert coll.count() == 2

    deleted = coll.delete(ids=["a"])
    assert deleted == [True]
    assert coll.count() == 1


def test_upsert_overwrites():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3)

    coll.upsert(ids=["a"], vectors=[[1.0, 0.0, 0.0]])
    coll.upsert(ids=["a"], vectors=[[0.0, 1.0, 0.0]])
    assert coll.count() == 1

    results = coll.query(vector=[0.0, 1.0, 0.0], top_k=1)
    assert results[0]["id"] == "a"
    assert results[0]["score"] < 0.01


def test_euclidean_metric():
    db = vxdb.Database()
    coll = db.create_collection("euc", dimension=2, metric="euclidean")

    coll.upsert(
        ids=["origin", "near", "far"],
        vectors=[[0.0, 0.0], [1.0, 0.0], [10.0, 10.0]],
    )

    results = coll.query(vector=[0.0, 0.0], top_k=3)
    assert results[0]["id"] == "origin"
    assert results[1]["id"] == "near"
    assert results[2]["id"] == "far"


def test_dot_product_metric():
    db = vxdb.Database()
    coll = db.create_collection("dot", dimension=2, metric="dot")

    coll.upsert(
        ids=["aligned", "orthogonal"],
        vectors=[[1.0, 0.0], [0.0, 1.0]],
    )

    results = coll.query(vector=[1.0, 0.0], top_k=2)
    assert results[0]["id"] == "aligned"


def test_hnsw_index():
    db = vxdb.Database()
    coll = db.create_collection("hnsw_test", dimension=3, index="hnsw")

    coll.upsert(
        ids=["a", "b", "c"],
        vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.1, 0.0]],
    )

    results = coll.query(vector=[1.0, 0.0, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0]["id"] == "a"


def test_get_collection():
    db = vxdb.Database()
    db.create_collection("docs", dimension=3)
    coll = db.get_collection("docs")
    assert repr(coll) == "Collection(name='docs')"


def test_get_nonexistent_collection_raises():
    db = vxdb.Database()
    with pytest.raises(ValueError, match="not found"):
        db.get_collection("nope")


def test_invalid_metric_raises():
    db = vxdb.Database()
    with pytest.raises(ValueError, match="unknown metric"):
        db.create_collection("docs", dimension=3, metric="invalid")


def test_embedding_function_interface():
    from vxdb.embedding import EmbeddingFunction

    class MockEmbedder(EmbeddingFunction):
        def embed(self, texts):
            return [[float(i)] * 3 for i, _ in enumerate(texts)]

    embedder = MockEmbedder()
    vectors = embedder.embed(["hello", "world"])
    assert len(vectors) == 2
    assert vectors[0] == [0.0, 0.0, 0.0]
    assert vectors[1] == [1.0, 1.0, 1.0]


def test_version_matches_package_metadata():
    # __version__ must never drift from the installed package version.
    import importlib.metadata

    assert vxdb.__version__ == importlib.metadata.version("vxdb")


def test_embedding_function_end_to_end():
    # The documented EmbeddingFunction workflow must actually work: subclass,
    # embed(), feed the vectors into upsert. Also checks the top-level export.
    from vxdb import EmbeddingFunction

    class MockEmbedder(EmbeddingFunction):
        def embed(self, texts):
            return [[float(len(t))] * 3 for t in texts]

    embedder = MockEmbedder()
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3, metric="l2")
    docs = ["hi", "hello"]
    coll.upsert(ids=["a", "b"], vectors=embedder.embed(docs), documents=docs)
    assert coll.count() == 2

    results = coll.query(vector=[2.0, 2.0, 2.0], top_k=1)
    assert results[0]["id"] == "a"  # "hi" -> len 2 -> [2,2,2]


def test_upsert_with_documents():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3, metric="cosine")

    coll.upsert(
        ids=["ml", "cook", "dl"],
        vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]],
        documents=[
            "machine learning for image recognition",
            "cooking recipes for pasta and pizza",
            "deep learning neural networks",
        ],
    )
    assert coll.count() == 3


def test_keyword_search():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3, metric="cosine")

    coll.upsert(
        ids=["ml", "cook", "dl"],
        vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]],
        documents=[
            "machine learning for image recognition",
            "cooking recipes for pasta and pizza",
            "deep learning neural networks",
        ],
    )

    results = coll.keyword_search(query="machine learning", top_k=10)
    assert len(results) > 0
    assert results[0]["id"] == "ml"


def test_hybrid_query():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3, metric="cosine")

    coll.upsert(
        ids=["vec_close", "text_match", "both"],
        vectors=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.2, 0.0],
        ],
        documents=[
            "unrelated content about cooking",
            "machine learning and artificial intelligence",
            "machine learning for image processing",
        ],
    )

    # Pure vector search: vec_close should win
    vec_results = coll.query(vector=[1.0, 0.0, 0.0], top_k=3)
    assert vec_results[0]["id"] == "vec_close"

    # Hybrid (alpha=0.5): "both" should rank well
    hybrid = coll.hybrid_query(
        vector=[1.0, 0.0, 0.0],
        query="machine learning",
        top_k=3,
        alpha=0.5,
    )
    assert len(hybrid) == 3
    both_rank = next(i for i, r in enumerate(hybrid) if r["id"] == "both")
    assert both_rank <= 1, f"expected 'both' in top 2, got rank {both_rank}"


def test_hybrid_alpha_extremes():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3, metric="cosine")

    coll.upsert(
        ids=["vec_only", "text_only"],
        vectors=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        documents=["unrelated document", "quantum computing research"],
    )

    # alpha=1.0 (pure vector): vec_only should win
    results = coll.hybrid_query(vector=[1.0, 0.0, 0.0], query="quantum computing", top_k=2, alpha=1.0)
    assert results[0]["id"] == "vec_only"

    # alpha=0.0 (pure keyword): text_only should win
    results = coll.hybrid_query(vector=[1.0, 0.0, 0.0], query="quantum computing", top_k=2, alpha=0.0)
    assert results[0]["id"] == "text_only"


def test_query_returns_document_in_memory():
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3)
    coll.upsert(ids=["a"], vectors=[[1.0, 0.0, 0.0]], documents=["machine learning basics"])
    results = coll.query(vector=[1.0, 0.0, 0.0], top_k=1)
    assert results[0]["document"] == "machine learning basics"


def test_query_returns_document_after_restart(tmp_path):
    path = str(tmp_path / "db")
    db = vxdb.Database(path=path)
    coll = db.create_collection("docs", dimension=3)
    coll.upsert(ids=["a"], vectors=[[1.0, 0.0, 0.0]], documents=["persisted text"])
    del coll, db

    db2 = vxdb.Database(path=path)
    coll2 = db2.get_collection("docs")
    results = coll2.query(vector=[1.0, 0.0, 0.0], top_k=1)
    assert results[0]["document"] == "persisted text"


def test_numpy_float32_ingest_matches_lists():
    np = pytest.importorskip("numpy")
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3, metric="l2")
    vecs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    coll.upsert(ids=["a", "b", "c"], vectors=vecs)
    assert coll.count() == 3
    assert coll.query(vector=[0.0, 1.0, 0.0], top_k=1)[0]["id"] == "b"


def test_numpy_float64_ingest_fallback():
    np = pytest.importorskip("numpy")
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3, metric="l2")
    # float64 is not the f32 buffer fast-path; it must still work via fallback.
    vecs = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float64)
    coll.upsert(ids=["a", "b"], vectors=vecs)
    assert coll.query(vector=[0.0, 0.0, 1.0], top_k=1)[0]["id"] == "b"


def test_numpy_zero_width_raises_cleanly():
    np = pytest.importorskip("numpy")
    db = vxdb.Database()
    coll = db.create_collection("docs", dimension=3)
    # A (n, 0) array must raise a clean error, not crash the interpreter
    # (this used to be a Rust panic in the buffer ingest path).
    with pytest.raises(ValueError):
        coll.upsert(ids=["a"], vectors=np.zeros((1, 0), dtype=np.float32))


def test_version_resolution_is_lazy():
    # `import vxdb` must not eagerly import importlib.metadata: that scan costs
    # ~35 ms and would blow the documented <10 ms startup budget. __version__ is
    # resolved lazily on first access. This runs in a subprocess because pytest
    # itself imports importlib.metadata, which would pollute an in-process check.
    code = (
        "import sys, vxdb\n"
        "assert 'importlib.metadata' not in sys.modules, 'metadata imported at import time'\n"
        "assert vxdb.__version__, 'version should resolve'\n"
        "assert 'importlib.metadata' in sys.modules, 'access should trigger the lookup'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_query_ef_search_override_lifts_recall():
    # A per-query ef_search lets the caller trade latency for recall without
    # rebuilding the index. Higher ef must recover more of the exact top-k.
    import numpy as np

    rng = np.random.default_rng(7)
    n, dim, nq, k = 4000, 64, 60, 10
    data = rng.standard_normal((n, dim)).astype(np.float32)
    queries = rng.standard_normal((nq, dim)).astype(np.float32)
    ids = [str(i) for i in range(n)]

    db = vxdb.Database()
    hnsw = db.create_collection("h", dimension=dim, metric="cosine", index="hnsw")
    flat = db.create_collection("f", dimension=dim, metric="cosine", index="flat")
    hnsw.upsert(ids, data)
    flat.upsert(ids, data)

    def recall(ef):
        hits = 0
        for i in range(nq):
            truth = {r["id"] for r in flat.query(queries[i].tolist(), top_k=k)}
            got = {r["id"] for r in hnsw.query(queries[i].tolist(), top_k=k, ef_search=ef)}
            hits += len(truth & got)
        return hits / (nq * k)

    recall_low = recall(4)
    recall_high = recall(400)
    assert recall_high > recall_low + 0.05, (
        f"raising ef_search should lift recall: {recall_low:.3f} -> {recall_high:.3f}"
    )


def test_concurrent_queries_scale_across_threads():
    # Releasing the GIL during search lets independent queries run on separate
    # cores. Splitting the same work across 4 threads must finish meaningfully
    # faster than running it serially. Before the GIL is released, threads
    # serialize and this speedup does not appear.
    import os
    import threading
    import time

    import numpy as np

    if (os.cpu_count() or 1) < 4:
        pytest.skip("needs >= 4 cores to observe query parallelism")

    rng = np.random.default_rng(3)
    n, dim = 20000, 128
    data = rng.standard_normal((n, dim)).astype(np.float32)
    db = vxdb.Database()
    col = db.create_collection("c", dimension=dim, metric="cosine", index="hnsw")
    col.upsert([str(i) for i in range(n)], data)
    queries = [data[i % 1000].tolist() for i in range(2400)]

    def run(batch):
        for v in batch:
            col.query(v, top_k=10, ef_search=200)

    # Warm up, then time serial.
    run(queries[:100])
    t0 = time.perf_counter()
    run(queries)
    serial = time.perf_counter() - t0

    # Same total work, split across 4 threads.
    parts = [queries[i::4] for i in range(4)]
    threads = [threading.Thread(target=run, args=(p,)) for p in parts]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    threaded = time.perf_counter() - t0

    # Docker, 4 CPUs, 2 kept busy: 1.43x to 3.22x in 40 runs. GIL-held queries give about 1x.
    assert threaded < serial / 1.2, f"expected query parallelism; serial={serial:.3f}s threaded={threaded:.3f}s"


@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_keyword_and_hybrid_hits_carry_their_metadata(index):
    # 0.6.0 fetched metadata with a zero-vector HNSW search that never reached
    # some nodes, so those keyword hits came back with empty metadata.
    coll = vxdb.Database().create_collection("docs", dimension=8, index=index)
    n = 600
    coll.upsert(
        [f"d{i}" for i in range(n)],
        [[float((i * 7 + j * 13) % 17) - 8.0 for j in range(8)] for i in range(n)],
        [{"n": i} for i in range(n)],
        [f"note {i} topic{i % 9}" for i in range(n)],
    )
    for hits in (
        coll.keyword_search("topic3", top_k=60),
        coll.hybrid_query([float(j) for j in range(8)], "topic3", top_k=60),
    ):
        assert hits
        for h in hits:
            assert h["metadata"] == {"n": int(h["id"][1:])}, h["id"]


# Agent hooks and parallel sessions write one store from many processes at once.
_WRITER = """
import random, sys, vxdb
path, tag, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
db = vxdb.Database(path=path)
if "c" not in db.list_collections():
    try:
        db.create_collection("c", dimension=16)
    except ValueError:  # another process created it first
        db = vxdb.Database(path=path)
col = db.get_collection("c")
for i in range(n):
    r = random.Random(f"{tag}_{i}")
    col.upsert([f"{tag}_{i}"], [[r.gauss(0, 1) for _ in range(16)]])
"""


def _run_writers(path, procs, per):
    ps = [subprocess.Popen([sys.executable, "-c", _WRITER, path, f"p{p}", str(per)]) for p in range(procs)]
    assert [p.wait() for p in ps] == [0] * procs


def _assert_every_vector(path, procs, per):
    import random

    col = vxdb.Database(path=path).get_collection("c")
    assert col.count() == procs * per
    for p in range(procs):
        for i in range(per):
            r = random.Random(f"p{p}_{i}")
            assert col.query([r.gauss(0, 1) for _ in range(16)], top_k=1)[0]["id"] == f"p{p}_{i}"


def test_concurrent_writer_processes_keep_every_vector(tmp_path):
    path = str(tmp_path / "db")
    vxdb.Database(path=path).create_collection("c", dimension=16)
    _run_writers(path, procs=6, per=20)
    _assert_every_vector(path, procs=6, per=20)


def test_concurrent_first_runs_create_one_collection(tmp_path):
    # Every process finds no collection and races to create it.
    path = str(tmp_path / "db")
    _run_writers(path, procs=6, per=20)
    _assert_every_vector(path, procs=6, per=20)
