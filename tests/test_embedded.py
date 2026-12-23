"""End-to-end tests for vxdb embedded mode (PyO3 bindings)."""

import json
import math
import random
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


@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_upsert_replaces_the_hit(index):
    # 0.6.4's HNSW returned an upserted id twice, once scored on its old vector.
    db = vxdb.Database()
    coll = db.create_collection("u", dimension=3, metric="cosine", index=index)
    coll.upsert(ids=["a", "b"], vectors=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    coll.upsert(ids=["a"], vectors=[[0.0, 1.0, 0.0]])
    hits = coll.query(vector=[1.0, 0.0, 0.0], top_k=10)
    assert sorted(h["id"] for h in hits) == ["a", "b"]
    assert next(h for h in hits if h["id"] == "a")["score"] == pytest.approx(1.0, abs=1e-6)


def test_dimension_zero_query_returns_nothing():
    coll = vxdb.Database().create_collection("z", dimension=0)
    assert coll.query(vector=[], top_k=1) == []


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_nan_scored_row_ranks_last(sign):
    coll = vxdb.Database().create_collection("n", dimension=2, metric="dot")
    nan = math.copysign(float("nan"), sign)
    coll.upsert(ids=["best", "ok", "bad"], vectors=[[1.0, 0.0], [0.5, 0.0], [nan, 0.0]])
    assert [h["id"] for h in coll.query(vector=[1.0, 0.0], top_k=2)] == ["best", "ok"]


def test_parallel_vectors_score_zero_cosine():
    coll = vxdb.Database().create_collection("p", dimension=3, metric="cosine")
    coll.upsert(ids=["b", "a"], vectors=[[6.0, 9.0, 18.0], [2.0, 3.0, 6.0]])
    hits = coll.query(vector=[2.0, 3.0, 6.0], top_k=2)
    assert [(h["id"], h["score"]) for h in hits] == [("b", 0.0), ("a", 0.0)]


@pytest.mark.parametrize(
    "others, step, top_k",
    [
        ([("other", [50.0, 0.0])], 0.01, 10),
        ([("b", [1000.0, 0.0])], 1.0, 2),
        ([("b", [10.0, 0.0]), ("c", [20.0, 0.0])], 0.001, 3),
        ([], 0.001, 1),
    ],
)
def test_hnsw_keeps_an_id_upserted_hundreds_of_times(others, step, top_k):
    # Each upsert retires the old node. Those must not crowd the live one out.
    coll = vxdb.Database().create_collection("churn", dimension=2, metric="l2", index="hnsw")
    for oid, v in others:
        coll.upsert(ids=[oid], vectors=[v])
    for i in range(300):
        coll.upsert(ids=["a"], vectors=[[i * step, 0.0]])
    ids = [h["id"] for h in coll.query(vector=[0.0, 0.0], top_k=top_k)]
    assert "a" in ids
    assert len(ids) == len(set(ids)) == min(top_k, coll.count())


def test_hnsw_unchanged_upsert_keeps_the_id():
    coll = vxdb.Database().create_collection("same", dimension=4, index="hnsw")
    v = [0.1, 0.2, 0.3, 0.4]
    for _ in range(80):
        coll.upsert(ids=["a"], vectors=[v], metadata=[{"n": 1}])
        assert [h["id"] for h in coll.query(vector=v, top_k=1)] == ["a"]


# Each change used to add a node, and 33+ copies at one point filled every
# neighbor list there, so the newest copy had no incoming link.
@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_hnsw_finds_an_id_deleted_and_added_back(metric):
    coll = vxdb.Database().create_collection("c", dimension=4, metric=metric, index="hnsw")
    v = [0.1, 0.2, 0.3, 0.4]
    coll.upsert(ids=["other"], vectors=[[0.4, 0.3, 0.2, 0.1]])
    for _ in range(120):
        coll.delete(["a"])
        coll.upsert(ids=["a"], vectors=[v])
        ids = [h["id"] for h in coll.query(vector=v, top_k=3)]
        assert "a" in ids and len(ids) == len(set(ids))


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_hnsw_finds_an_id_toggled_between_two_vectors(metric):
    coll = vxdb.Database().create_collection("c", dimension=4, metric=metric, index="hnsw")
    states = ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
    coll.upsert(ids=["other"], vectors=[[0.0, 0.0, 1.0, 0.0]])
    for n in range(300):
        coll.upsert(ids=["a"], vectors=[states[n % 2]])
        assert [h["id"] for h in coll.query(vector=states[n % 2], top_k=3)].count("a") == 1


def test_hnsw_finds_an_id_cycling_through_three_values():
    coll = vxdb.Database().create_collection("c", dimension=16, metric="l2", index="hnsw")
    coll.upsert(ids=[f"v{i}" for i in range(500)], vectors=_gauss_rows(500, 16, 5))
    states = _gauss_rows(3, 16, 6)
    for n in range(600):
        coll.upsert(ids=["status"], vectors=[states[n % 3]])
        assert "status" in [h["id"] for h in coll.query(vector=states[n % 3], top_k=5)]


def test_hnsw_finds_an_id_deleted_and_added_back_among_many():
    xs = _gauss_rows(2000, 32, 11)
    coll = vxdb.Database().create_collection("c", dimension=32, metric="cosine", index="hnsw")
    coll.upsert(ids=[f"v{i}" for i in range(2000)], vectors=xs)
    for _ in range(300):
        coll.delete(["v7"])
        coll.upsert(ids=["v7"], vectors=[xs[7]])
        top = [h["id"] for h in coll.query(vector=xs[7], top_k=10)]
        assert "v7" in top and len(set(top)) == 10


def _gauss_rows(n, dim, seed, scale=None):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) * (scale(rng) if scale else 1.0) for _ in range(dim)] for _ in range(n)]


def _recall(exact, approx, queries, k):
    hit = 0
    for q in queries:
        truth = {h["id"] for h in exact.query(vector=q, top_k=k)}
        got = [h["id"] for h in approx.query(vector=q, top_k=k)]
        assert len(got) == len(set(got)) == k
        hit += len(truth & set(got))
    return hit / (len(queries) * k)


def test_hnsw_resync_keeps_recall():
    # Re-upserting a whole corpus with unchanged vectors (a re-sync job).
    xs, qs = _gauss_rows(600, 32, 3), _gauss_rows(20, 32, 4)
    ids = [str(i) for i in range(len(xs))]
    db = vxdb.Database()
    flat = db.create_collection("f", dimension=32, metric="cosine")
    flat.upsert(ids=ids, vectors=xs)
    hnsw = db.create_collection("h", dimension=32, metric="cosine", index="hnsw")
    for _ in range(3):
        hnsw.upsert(ids=ids, vectors=xs)
        for k in (10, 100):
            assert _recall(flat, hnsw, qs, k) >= 0.85


@pytest.mark.parametrize("spread", [False, True])
def test_hnsw_dot_recall(spread):
    scale = (lambda rng: rng.lognormvariate(0.0, 0.5)) if spread else None
    xs, qs = _gauss_rows(1000, 32, 5, scale), _gauss_rows(30, 32, 6)
    ids = [str(i) for i in range(len(xs))]
    db = vxdb.Database()
    flat = db.create_collection("f", dimension=32, metric="dot")
    hnsw = db.create_collection("h", dimension=32, metric="dot", index="hnsw")
    flat.upsert(ids=ids, vectors=xs)
    hnsw.upsert(ids=ids, vectors=xs)
    assert _recall(flat, hnsw, qs, 10) >= 0.8


def test_hnsw_reaches_outliers_around_a_hub():
    dim = 40

    def spoke(j):
        v = [0.0] * dim
        v[j] = 1.0 + 0.01 * j
        return v

    def outlier(a):
        v = [0.0] * dim
        for j in range(16, 32):
            v[j] = 0.4 * (1.0 + 0.01 * j)
        v[32 + a] = 10.0
        return v

    coll = vxdb.Database().create_collection("hub", dimension=dim, metric="l2", index="hnsw")
    coll.upsert(ids=["hub"], vectors=[[0.0] * dim])
    coll.upsert(ids=[f"s{j}" for j in range(32)], vectors=[spoke(j) for j in range(32)])
    coll.upsert(ids=[f"x{a}" for a in range(8)], vectors=[outlier(a) for a in range(8)])
    for a in range(8):
        assert [h["id"] for h in coll.query(vector=outlier(a), top_k=1)] == [f"x{a}"]
    assert len({h["id"] for h in coll.query(vector=[0.0] * dim, top_k=coll.count())}) == coll.count()


def test_hnsw_dot_graph_reaches_every_vector():
    coll = vxdb.Database().create_collection("mips", dimension=2, metric="dot", index="hnsw")
    unit = [math.radians(d) for d in [30 + 0.75 * j for j in range(40)] + [0.5 + 0.25 * j for j in range(60)]]
    vecs = [[2.0, 2.0]] + [[math.cos(r), math.sin(r)] for r in unit]
    ids = [str(i) for i in range(len(vecs))]
    coll.upsert(ids=ids, vectors=vecs)
    truth = {ids[k] for k in sorted(range(len(vecs)), key=lambda k: -vecs[k][0])[:10]}
    got = {h["id"] for h in coll.query(vector=[1.0, 0.0], top_k=10)}
    assert len(truth & got) >= 8
    assert len(coll.query(vector=[1.0, 0.0], top_k=100)) == 100


def test_query_sees_a_document_another_handle_wrote(tmp_path):
    first = vxdb.Database(path=str(tmp_path)).create_collection("c", dimension=3)
    first.upsert(ids=["x"], vectors=[[1.0, 0.0, 0.0]])
    second = vxdb.Database(path=str(tmp_path)).get_collection("c")
    second.upsert(ids=["x"], vectors=[[1.0, 0.0, 0.0]], documents=["hello"])
    assert first.query(vector=[1.0, 0.0, 0.0], top_k=1)[0]["document"] == "hello"


def test_query_sees_a_document_another_process_wrote(tmp_path):
    coll = vxdb.Database(path=str(tmp_path)).create_collection("c", dimension=2, metric="l2")
    coll.upsert(ids=["x"], vectors=[[1.0, 0.0]])
    writer = (
        "import sys, vxdb\n"
        "c = vxdb.Database(path=sys.argv[1]).get_collection('c')\n"
        "c.upsert(ids=['x'], vectors=[[1.0, 0.0]], documents=['hello'])\n"
    )
    subprocess.run([sys.executable, "-c", writer, str(tmp_path)], check=True)
    assert coll.query(vector=[1.0, 0.0], top_k=1)[0]["document"] == "hello"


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


@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_query_hits_carry_distance_other_searches_do_not(index):
    # query() scores are distances; BM25 and RRF scores are not, so only
    # query() hits get the explicit "distance" key.
    coll = vxdb.Database().create_collection("d", dimension=3, index=index)
    coll.upsert(
        ["a", "b"],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [{"k": 1}, {"k": 1}],
        ["alpha note", "beta note"],
    )
    q = [1.0, 0.0, 0.0]
    hits = coll.query(q, top_k=2) + coll.query(q, top_k=2, filter={"k": {"$eq": 1}})
    assert len(hits) == 4
    for h in hits:
        assert h["distance"] == h["score"]
    for h in coll.keyword_search("alpha", top_k=2) + coll.hybrid_query(q, "alpha", top_k=2):
        assert "distance" not in h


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


# Database.close(), `with`, atexit: HNSW graphs saved as index.vxs.


def _hnsw_store(path, n=500, dim=16):
    rng = random.Random(0)
    vecs = [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(n)]
    db = vxdb.Database(path=str(path))
    c = db.create_collection("c", dimension=dim, metric="l2", index="hnsw")
    c.upsert(ids=[f"v{i}" for i in range(n)], vectors=vecs)
    return db, c, vecs


def _top5(c, queries):
    return [[(h["id"], h["score"]) for h in c.query(vector=q, top_k=5)] for q in queries]


def test_close_then_reopen_keeps_results(tmp_path):
    rng = random.Random(1)
    queries = [[rng.uniform(-1, 1) for _ in range(16)] for _ in range(20)]
    with vxdb.Database(path=str(tmp_path)) as db:
        db.create_collection("c", dimension=16, metric="l2", index="hnsw")
        c = db.get_collection("c")
        vecs = [[rng.uniform(-1, 1) for _ in range(16)] for _ in range(500)]
        c.upsert(ids=[f"v{i}" for i in range(500)], vectors=vecs)
        before = _top5(c, queries)
    assert (tmp_path / "collections" / "c" / "index.vxs").exists()
    with vxdb.Database(path=str(tmp_path)) as db:
        assert _top5(db.get_collection("c"), queries) == before


def test_calls_after_close_raise(tmp_path):
    db, c, vecs = _hnsw_store(tmp_path, n=10)
    db.close()
    db.close()
    with pytest.raises(Exception, match="closed"):
        c.upsert(ids=["x"], vectors=[vecs[0]])
    with pytest.raises(Exception, match="closed"):
        c.query(vector=vecs[0], top_k=1)
    with pytest.raises(Exception, match="closed"):
        db.get_collection("c")


def test_close_survives_unwritable_dir(tmp_path):
    # A directory where index.vxs goes makes the write fail for any user,
    # root included (chmod doesn't stop root, and the Docker gate runs as root).
    db, c, vecs = _hnsw_store(tmp_path)
    blocker = tmp_path / "collections" / "c" / "index.vxs"
    blocker.mkdir()
    assert db.close() is None
    assert blocker.is_dir()
    with vxdb.Database(path=str(tmp_path)) as db:
        c = db.get_collection("c")
        assert c.count() == 500
        assert [c.query(vector=v, top_k=1)[0]["id"] for v in vecs[:20]] == [f"v{i}" for i in range(20)]


def test_two_handles_same_path(tmp_path):
    a = vxdb.Database(path=str(tmp_path))
    ca = a.create_collection("c", dimension=4, metric="l2", index="hnsw")
    b = vxdb.Database(path=str(tmp_path))
    cb = b.get_collection("c")
    ca.upsert(ids=[f"a{i}" for i in range(5)], vectors=[[float(i), 0, 0, 1] for i in range(5)])
    cb.upsert(ids=[f"b{i}" for i in range(50)], vectors=[[0, float(i), 0, 1] for i in range(50)])
    a.close()
    b.close()
    with vxdb.Database(path=str(tmp_path)) as db:
        c = db.get_collection("c")
        assert c.count() == 55
        assert c.query(vector=[3.0, 0, 0, 1], top_k=1)[0]["id"] == "a3"
        assert c.query(vector=[0, 40.0, 0, 1], top_k=1)[0]["id"] == "b40"


def test_atexit_saves(tmp_path):
    code = f"""
import random, vxdb
db = vxdb.Database(path={str(tmp_path)!r})
c = db.create_collection("c", dimension=8, metric="l2", index="hnsw")
c.upsert(ids=[f"v{{i}}" for i in range(500)], vectors=[[random.random() for _ in range(8)] for _ in range(500)])
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    assert (tmp_path / "collections" / "c" / "index.vxs").exists()


def test_atexit_saves_collection_only_reference(tmp_path):
    code = f"""
import random, vxdb
c = vxdb.Database(path={str(tmp_path)!r}).create_collection("c", dimension=8, metric="l2", index="hnsw")
c.upsert(ids=[f"v{{i}}" for i in range(500)], vectors=[[random.random() for _ in range(8)] for _ in range(500)])
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    assert (tmp_path / "collections" / "c" / "index.vxs").exists()


def test_store_from_065_gains_snapshot(tmp_path):
    db, c, vecs = _hnsw_store(tmp_path)
    before = _top5(c, vecs[:20])
    db.close()
    coll = tmp_path / "collections" / "c"
    (coll / "index.vxs").unlink()
    cfg = json.loads((coll / "config.json").read_text())
    del cfg["uid"]
    (coll / "config.json").write_text(json.dumps(cfg))

    with vxdb.Database(path=str(tmp_path)) as db:
        assert _top5(db.get_collection("c"), vecs[:20]) == before
    assert len(json.loads((coll / "config.json").read_text())["uid"]) == 32
    assert (coll / "index.vxs").exists()


# Keyword index saved in text.vxs (fast-reopen patch 2).


def test_upsert_without_document_keeps_it_after_reopen(tmp_path):
    with vxdb.Database(path=str(tmp_path)) as db:
        c = db.create_collection("c", dimension=3)
        c.upsert(ids=["a"], vectors=[[1.0, 0.0, 0.0]], documents=["red fox"])
        c.upsert(ids=["a"], vectors=[[0.0, 1.0, 0.0]])
        assert c.query(vector=[0.0, 1.0, 0.0], top_k=1)[0]["document"] == "red fox"
    with vxdb.Database(path=str(tmp_path)) as db:
        c = db.get_collection("c")
        assert [h["id"] for h in c.keyword_search(query="fox", top_k=5)] == ["a"]
        assert c.query(vector=[0.0, 1.0, 0.0], top_k=1)[0]["document"] == "red fox"


@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_keyword_search_survives_close_and_reopen(tmp_path, index):
    # 2,000 documents: past what close may leave for the next open to re-tokenize.
    n = 2000
    docs = [f"u{i} w{i % 7} w{i % 11}" for i in range(n)]
    rng = random.Random(2)
    with vxdb.Database(path=str(tmp_path)) as db:
        c = db.create_collection("c", dimension=8, index=index)
        c.upsert(
            ids=[f"d{i}" for i in range(n)],
            vectors=[[rng.uniform(-1, 1) for _ in range(8)] for _ in range(n)],
            documents=docs,
        )
        before = [c.keyword_search(query=q, top_k=10) for q in ["w1", "w2 w3", "u5"]]
    assert (tmp_path / "collections" / "c" / "text.vxs").exists()
    with vxdb.Database(path=str(tmp_path)) as db:
        c = db.get_collection("c")
        assert [c.keyword_search(query=q, top_k=10) for q in ["w1", "w2 w3", "u5"]] == before


# Fast reopen (patch 3): change log replay, lazy keyword index, saved 1-byte copies.


def _notes_store(path, index, n=300):
    rng = random.Random(3)
    db = vxdb.Database(path=str(path))
    c = db.create_collection("c", dimension=8, index=index)
    c.upsert(
        ids=[f"d{i}" for i in range(n)],
        vectors=[[rng.uniform(-1, 1) for _ in range(8)] for _ in range(n)],
        documents=[f"note {i} file f{i % 7}" for i in range(n)],
        metadata=[{"file": f"f{i % 7}", "ok": i % 3 == 0} for i in range(n)],
    )
    return db, c


_ASKS = [
    {},
    {"filter": {"file": {"$eq": "f2"}}},
    {"filter": {"$and": [{"ok": {"$eq": True}}, {"file": {"$in": ["f1", "f4"]}}]}},
]


def _answers(c):
    q = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2, 0.0, 0.6]
    return [c.query(vector=q, top_k=10, **a) for a in _ASKS] + [c.keyword_search(query="f3", top_k=10)]


@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_reopen_keeps_filtered_results_and_metadata(tmp_path, index):
    db, c = _notes_store(tmp_path, index)
    before = _answers(c)
    db.close()
    with vxdb.Database(path=str(tmp_path)) as db:
        assert _answers(db.get_collection("c")) == before


@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_writes_from_a_process_that_never_closed_survive_reopen(tmp_path, index):
    db, c = _notes_store(tmp_path, index)
    db.close()
    code = f"""
import os, vxdb
c = vxdb.Database(path={str(tmp_path)!r}).get_collection("c")
c.upsert(ids=["new"], vectors=[[1.0] * 8], documents=["zebra crossing"], metadata=[{{"file": "f9"}}])
c.upsert(ids=["d5"], vectors=[[-1.0] * 8], metadata=[{{"file": "moved"}}])
c.delete(ids=["d6"])
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    with vxdb.Database(path=str(tmp_path)) as db:
        c = db.get_collection("c")
        assert c.count() == 300
        assert c.query(vector=[1.0] * 8, top_k=1, filter={"file": {"$eq": "f9"}})[0]["id"] == "new"
        hit = c.query(vector=[-1.0] * 8, top_k=1)[0]
        assert (hit["id"], hit["metadata"], hit["document"]) == ("d5", {"file": "moved"}, "note 5 file f5")
        assert "d6" not in {h["id"] for h in c.query(vector=[0.0] * 7 + [1.0], top_k=300)}
        assert [h["id"] for h in c.keyword_search(query="zebra", top_k=5)] == ["new"]


def test_keyword_search_sees_writes_made_before_its_first_use(tmp_path):
    db, c = _notes_store(tmp_path, "hnsw")
    db.close()
    with vxdb.Database(path=str(tmp_path)) as db:
        c = db.get_collection("c")
        c.upsert(ids=["late"], vectors=[[0.5] * 8], documents=["walrus sighting"])
        c.delete(ids=["d3"])
        assert [h["id"] for h in c.keyword_search(query="walrus", top_k=5)] == ["late"]
        assert "d3" not in {h["id"] for h in c.keyword_search(query="f3", top_k=300)}
    with vxdb.Database(path=str(tmp_path)) as db:
        assert [h["id"] for h in db.get_collection("c").keyword_search(query="walrus", top_k=5)] == ["late"]


def _has_copies():
    import platform

    if platform.machine().lower() not in ("aarch64", "arm64"):
        return False
    if sys.platform == "darwin":
        return True
    try:
        return "asimddp" in open("/proc/cpuinfo").read()
    except OSError:
        return False


def test_codes_file_only_where_cosine_copies_run(tmp_path):
    rng = random.Random(4)
    vecs = [[rng.uniform(-1, 1) for _ in range(16)] for _ in range(300)]
    with vxdb.Database(path=str(tmp_path)) as db:
        db.create_collection("cos", dimension=16, metric="cosine", index="hnsw").upsert(
            ids=[f"v{i}" for i in range(300)], vectors=vecs
        )
        db.create_collection("l2", dimension=16, metric="l2", index="hnsw").upsert(
            ids=[f"v{i}" for i in range(300)], vectors=vecs
        )
        before = [h["id"] for h in db.get_collection("cos").query(vector=vecs[7], top_k=5)]
    cols = tmp_path / "collections"
    assert (cols / "cos" / "codes.vxc").exists() == _has_copies()
    assert not (cols / "l2" / "codes.vxc").exists()
    with vxdb.Database(path=str(tmp_path)) as db:
        assert [h["id"] for h in db.get_collection("cos").query(vector=vecs[7], top_k=5)] == before
