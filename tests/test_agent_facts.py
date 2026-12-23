"""Tests for persistent facts: WorkingMemory.save() merges sessions into one database,
and vxdb.agent.load() reads it back in a later session.

The embedder is deterministic and local (no network, no model): each word maps to a
fixed pseudo-random vector from SHA-256 and a text is the normalized sum of its words,
so the same text embeds the same way in every process.
"""

import errno
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import textwrap

import pytest
import vxdb
from vxdb.agent import WorkingMemory, load, scratch

DIM = 16


def _unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _embedder(dim):
    def word(w):
        h = hashlib.sha256(w.encode()).digest()
        return _unit([h[j % len(h)] / 255 - 0.5 for j in range(dim)])

    def embed(texts):
        return [_unit([sum(xs) for xs in zip(*(word(w) for w in t.lower().split()))]) for t in texts]

    return embed


embed = _embedder(DIM)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _stored(path):
    """Every stored fact as {id: (text, raw metadata)}, read through the plain Database API."""
    col = vxdb.Database(path=str(path)).get_collection("wm_facts")
    n = col.count()
    hits = col.query(vector=[1.0] + [0.0] * (DIM - 1), top_k=n) if n else []
    return {h["id"]: (h["document"], h["metadata"]) for h in hits}


def _session(path, notes, distill=None, **kw):
    wm = scratch(embed, **kw)
    for n in notes:
        wm.add(n)
    ids = wm.save(str(path), distill=distill)
    wm.close()
    return ids


# -- verbatim save and load ----------------------------------------------------


def test_save_without_distiller_copies_items_verbatim(tmp_path):
    wm = scratch(embed)
    wm.add("checkout calls tax service", metadata={"hop": 1})
    wm.add("tax service times out after 30s")
    ids = wm.save(str(tmp_path / "mem"))
    assert len(ids) == 2

    facts = load(str(tmp_path / "mem"), embed)
    assert len(facts) == 2
    hit = facts.recall("checkout calls tax service", k=1)[0]
    assert hit.text == "checkout calls tax service"
    assert hit.similarity == pytest.approx(1.0, abs=1e-5)
    assert hit.metadata == {"hop": 1}
    assert facts.seen("tax service times out after 30s", threshold=0.99)
    assert isinstance(facts, WorkingMemory)


class _DropsARow:
    """Stands in for an HNSW graph that a query cannot fully traverse."""

    def __init__(self, col):
        self._col = col

    def query(self, **kw):
        return self._col.query(**kw)[:-1]

    def __getattr__(self, name):
        return getattr(self._col, name)


def test_save_refuses_to_drop_items_it_cannot_list(tmp_path):
    wm = scratch(embed)
    wm.add_many(["alpha", "beta", "gamma"])
    wm._col = _DropsARow(wm._col)
    with pytest.raises(RuntimeError, match="2 of 3.*flat"):
        wm.save(str(tmp_path / "mem"), distill=lambda items: pytest.fail("distill ran on a partial session"))
    assert not (tmp_path / "mem").exists()


def test_save_leaves_the_scratchpad_open_and_unchanged(tmp_path):
    wm = scratch(embed)
    wm.add_many(["alpha beta", "gamma delta"])
    wm.save(str(tmp_path / "mem"))
    assert len(wm) == 2
    assert wm.recall("alpha beta", k=1)[0].text == "alpha beta"
    wm.close()


# -- the distiller ------------------------------------------------------------------


def test_distiller_gets_session_items_oldest_first():
    seen = []

    def distill(items):
        seen.extend(items)
        return []

    clk = FakeClock()
    wm = WorkingMemory(embed, clock=clk)
    for i in range(12):  # ids "0".."11": must not sort as strings ("10" < "2")
        wm.add(f"note number {i}", metadata={"i": i}, importance=2.0 if i == 3 else 1.0)
    wm.add("build is running", ttl=60)  # session state: stays out of the store
    wm.save("/nonexistent/never-created", distill=distill)
    assert [it["metadata"]["i"] for it in seen] == list(range(12))
    first = seen[0]
    assert set(first) == {"id", "text", "metadata", "importance"}
    assert first["id"] == "0" and first["text"] == "note number 0"
    assert seen[3]["importance"] == 2.0 and seen[0]["importance"] == 1.0
    assert all("_wm_importance" not in it["metadata"] for it in seen)
    assert not os.path.exists("/nonexistent/never-created"), "no facts, nothing on disk"


def test_distiller_facts_are_stored_with_their_fields(tmp_path):
    def distill(items):
        assert [it["text"] for it in items] == ["user said use postgres", "ran migrations"]
        return [
            "the project uses postgres",
            {"text": "migrations live in db/migrate", "metadata": {"topic": "db"}, "source": "tool", "importance": 2.0},
        ]

    clk = FakeClock(5000.0)
    wm = WorkingMemory(embed, clock=clk)
    wm.add("user said use postgres")
    wm.add("ran migrations")
    ids = wm.save(str(tmp_path / "mem"), distill=distill)
    assert len(ids) == 2

    stored = _stored(tmp_path / "mem")
    assert stored[ids[0]] == ("the project uses postgres", {"_wm_at": 5000.0})
    text, meta = stored[ids[1]]
    assert text == "migrations live in db/migrate"
    assert meta == {"topic": "db", "_wm_source": "tool", "_wm_importance": 2.0, "_wm_at": 5000.0}

    hit = load(str(tmp_path / "mem"), embed).recall("migrations live in db/migrate", k=1)[0]
    assert hit.metadata == {"topic": "db"}
    assert hit.importance == 2.0


def test_bad_distiller_output_raises(tmp_path):
    wm = scratch(embed)
    wm.add("alpha")
    with pytest.raises(TypeError):
        wm.save(str(tmp_path / "mem"), distill=lambda items: [None])
    with pytest.raises(TypeError):
        wm.save(str(tmp_path / "mem"), distill=lambda items: [{"metadata": {}}])
    with pytest.raises(ValueError):
        wm.save(str(tmp_path / "mem"), distill=lambda items: [{"text": "x", "importance": 0}])


# -- merging sessions --------------------------------------------------------------


def test_repeated_saves_accumulate_in_one_store(tmp_path):
    path = tmp_path / "mem"
    ids1 = _session(path, ["deploys go through argo", "staging db is pg15"])
    ids2 = _session(path, ["oncall rotates mondays", "alerts page via opsgenie"])
    ids3 = _session(path, ["the cache is redis"])

    assert all(i.startswith("s1-") for i in ids1)
    assert all(i.startswith("s2-") for i in ids2)
    assert ids3 == ["s3-0"]
    assert vxdb.Database(path=str(path)).list_collections() == ["wm_facts"], "one store, not one per session"

    facts = load(str(path), embed)
    assert len(facts) == 5
    for text in ("deploys go through argo", "oncall rotates mondays", "the cache is redis"):
        assert facts.recall(text, k=1)[0].text == text


def test_exact_duplicate_facts_are_not_doubled(tmp_path):
    path = tmp_path / "mem"
    (first,) = _session(path, ["the api key lives in vault"])
    ids = _session(path, ["the api key lives in vault", "vault needs vpn", "vault needs vpn"])
    assert ids[0] == first, "a known fact maps to its existing id"
    assert ids[1] == ids[2], "a fact repeated within one save is written once"
    assert len(_stored(path)) == 2


def test_known_facts_cost_no_embedder_call(tmp_path):
    path = str(tmp_path / "mem")
    _session(path, ["alpha"])
    calls = []

    def counting(texts):
        calls.append(list(texts))
        return embed(texts)

    wm = scratch(counting)
    wm.add_many(["alpha", "beta"])
    calls.clear()
    wm.save(path)
    assert calls == [["beta"]]


def test_superseded_fact_does_not_absorb_its_reassertion(tmp_path):
    # port 80, then 8080 replaces it, then back to 80: the third save is the current
    # fact, so it must not collapse into the superseded first one.
    path = tmp_path / "mem"
    (first,) = _session(path, ["port is 80"])
    (second,) = _session(path, ["x"], distill=lambda items: [{"text": "port is 8080", "replaces": first}])
    (third,) = _session(path, ["port is 80"])
    assert third not in (first, second)
    assert _stored(path)[second][1]["_wm_replaces"] == first
    assert len(_stored(path)) == 3


def test_dimension_mismatch_fails_loudly(tmp_path):
    path = tmp_path / "mem"
    _session(path, ["alpha"])
    small = _embedder(8)
    wm = scratch(small)
    wm.add("beta")
    with pytest.raises(ValueError, match=r"16-d.*8-d"):
        wm.save(str(path))
    with pytest.raises(ValueError, match=r"16-d.*8-d"):
        load(str(path), small)
    assert len(_stored(path)) == 1, "the store is untouched"


def test_metric_mismatch_fails_loudly(tmp_path):
    path = tmp_path / "mem"
    _session(path, ["alpha"])
    with pytest.raises(ValueError, match="cosine.*dot"):
        _session(path, ["beta"], metric="dot")
    _session(path, ["gamma"], metric="COSINE")  # same metric, other spelling
    assert len(_stored(path)) == 2


def test_store_keeps_the_scratchpad_metric(tmp_path):
    path = tmp_path / "mem"
    _session(path, ["alpha beta"], metric="l2")
    _session(path, ["gamma delta"], metric="euclidean")  # alias of l2
    with open(path / "collections" / "wm_facts" / "config.json") as f:
        assert json.load(f)["metric"] == "Euclidean"
    hit = load(str(path), embed).recall("alpha beta", k=1)[0]
    assert hit.similarity == pytest.approx(0.0, abs=1e-5)  # euclidean: identical is 0


# -- reserved keys (shared with the stale-facts work) -------------------------------


def test_reserved_keys_carry_through_and_ttl_items_stay_out(tmp_path):
    clk = FakeClock(2000.0)
    wm = WorkingMemory(embed, clock=clk)
    wm.add("user prefers tabs", metadata={"_wm_source": "user", "_wm_at": 1500.0}, importance=3.0)
    wm.add("old port is 80", id="a")
    wm.add("port is 8080", metadata={"_wm_replaces": "a"})
    wm.add("see fact s9-4", metadata={"_wm_future_key": True})
    wm.add("waiting on ci", ttl=300)
    ids = wm.save(str(tmp_path / "mem"))
    assert len(ids) == 4

    by_text = {text: (fid, meta) for fid, (text, meta) in _stored(tmp_path / "mem").items()}
    assert set(by_text) == {"user prefers tabs", "old port is 80", "port is 8080", "see fact s9-4"}
    assert by_text["user prefers tabs"][1] == {"_wm_source": "user", "_wm_at": 1500.0, "_wm_importance": 3.0}
    assert by_text["old port is 80"][1] == {"_wm_at": 2000.0}
    old_id = by_text["old port is 80"][0]
    assert by_text["port is 8080"][1]["_wm_replaces"] == old_id, "links follow items into the store"
    assert by_text["see fact s9-4"][1] == {"_wm_future_key": True, "_wm_at": 2000.0}
    assert not any("_wm_expires_at" in meta for _, meta in by_text.values())


def test_importance_ranks_long_term_recall(tmp_path):
    wm = scratch(embed)
    wm.add("alpha", importance=0.5)
    wm.add("beta")
    wm.save(str(tmp_path / "mem"))
    facts = load(str(tmp_path / "mem"), embed)
    hits = facts.recall("alpha beta", k=2)  # equally similar to both
    assert hits[0].similarity == pytest.approx(hits[1].similarity, abs=1e-5)
    assert [h.text for h in hits] == ["beta", "alpha"]


# -- the handle from load() ----------------------------------------------------------


def test_load_of_a_missing_store_is_empty_and_writes_nothing(tmp_path):
    path = tmp_path / "nothing-here"
    facts = load(str(path), embed)
    assert len(facts) == 0
    assert facts.recall("anything") == []
    facts.close()
    assert not path.exists()


def test_long_term_handle_is_read_only_and_close_keeps_facts(tmp_path):
    path = str(tmp_path / "mem")
    _session(path, ["alpha", "beta"])
    facts = load(path, embed)
    with pytest.raises(RuntimeError, match="save"):
        facts.add("gamma")
    with pytest.raises(RuntimeError, match="save"):
        facts.add_many(["gamma"])
    facts.close()
    with pytest.raises(RuntimeError):
        facts.recall("alpha")
    with load(path, embed) as again:
        assert len(again) == 2


def test_handle_loaded_before_a_save_sees_it_after_reload(tmp_path):
    path = str(tmp_path / "mem")
    _session(path, ["alpha"])
    before = load(path, embed)
    _session(path, ["beta"])
    assert len(before) == 1, "a handle reads the store as of load()"
    assert len(load(path, embed)) == 2


# -- concurrency --------------------------------------------------------------------

_WRITER = textwrap.dedent(
    """
    import sys

    sys.path.insert(0, sys.argv[4])
    from test_agent_facts import embed
    from vxdb.agent import scratch

    path, who, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
    for r in range(rounds):
        wm = scratch(embed)
        wm.add_many([f"writer w{who} round r{r} note n{i}" for i in range(10)] + ["shared fact everyone saves"])
        wm.save(path)
        wm.close()
    """
)


def test_concurrent_saves_lose_nothing(tmp_path):
    path = str(tmp_path / "mem")
    writers, rounds = 4, 3
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WRITER, path, str(w), str(rounds), os.path.dirname(__file__)],
            stderr=subprocess.PIPE,
        )
        for w in range(writers)
    ]
    for p in procs:
        _, err = p.communicate(timeout=120)
        assert p.returncode == 0, err.decode()

    stored = _stored(path)
    texts = sorted(text for text, _ in stored.values())
    expected = sorted(
        [f"writer w{w} round r{r} note n{i}" for w in range(writers) for r in range(rounds) for i in range(10)]
        + ["shared fact everyone saves"]
    )
    assert texts == expected, "every fact once, the shared one not doubled"
    sessions = {fid.split("-")[0] for fid in stored}
    assert len(sessions) == writers * rounds, "each save got its own session number"
    facts = load(path, embed)
    for fid, (text, _) in stored.items():
        assert facts.recall(text, k=1)[0].id == fid, "each vector still belongs to its own id"


# -- review fixes ----------------------------------------------------------------------


def test_loaded_facts_cannot_be_saved(tmp_path):
    # save() on a load() handle would re-list superseded facts as new current ones.
    path = str(tmp_path / "mem")
    (first,) = _session(path, ["port is 80"])
    _session(path, ["x"], distill=lambda items: [{"text": "port is 8080", "replaces": first}])
    facts = load(path, embed)
    with pytest.raises(RuntimeError, match="read-only"):
        facts.save(path)
    assert len(_stored(path)) == 2


def test_mismatch_raises_before_the_distiller_runs(tmp_path):
    path = str(tmp_path / "mem")
    _session(path, ["alpha"])
    for wm in (scratch(_embedder(8)), scratch(embed, metric="dot")):
        wm.add("beta")
        with pytest.raises(ValueError):
            wm.save(path, distill=lambda items: pytest.fail("the distiller ran before the mismatch check"))


def test_pathlib_paths_work(tmp_path):
    path = tmp_path / "mem"
    for text in ("alpha", "beta"):  # the second save opens an existing database
        wm = scratch(embed)
        wm.add(text)
        wm.save(path)
    facts = load(path, embed)
    assert len(facts) == 2
    assert facts.recall("beta", k=1)[0].text == "beta"


def test_reassertion_in_the_same_session_is_a_new_fact(tmp_path):
    # 80 is saved; the next session replaces it with 8080, then goes back to 80.
    path = str(tmp_path / "mem")
    (first,) = _session(path, ["port is 80"])
    wm = scratch(embed)
    wm.add("port is 8080", metadata={"_wm_replaces": first})
    wm.add("port is 80")
    ids = wm.save(path)
    assert ids == ["s2-0", "s2-1"], "the agent's final word is a new current fact"
    assert len(_stored(path)) == 3


def test_replaces_naming_an_item_left_out_is_dropped(tmp_path):
    path = str(tmp_path / "mem")
    wm = scratch(embed)
    wm.add("build is running", id="t", ttl=60)  # left out: ttl
    wm.add("draft plan", id="d")  # left out: the distiller drops it
    wm.add("build passed", metadata={"_wm_replaces": "t"})
    wm.add("final plan", metadata={"_wm_replaces": "d"})
    wm.add("port is 443", metadata={"_wm_replaces": "s7-7"})  # no such fact
    wm.save(path, distill=lambda items: [it for it in items if it["id"] != "d"])
    metas = {text: meta for text, meta in _stored(path).values()}
    assert set(metas) == {"build passed", "final plan", "port is 443"}
    assert not any("_wm_replaces" in m for m in metas.values())


def _open_under(path):
    out = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if target.startswith(path):
            out.append(target)
    return out


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="reads /proc (Linux)")
def test_close_releases_the_database_files(tmp_path):
    path = str(tmp_path / "mem")
    _session(path, ["alpha"])
    assert _open_under(path) == [], "save() released its handle"
    facts = load(path, embed)
    assert _open_under(path)
    facts.close()
    gc.collect()
    assert _open_under(path) == []


class _FakeMsvcrt:
    LK_UNLCK, LK_LOCK = 0, 1

    def __init__(self, errnos):
        self.errnos, self.calls = list(errnos), []

    def locking(self, fd, mode, nbytes):
        self.calls.append(mode)
        if mode == self.LK_LOCK and self.errnos:
            raise OSError(self.errnos.pop(0), "lock failed")


def test_windows_lock_waits_only_on_edeadlock(tmp_path, monkeypatch):
    from vxdb.agent import facts as facts_module

    monkeypatch.setattr(facts_module, "_WINDOWS", True)
    busy = _FakeMsvcrt([errno.EDEADLOCK, errno.EDEADLOCK])  # LK_LOCK's 10 s timeout, twice
    monkeypatch.setitem(sys.modules, "msvcrt", busy)
    assert _session(tmp_path / "a", ["alpha"]) == ["s1-0"]
    assert busy.calls == [1, 1, 1, 0]

    broken = _FakeMsvcrt([errno.EACCES])  # any other failure must surface, not spin
    monkeypatch.setitem(sys.modules, "msvcrt", broken)
    with pytest.raises(OSError):
        _session(tmp_path / "b", ["alpha"])


def test_metric_name_is_case_insensitive():
    # Pre-existing in memory.py: "COSINE" built a cosine collection but mapped scores
    # like euclidean, so an exact match came back with similarity 0.
    wm = scratch(embed, metric="COSINE")
    wm.add("alpha")
    assert wm.recall("alpha", k=1)[0].similarity == pytest.approx(1.0, abs=1e-5)
