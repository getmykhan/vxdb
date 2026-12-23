"""Persistent facts: every run's ``save()`` merges into one database on disk.

During a run, ``scratch()`` holds every step verbatim, in memory. When the run ends,
``wm.save(path, distill=fn)`` turns the session into facts and merges them into the
facts at ``path``. The next run reads them with ``load(path, embed)``.

    from vxdb.agent import load, scratch

    facts = load("memory/", embed)            # earlier runs' facts (empty on the first run)
    wm = scratch(embed)                       # this run's scratchpad
    wm.add("user wants answers in French")
    facts.recall("which language should I answer in?", k=3)
    wm.save("memory/", distill=my_distiller)  # merge this run into the same facts

vxdb makes no model call: ``distill`` is yours, like ``embed``. It gets the session's
items as dicts with ``id``, ``text``, ``metadata`` and ``importance``, and returns the
facts to keep: strings, or dicts with ``text`` and optional ``metadata``,
``importance``, ``source`` and ``replaces``. With no ``distill``, save() keeps the
items as they are. Items sort by ``_wm_at`` when they carry one, then by id: auto ids
(``"0"``, ``"1"``, ...) keep add order, and custom ids sort by length, then text.

Merge rules:

- A path holds one ``Database`` with one collection, ``wm_facts`` (flat index). Its
  ``config.json`` is the only record of dimension and metric; save() and load() raise
  ``ValueError`` when the embedder or metric does not match it.
- Each save() takes the next session number, and fact ids are ``s<session>-<n>``, so
  ids from different sessions never collide.
- save() skips a fact whose exact text is already saved and not replaced by a newer
  fact, and returns the saved fact's id for it. save() never deletes or rewrites a
  saved fact.
- Items added with a ``ttl`` are session state; save() leaves them out.
- save() lists the scratchpad with one query, exact on the default flat index. When
  an HNSW scratchpad's graph misses items, save() raises ``RuntimeError`` and writes
  nothing.
- Reserved ``_wm_*`` metadata (``_wm_at``, ``_wm_source``, ``_wm_replaces``,
  ``_wm_importance`` and any other) goes to disk as is; only ``_wm_expires_at`` stays
  behind. A fact without ``_wm_at`` gets the save time. A ``_wm_replaces`` naming an
  item saved in the same call becomes that item's fact id; one naming an item save()
  leaves out (a ttl item, or one the distiller dropped) or no fact at all is dropped.
- Saves to one path from several processes take turns on ``<path>/facts.lock``
  (untested on Windows). save() holds it while your embedder runs for the new facts,
  so a hung embedder blocks other saves to that path.
- The handle from load() is read-only: ``add``, ``add_many`` and ``save`` raise.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from vxdb import Database
from vxdb.agent.memory import _EXPIRES_AT, _IMPORTANCE, Embedder, WorkingMemory

FACTS = "wm_facts"
_AT, _SOURCE, _REPLACES = "_wm_at", "_wm_source", "_wm_replaces"
# config.json spells metrics as Rust enum names. The aliases mirror parse_metric in
# crates/vxdb-python/src/lib.rs.
_FROM_CONFIG = {"Cosine": "cosine", "Euclidean": "euclidean", "DotProduct": "dot"}
_ALIASES = {"l2": "euclidean", "ip": "dot", "dot_product": "dot", "dotproduct": "dot"}

Distiller = Callable[[list[dict]], list]
_WINDOWS = os.name == "nt"


class _Facts(WorkingMemory):
    """A read-only WorkingMemory over the facts at a path. Built by :func:`load`."""

    def add(self, *args, **kwargs):
        raise RuntimeError("facts from load() are read-only: add to a scratch() memory and save() it")

    # save() would re-list superseded facts and write them back as current ones.
    add_many = save = add

    def close(self) -> None:
        """Release the handle and its files. The facts stay on disk."""
        self._closed = True
        self._col = self._db = None


def load(path: str | os.PathLike, embed: Embedder, *, clock: Callable[[], float] | None = None) -> WorkingMemory:
    """Open the facts saved at ``path`` for recall, match and seen.

    A path with no saved facts gives an empty handle and writes nothing. The handle
    reads the facts as they are now; load() again to see later saves.
    """
    path = os.fspath(path)
    cfg = _config(path)
    facts = _Facts(embed, metric=_FROM_CONFIG[cfg["metric"]] if cfg else "cosine", name=FACTS, clock=clock)
    facts._weighted = True  # saved facts can carry importance, so recall re-ranks
    if cfg:
        _check(cfg, facts._dim, facts._metric, path)
        facts._db.delete_collection(FACTS)  # the empty in-memory stand-in
        facts._db = Database(path)
        facts._col = facts._db.get_collection(FACTS)
    return facts


def save(wm: WorkingMemory, path: str | os.PathLike, *, distill: Distiller | None = None) -> list[str]:
    """Distill ``wm``'s session into facts and merge them into the facts at ``path``.

    Prefer :meth:`WorkingMemory.save`. Returns one fact id per fact. save() holds
    ``<path>/facts.lock`` while your embedder runs for the new facts, so a hung
    embedder blocks other saves to the same path until it returns.
    """
    wm._guard()
    path = os.fspath(path)
    cfg = _config(path)
    if cfg:  # fail before the distiller spends a model call
        _check(cfg, wm._dim, wm._metric, path)
    items = _items(wm)
    facts = _as_facts(distill(items) if distill and items else items)
    if not facts:
        return []
    now = wm._clock()
    with _turn(path):
        col = _open(path, wm._dim, wm._metric)  # checks again: another save may have created it
        rows = _everything(col, wm._dim)
        # A fact a newer one replaces is history: the same text saved again is a new,
        # current fact, so dedupe only against facts nothing replaces.
        replaced = {(h.get("metadata") or {}).get(_REPLACES) for h in rows}
        known, text_of, session = {}, {}, 0  # known: text -> current id; text_of: every id
        for h in rows:
            text_of[h["id"]] = h.get("document")
            if h["id"] not in replaced:
                known.setdefault(h.get("document"), h["id"])
            head = h["id"].split("-", 1)[0]
            if head[:1] == "s" and head[1:].isdigit():
                session = max(session, int(head[1:]))

        ids, new, remap = [], [], {}  # new: indexes of facts to write; remap: item id -> fact id
        for i, f in enumerate(facts):
            target = _target(f, remap)
            if target is not None and known.get(text_of.get(target)) == target:
                del known[text_of[target]]  # replaced in this save, so no longer current
            if f["text"] not in known:
                known[f["text"]] = fid = f"s{session + 1}-{len(new)}"
                text_of[fid] = f["text"]
                new.append(i)
            ids.append(known[f["text"]])
            if "id" in f:
                remap[str(f["id"])] = ids[-1]
        if new:  # embed only what gets written: known facts cost no embedder call
            col.upsert(
                ids=[ids[i] for i in new],
                vectors=wm._embed_batch([facts[i]["text"] for i in new]),
                metadata=[_meta(facts[i], remap, text_of, now) for i in new],
                documents=[facts[i]["text"] for i in new],
            )
    return ids


def _target(fact: dict, remap: dict):
    """The id ``fact`` replaces, with a scratchpad item id mapped to its fact id."""
    target = fact.get("replaces")
    if target is None:
        target = (fact.get("metadata") or {}).get(_REPLACES)
    return None if target is None else remap.get(str(target), target)


def _meta(fact: dict, remap: dict, saved: dict, now: float) -> dict:
    meta = dict(fact.get("metadata") or {})
    meta.pop(_EXPIRES_AT, None)  # a ttl would let lazy purge delete a saved fact
    meta.pop(_REPLACES, None)
    if fact.get("importance", 1.0) != 1.0:
        meta[_IMPORTANCE] = fact["importance"]
    if fact.get("source") is not None:
        meta[_SOURCE] = fact["source"]
    target = _target(fact, remap)
    if target in saved:  # a link to an item save() left out would name nothing
        meta[_REPLACES] = target
    meta.setdefault(_AT, now)
    return meta


def _items(wm: WorkingMemory) -> list[dict]:
    """The scratchpad's items without a ttl, in add order (see the module docstring)."""
    items = []
    for h in _everything(wm._col, wm._dim):
        meta = dict(h.get("metadata") or {})
        if _EXPIRES_AT in meta:
            continue
        imp = meta.pop(_IMPORTANCE, 1.0)
        items.append({"id": h["id"], "text": h.get("document"), "metadata": meta, "importance": imp})
    # Add order: by add time when the items carry one, then by id ("2" before "10").
    items.sort(key=lambda it: (it["metadata"].get(_AT, 0.0), len(it["id"]), it["id"]))
    return items


def _everything(col, dim: int) -> list[dict]:
    """Every row of ``col``: a query for all of them. Exact on a flat index.

    ponytail: an HNSW graph search misses rows (in Docker, 4,979 of 5,000 and
    16,773 of 20,000), so an HNSW scratchpad that large cannot save. An engine
    scan API would lift that.
    """
    n = col.count()
    hits = col.query(vector=[1.0] + [0.0] * (dim - 1), top_k=n, ef_search=n) if n else []
    if len(hits) < n:
        raise RuntimeError(
            f"save() could list only {len(hits)} of {n} items, so it saved nothing. An HNSW "
            "scratchpad cannot list every item; use index='flat' (the default) for one you save."
        )
    return hits


def _as_facts(raw: list) -> list[dict]:
    out = []
    for f in raw:
        f = {"text": f} if isinstance(f, str) else f
        if not isinstance(f, dict) or not isinstance(f.get("text"), str):
            raise TypeError(f"distill must return strings or dicts with a 'text' string, got {f!r}")
        if f.get("importance", 1.0) <= 0:
            raise ValueError("importance must be > 0")
        out.append(f)
    return out


def _config(path: str) -> dict | None:
    import json  # here, not at the top: `import vxdb.agent` stays as fast as before

    try:
        with open(os.path.join(path, "collections", FACTS, "config.json")) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def _check(cfg: dict, dim: int, metric: str, path: str) -> None:
    have = (cfg["dimension"], _FROM_CONFIG[cfg["metric"]])
    want = (dim, _ALIASES.get(metric.lower(), metric.lower()))
    if have != want:
        raise ValueError(
            f"the facts at {path!r} are {have[0]}-d {have[1]} vectors, but this memory makes "
            f"{want[0]}-d {want[1]} vectors. Use the embedder and metric those facts were saved "
            "with, or save to a new path."
        )


def _open(path: str, dim: int, metric: str):
    """The ``wm_facts`` collection at ``path``, created on the first save. Call inside :func:`_turn`."""
    db = Database(path)
    if FACTS not in db.list_collections():
        db.create_collection(FACTS, dimension=dim, metric=metric, index="flat")
    _check(_config(path), dim, metric, path)
    return db.get_collection(FACTS)


@contextmanager
def _turn(path: str) -> Iterator[None]:
    """Hold ``<path>/facts.lock`` so saves from several processes run one at a time.

    The engine's own lock keeps concurrent writes from corrupting the database. This
    one makes read, dedupe and write a single step, so two sessions cannot double a
    fact or take the same session number.
    """
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "facts.lock"), "a") as f:
        if _WINDOWS:  # ponytail: untested on Windows, like the engine's own lock
            import errno
            import msvcrt

            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError as e:  # LK_LOCK gives up after 10 s with EDEADLOCK: keep waiting
                    if e.errno != errno.EDEADLOCK:
                        raise
            try:
                yield
            finally:
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
            yield  # closing the file releases the lock
