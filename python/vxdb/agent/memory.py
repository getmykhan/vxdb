"""Ephemeral, in-process semantic working memory for agents.

The defining idea: this is a vector database you *allocate* like a data structure, not
one you *connect to* like a service. Because it lives in-process and creates/destroys
instantly, an agent can consult it on **every step** of its loop. Doing that against a
networked service would be too slow and too expensive.

    from vxdb.agent import scratch

    wm = scratch(embed)                       # in-memory, instant
    wm.add("checkout depends on tax-service", metadata={"hop": 1})
    hits = wm.recall("what does checkout use for tax", k=3)   # working-memory recall
    dup = wm.match("checkout tax dependency", threshold=0.85) # dedup / loop guard
    wm.close()                                # instant destroy

Items can carry an ``importance`` weight (recall ranks by similarity weighted by
importance) and a ``ttl`` in seconds (expired items stop appearing in recall and
``match`` and are purged lazily). ``stats()`` reports counters and latency.

``WorkingMemory`` is also a context manager. It is built entirely on the embedded
``vxdb.Database`` (zero Rust changes); the only net-new behavior over the raw API is
auto-embedding, namespacing, and **normalizing the engine's distance into a
similarity** (the raw ``query`` returns ``score`` as a *distance*, where smaller is
closer; here ``similarity`` is higher-is-better).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from time import perf_counter, time
from typing import Any

from vxdb import Database

# Bookkeeping rides in reserved metadata keys so the engine needs no schema change.
# They are stripped from ``Recall.metadata``.
_IMPORTANCE = "_wm_importance"
_EXPIRES_AT = "_wm_expires_at"


def _summary(samples: list[float]) -> dict:
    if not samples:
        return {"count": 0}
    s = sorted(samples)
    return {
        "count": len(s),
        "p50_us": s[len(s) // 2],
        "p99_us": s[min(len(s) - 1, int(len(s) * 0.99))],
        "mean_us": sum(s) / len(s),
        "max_us": s[-1],
    }


# An embedder is either an EmbeddingFunction (has ``.embed``) or a plain callable.
Embedder = Callable[[list[str]], list[list[float]]] | Any


class Recall(dict):
    """A recall hit. A dict with convenience attributes: ``text``, ``similarity``,
    ``score``, ``importance``, ``metadata``, ``id`` (so it prints nicely and is
    JSON-friendly)."""

    @property
    def text(self) -> str | None:
        return self.get("text")

    @property
    def similarity(self) -> float:
        return self["similarity"]

    @property
    def score(self) -> float:
        """Ranking score: similarity weighted by importance."""
        return self.get("score", self["similarity"])

    @property
    def importance(self) -> float:
        return self.get("importance", 1.0)

    @property
    def metadata(self) -> dict:
        return self.get("metadata") or {}

    @property
    def id(self) -> str:
        return self["id"]


class WorkingMemory:
    """An ephemeral, in-process semantic scratchpad scoped to a single agent run.

    Allocate it, add to it, recall/match against it, drop it. No disk, no network.
    """

    def __init__(
        self,
        embed: Embedder,
        *,
        metric: str = "cosine",
        index: str = "flat",
        name: str | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._embed = embed
        self._metric = metric.lower()  # the engine takes any case; _similarity compares lowercase
        self._seq = 0
        self._closed = False
        self._clock = clock or time  # injectable so TTL tests need no sleeps
        self._counters = {"adds": 0, "recalls": 0, "expired_purged": 0}
        # Pay for use: recall and match fetch exactly what they return until some item
        # has a non-default importance or a ttl. ponytail: never resets once set.
        self._weighted = False
        # Per-op latency samples (microseconds). The store op is the in-process vxdb cost;
        # embed is the (often networked) embedder cost, tracked separately so callers can
        # see exactly how fast the vxdb operation itself returns. Set before the dim probe.
        self.timing: dict[str, list[float]] = {"embed_us": [], "write_us": [], "query_us": []}
        self._db = Database()  # path=None -> in-memory; instant create
        self._name = name or f"wm-{uuid.uuid4().hex[:8]}"
        dim = self._dim = len(self._embed_one("dimension probe"))
        self._col = self._db.create_collection(self._name, dimension=dim, metric=metric, index=index)

    # -- embedding helpers -------------------------------------------------
    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        fn = self._embed
        t = perf_counter()
        vecs = fn.embed(list(texts)) if hasattr(fn, "embed") else fn(list(texts))
        self.timing["embed_us"].append((perf_counter() - t) * 1e6)
        # Accept numpy arrays transparently.
        return [list(v) for v in vecs]

    def _embed_one(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]

    def timing_summary(self) -> dict:
        """Latency summary (us) for embed vs the vxdb store ops, measured live."""
        return {k: _summary(v) for k, v in self.timing.items()}

    def _similarity(self, score: float) -> float:
        """Map the engine's distance ``score`` to higher-is-better similarity."""
        if self._metric == "cosine":
            return 1.0 - score  # cosine distance = 1 - cos_sim
        if self._metric == "dot":
            return -score  # engine stores -dot_product as the distance
        return -score  # euclidean: smaller distance is better

    def _fmt(self, hit: dict) -> Recall:
        meta = hit.get("metadata") or {}
        return Recall(
            id=hit["id"],
            text=hit.get("document"),
            similarity=self._similarity(hit["score"]),
            metadata={k: v for k, v in meta.items() if not k.startswith("_wm_")},
        )

    # -- importance / ttl bookkeeping -------------------------------------
    def _stamp(self, metadata: dict | None, importance: float, ttl: float | None, now: float) -> dict:
        if importance <= 0:
            raise ValueError("importance must be > 0")
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be > 0 seconds")
        meta = dict(metadata or {})
        if importance != 1.0:
            meta[_IMPORTANCE] = importance
            self._weighted = True
        if ttl is not None:
            meta[_EXPIRES_AT] = now + ttl
            self._weighted = True
        return meta

    def _live_hits(self, vec: list[float], fetch_k: int, where: dict | None) -> list[dict]:
        """Query, then delete and drop any expired hits (lazy TTL purge)."""
        t = perf_counter()
        hits = self._col.query(vector=vec, top_k=fetch_k, filter=where)
        self.timing["query_us"].append((perf_counter() - t) * 1e6)
        now = self._clock()
        dead = [h["id"] for h in hits if (h.get("metadata") or {}).get(_EXPIRES_AT, now + 1) <= now]
        if not dead:
            return hits
        self._col.delete(dead)
        self._counters["expired_purged"] += len(dead)
        dead_set = set(dead)
        return [h for h in hits if h["id"] not in dead_set]

    # -- writes ------------------------------------------------------------
    def add(
        self,
        text: str,
        metadata: dict | None = None,
        *,
        id: str | None = None,
        importance: float = 1.0,
        ttl: float | None = None,
    ) -> str:
        """Embed and store ``text``. Returns its id (auto-assigned if not given).

        ``importance`` (> 0) weights this item in recall ranking. ``ttl`` is a lifetime
        in seconds; after it, the item stops appearing in recall and ``match``.
        """
        self._guard()
        vid = id or str(self._seq)
        vec = self._embed_one(text)
        meta = self._stamp(metadata, importance, ttl, self._clock())
        t = perf_counter()
        self._col.upsert(ids=[vid], vectors=[vec], metadata=[meta], documents=[text])
        self.timing["write_us"].append((perf_counter() - t) * 1e6)
        self._counters["adds"] += 1
        self._seq += 1
        return vid

    def add_many(
        self,
        texts: Sequence[str],
        metadatas: Sequence[dict] | None = None,
        *,
        ids: Sequence[str] | None = None,
        importances: Sequence[float] | None = None,
        ttl: float | None = None,
    ) -> list[str]:
        """Batch ``add`` (one embedding call for the whole batch).

        ``importances`` weights items one by one; ``ttl`` applies to the whole batch.
        """
        self._guard()
        texts = list(texts)
        if ids is None:
            ids = [str(self._seq + i) for i in range(len(texts))]
        now = self._clock()
        raw = list(metadatas) if metadatas else [{} for _ in texts]
        imps = list(importances) if importances else [1.0] * len(texts)
        if len(imps) != len(texts):
            raise ValueError("importances must have one value per text")
        metas = [self._stamp(m, imp, ttl, now) for m, imp in zip(raw, imps)]
        self._col.upsert(ids=list(ids), vectors=self._embed_batch(texts), metadata=metas, documents=texts)
        self._counters["adds"] += len(texts)
        self._seq += len(texts)
        return list(ids)

    # -- reads -------------------------------------------------------------
    def recall(self, query: str, k: int = 5, *, where: dict | None = None) -> list[Recall]:
        """Working-memory recall: the top-``k`` items by importance-weighted similarity.

        Importance re-ranks the ``max(4k, 16)`` nearest items; expired items never appear.
        """
        self._guard()
        vec = self._embed_one(query)
        hits = self._live_hits(vec, max(4 * k, 16) if self._weighted else k, where)
        out = []
        for h in hits:
            r = self._fmt(h)
            imp = (h.get("metadata") or {}).get(_IMPORTANCE, 1.0)
            sim = r["similarity"]
            # Importance always helps: scale a positive similarity up, a negative one
            # (euclidean and dot similarities are negative) toward zero.
            r["importance"] = imp
            r["score"] = sim * imp if sim >= 0 else sim / imp
            out.append(r)
        out.sort(key=lambda r: r["score"], reverse=True)
        self._counters["recalls"] += 1
        return out[:k]

    def match(self, text: str, threshold: float = 0.85, *, where: dict | None = None) -> Recall | None:
        """Dedup / loop guard: the closest live item if its raw similarity ≥ ``threshold``.

        Importance does not apply here: dedup is about closeness, not priority.
        """
        self._guard()
        vec = self._embed_one(text)
        hits = self._live_hits(vec, 4 if self._weighted else 1, where)
        if hits:
            hit = self._fmt(hits[0])
            if hit["similarity"] >= threshold:
                return hit
        return None

    def seen(self, text: str, threshold: float = 0.85) -> bool:
        """Boolean sugar over :meth:`match` for the ``have I done this?`` case."""
        return self.match(text, threshold) is not None

    # -- introspection -----------------------------------------------------
    def stats(self) -> dict:
        """Item count, counters (adds, recalls, expired_purged) and latency summaries."""
        return {"items": len(self), **self._counters, "timing": self.timing_summary()}

    # -- persistent facts --------------------------------------------------
    def save(self, path: str, *, distill: Callable[[list[dict]], list] | None = None) -> list[str]:
        """Merge this session into the facts saved at ``path`` (created on first save).

        ``path`` is a str or path-like. ``distill`` is your function, like ``embed``: it
        gets the session's items and returns the facts to keep. With none, the items are
        saved as they are. Returns one fact id per fact. Read them back with
        :func:`vxdb.agent.load`; the merge rules are in :mod:`vxdb.agent.facts`.
        """
        from vxdb.agent.facts import save

        return save(self, path, distill=distill)

    # -- lifecycle ---------------------------------------------------------
    def __len__(self) -> int:
        return 0 if self._closed else self._col.count()

    def close(self) -> None:
        """Drop the underlying collection. Idempotent."""
        if not self._closed:
            try:
                self._db.delete_collection(self._name)
            finally:
                self._closed = True

    def _guard(self) -> None:
        if self._closed:
            raise RuntimeError("WorkingMemory is closed")

    def __enter__(self) -> WorkingMemory:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else f"{len(self)} items"
        return f"WorkingMemory(name={self._name!r}, {state})"


def scratch(embed: Embedder, **kwargs: Any) -> WorkingMemory:
    """Allocate a fresh ephemeral :class:`WorkingMemory`. Sugar for the constructor."""
    return WorkingMemory(embed, **kwargs)
