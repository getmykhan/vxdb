# Changelog

All notable changes to vxdb will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.13] - 2026-12-22

Affects: Both. Agent memory gains `save()` and `load()` for facts that outlast
a run, plus a metric-name fix. `query()` hits gain a `distance` key in embedded
mode and from `vxdb-server`; nothing else in the database changes.

### Added

- **`query()` hits carry `distance`.** Each hit from `Collection.query`, in
  embedded mode and from `vxdb-server`, now has a `distance` key holding the
  same number as `score`: 0 means identical and lower is closer. Keyword and
  hybrid hits keep `score` only, since BM25 and RRF scores rank
  higher-is-better. `score` stays as it was, so no code breaks.
- **Search hits build faster.** The Python binding now reuses interned keys
  for every hit dict instead of making new key strings per hit. On the Mac
  mini in Docker (10k x 384-d, in-memory, 5 alternating rounds), a top-100
  HNSW query went from 121.4 to 116.6 µs p50, with the new `distance` key
  included. Top-10 queries stayed within noise.
- **Agent memory keeps facts across runs.** `WorkingMemory.save(path,
  distill=fn)` turns the scratchpad into facts and merges them into a vxdb
  database at `path` (a str or `pathlib.Path`). `vxdb.agent.load(path, embed)`
  reads them back in a later run as a read-only `WorkingMemory` with `recall`,
  `match` and `seen`; its `add` and `save` raise. vxdb makes no model call:
  `distill` is your function, like `embed`. It gets the run's items (auto ids
  in add order, custom ids sorted by length, then text) and returns strings or
  dicts with `text` and optional `metadata`, `importance`, `source` and
  `replaces`. Without it, `save()` keeps every item verbatim.
- **Every save to a path lands in one collection.** Repeated runs add to the
  same `wm_facts` collection (flat index), and fact ids carry the save's
  session number (`s1-0`, `s2-3`), so two runs never collide. `save()` skips a
  fact whose exact text is already saved and not replaced by a newer fact,
  returns the saved id for it, and never deletes or rewrites a saved fact. A
  fact replaced earlier in the same save doesn't count either, so an agent
  that goes back to an earlier answer gets a new current fact. An item's
  `importance` carries over and ranks recall on the loaded facts. Items added
  with a `ttl` stay out, and a `replaces` link to an item that stays out is
  dropped. The collection's `config.json` is the only record of dimension and
  metric; a different embedder dimension or metric raises `ValueError` before
  the distiller runs. `save()` lists the scratchpad with one query, so it needs
  the default flat index: an HNSW graph search missed 21 of 5,000 items in
  Docker, and `save()` raises `RuntimeError` instead of saving part of a run.
- **Processes can save to one path at the same time.** Saves take turns on
  `<path>/facts.lock` (tested on Linux; the Windows path is untested). In
  Docker, 8 processes saving 5 times each at once stored all 801 facts, the
  shared one once, each vector under its own id. Without the lock, a 4-process
  run lost or doubled facts and one writer crashed. `save()` holds the lock
  while your embedder runs for the new facts, so a hung embedder blocks other
  saves to that path.

### Fixed

- **`scratch(embed, metric="COSINE")` reports real similarities.** The engine
  accepts a metric in any case, but `WorkingMemory` compared the name
  case-sensitively and mapped an uppercase `"COSINE"` like euclidean, so an
  exact match came back with similarity 0 instead of 1. The metric name is now
  lowercased once.

## [0.6.12] - 2026-12-17

Affects: Database (HNSW collections). Agent memory uses the flat index unless
you pass `index="hnsw"`, so the default agent path is unchanged; agents on HNSW
gain most on near-duplicate notes.

### Changed

- **HNSW picks each node's links with the diversity heuristic**, the rule
  hnswlib, FAISS and Qdrant use, instead of keeping the m nearest candidates. A
  candidate becomes a link only if no link already kept sits closer to it than
  the node does; the nearest dropped candidates then top the list back up to
  m / 2, which keeps outliers around a hub reachable. Measured in Docker on an
  M4 Mac mini with arXiv title embeddings (768-d, cosine), top 100, one build
  running both rules, median of 3 rounds, same results in every round:

  | 100k vectors | 0.6.11 rule | now |
  |---|---|---|
  | recall@100, `ef_search=150` (default) ↑ | 0.914 | 0.941 |
  | recall@10, default ↑ | 0.972 | 0.988 |
  | QPS, default ↑ | 4,754 | 4,372 |
  | insert vec/s, one thread ↑ | 6,443 | 5,442 |
  | top-10 query on disk, p50 ↓ | 188 µs | 201 µs |
  | one-row upsert on disk, p50 ↓ | 612 µs | 655 µs |

  At matched recall it runs faster: `ef_search=200` now finds 0.961 of the true
  top 100 at 3,354 QPS, where 0.6.11 needed `ef_search=275` for 0.956 at 2,911.
  At 10k, the default finds 0.978 instead of 0.963 at 7,714 QPS instead of
  7,412, and `ef_search=200` finds 0.989 at 6,360 QPS against 0.986 at 4,758
  for 0.6.11 at 275. Memory stays at 711 MB for 100k vectors.

  Clustered data gains more. 20k synthetic vectors, 6 seeds, recall@100 at
  the default, every seed up: near-duplicates 0.668 to 0.832, 1536-d 0.921 to
  0.999, and one dimension 20 to 100 times the others 0.918 to 0.997-0.999.

  What it costs:

  - Inserts run 13 to 16% slower: 5,442 vectors/s at 100k, still ahead of
    zvec (3,753) and Qdrant Edge (3,500) in the README benchmark.
  - At the default `ef_search=150` a 100k collection answers 8% fewer top-100
    queries per second and a top-10 query takes 13 µs longer, because the
    search finds more of the true neighbors. At every recall level measured it
    runs faster than 0.6.11.
  - Dot product keeps the nearest rule: the heuristic's reasoning needs a
    distance, and dot product isn't one.

- **Stores saved by 0.6.6 to 0.6.11 keep the nearest rule** until their graph
  rebuilds, because mixing the rules costs recall: a graph built to 90k by the
  old rule and grown to 100k by the new one scored 0.907 recall@100, against
  0.912 for the old rule alone (3 insert orders). This release grows such a
  store exactly as 0.6.11 does, with the same recall in all 3 orders. An open
  rebuilds the graph under the new rule when 20% of it is deleted, 10% moved,
  or more than 10% of the rows are new. To switch a store now, delete its
  `collections/<name>/index.vxs`: the next open rebuilds the graph (18 s at
  100k on the M4) and close saves it, and recall@100 at the default goes from
  0.911 to 0.941.
- `index.vxs` records the rule in a header byte that older versions ignore, so
  going back to 0.6.11 works. 0.6.11 grows a store this version wrote by the
  nearest rule (recall@100 0.939 after growing a 90k graph to 100k) and saves
  the byte as 0, so the store stays on the nearest rule from then on.
- The README benchmarks show 0.6.12, run on December 17 from a wheel built
  the way CI builds the one on PyPI, next to zvec 0.9.0 (within 3% of its
  README rows). The matched-recall row moves from `ef_search=275` to 200: it
  finds 0.989 of the true top 100 at 10k and 0.961 at 100k, more than any
  engine in the table, and runs 2.3x and 2.25x as fast as zvec. At the
  default, vxdb answers 7,019 queries a second at 10k and 4,018 at 100k
  (7,328 and 4,281 for 0.6.11), and inserts 5,421 vectors a second at 100k
  (6,251).

## [0.6.11] - 2026-12-10

Affects: Both. `vxdb-server --path` gives agent hosts a warm store that
survives restarts, and `vxdb.Client` drops httpx, which halves an agent
hook that talks to the server. Faster persistent upserts and deletes touch
the database only; the in-memory agent path is unchanged.

### Added

- **`vxdb-server --path DIR` keeps collections on disk** (env `VXDB_PATH`).
  The server opens DIR with the same engine and files as
  `vxdb.Database(path=DIR)`, so a server and embedded processes can share one
  store. Without the flag the server stays in-memory, as before. A process
  sees rows another process wrote once it reopens the store; for the server
  that means a restart. Measured in Docker on an M4 Mac mini against 0.6.10's
  server in the same session: 768-d HNSW cosine with documents and metadata,
  one keep-alive client, median of 5 rounds:

  | 100k rows | 0.6.10, in-memory | `--path` |
  |---|---|---|
  | restart to first query ↓ | 43.7 s (rows re-sent over HTTP) | 11 ms (58 ms, cold page cache) |
  | server memory after start ↓ | 547 MB | 115 MB |
  | query, top 10, p50 / p99 ↓ | 0.31 / 0.38 ms | 0.36 / 0.44 ms once warm |
  | keyword search, p50 ↓ | 5.0 ms | 4.1 ms |
  | upsert, 1 row, p50 / p99 ↓ | 0.31 / 0.50 ms | 0.72 / 1.15 ms |
  | upsert, 64 rows, p50 ↓ | 15.9 ms | 16.4 ms |
  | SIGTERM to exit ↓ | 6.5 ms (killed, nothing saved) | 71 ms (saves both indexes) |

  At 10k rows a restart takes 3.1 ms (11 ms cold) instead of a 3.5 s reload.
  For agent hooks, a warm `--path` server pays off when the hook runs `curl`:
  one recall plus one saved note takes 5.4 ms per hook process at 100k,
  against 29 ms for an embedded Python hook that opens the store itself. At 1M
  rows (one in-memory reload, 5 `--path` restarts) a restart takes 92 ms (0.69
  s cold) instead of a 9.3 min reload, and the server starts at 512 MB instead
  of 5.5 GB. Without `--path` the server answers requests as fast as 0.6.10's:
  over 20 interleaved rounds of 250 queries, query p50 moved +1.5% at 10k and
  -1.8% at 100k.

  What it costs:

  - Each upsert writes SQLite before it returns: 0.4 ms more for one row,
    4% more for 64 rows.
  - The first queries after a start read pages and metadata from disk: over
    the first 500 queries at 100k, p50 is 0.53 ms and p99 2.2 ms; at 1M,
    5.3 ms and 19.7 ms. The same queries repeated run at the warm numbers
    above, and at 1M at 0.64 / 1.21 ms against 0.54 / 0.68 ms in memory.
  - At 1M a one-row upsert takes 1.05 ms instead of 0.47 ms, and a graceful
    shutdown that saves both indexes takes 0.93 s.
  - A hook that starts Python on every call gains nothing from the server:
    Python start and `import urllib` cost more than an embedded open. At
    100k, that hook takes 31 ms through the server and 29 ms embedded.

### Changed

- **The server shuts down gracefully on SIGTERM and SIGINT.** It stops
  accepting connections, finishes the requests in flight, then closes the
  database: with `--path` that saves `index.vxs` and `text.vxs` like an
  embedded `close()`. In the Docker image the server runs as PID 1, which
  ignored SIGTERM, so `docker stop` waited out its 10 s grace period and
  killed it (exit 137). It now exits in 0.15 s with code 0 (median of 5 on
  the mini).
- **The Docker image creates `/data` owned by its `vxdb` user**, so a named
  volume mounted there is writable. The default command still runs
  in-memory: add `-e VXDB_PATH=/data` to persist.
- **`vxdb.Client` uses only the Python standard library.** It sent requests
  with httpx; it now uses `http.client` and keeps its connections alive, one
  per concurrent request. vxdb has no dependencies left: `pip install vxdb`
  is all server mode needs, and the `server` extra stays, empty, so
  `pip install 'vxdb[server]'` keeps working. Most of the gain is httpx's
  import, about 24 ms per process. Measured in Docker on an M4 Mac mini
  against 0.6.10's httpx client in the same session, one vxdb-server 0.6.10
  holding 100k 768-d HNSW rows with documents and metadata, interleaved,
  medians of 25 processes per variant and of 7 rounds of 1,000 queries:

  | 100k rows | 0.6.10 (httpx) | now |
  |---|---|---|
  | agent hook process (Python start, import, query, write, close) ↓ | 52.5 ms | 23.7 ms |
  | `import vxdb` + first query ↓ | 39.4 ms | 15.4 ms |
  | 1,000 queries, one thread ↑ | 1,464 req/s | 1,747 req/s |
  | 1,000 queries, 4 threads sharing one client ↑ | 1,998 req/s | 2,954 req/s |
  | installed size of `vxdb[server]` ↓ | 6,056 KiB, 8 packages | 3,580 KiB, 1 package |

  50-row upserts and keyword search take as long as before: server work
  dominates them.
  Methods, return values, `VexClientError` messages, the 30 s timeout,
  keep-alive and thread safety stay as they were, and
  `tests/test_client_stdlib.py` pins them.
- Network failures raise standard-library errors, all `OSError`s:
  `ConnectionRefusedError` when nothing listens, `TimeoutError` after 30 s
  without a response, `ConnectionError` when the server drops the connection.
  Code that catches httpx errors keeps working for now (see Deprecated).
- `Client("localhost:8080")` and other URLs without `http://` or `https://`
  raise `ValueError` when you build the client. 0.6.10 built it and raised
  `httpx.UnsupportedProtocol` on the first request.
- Proxies: the client reads `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and
  `NO_PROXY` (either case, lowercase first) and picks a proxy the way httpx
  did. Plain `http://` goes to the proxy with the absolute URL; `https://`
  goes through a `CONNECT` tunnel. Two differences: on macOS and Windows,
  httpx fell back to the system proxy settings when no variable was set, and
  the client reads only the environment; an `https://` proxy for an
  `https://` server and socks proxies raise `ValueError` when you build the
  client (httpx took both, socks with its `socks` extra).
- Before reusing a kept-alive connection, the client checks whether the
  server closed it, as httpx did. When a connection breaks as a request goes
  out, it resends queries, keyword and hybrid searches, counts, lists and
  upserts once; it never resends a delete or a collection create or delete,
  which may have landed.

- The README benchmarks show 0.6.11, measured from a wheel built the way CI
  builds the one on PyPI (rustc 1.100.1, cross-compiled for manylinux2014)
  instead of a native source build. At matched recall vxdb runs 1.9x as fast
  as zvec 0.9.0 at 10k and 100k; the README said 2.0x at 10k. Flat inserts
  at 100k read 220,796 vec/s, behind LanceDB's 268,781.

### Deprecated

- Catching httpx exceptions from `vxdb.Client`. Where httpx is installed, a
  network failure is also an instance of the httpx type 0.6.10 raised
  (`httpx.ConnectError`, `httpx.ConnectTimeout`, `httpx.ReadTimeout`,
  `httpx.ReadError` or `httpx.RemoteProtocolError`), and the client emits a
  `DeprecationWarning`. vxdb 0.7 drops the httpx types; catch `OSError`
  instead.

### Fixed

- **Bulk inserts into a persistent flat collection run faster than 0.6.9
  again.** vxdb compiled its SQL upsert again for every row it wrote. 0.6.10's
  change-log triggers and its new `ON CONFLICT` upsert made that compile
  slower: each row cost 2.2 µs more CPU, and bulk flat inserts ran 30% slower
  than 0.6.9. vxdb now compiles the upsert and the delete once per connection
  and reuses them. The triggers stay in `store.db`, so a 0.6.9 process
  writing to a 0.6.10 store still gets its writes logged. README benchmark,
  768-d vectors without documents, M4 Mac mini in Docker, median of 3 rounds
  in one session:

  | flat insert, vectors/s ↑ | 0.6.9 | 0.6.10 | now |
  |---|---|---|---|
  | 10k rows | 184,480 | 131,674 | 194,487 |
  | 100k rows | 192,114 | 135,493 | 203,361 |

  Building a flat store with documents and metadata takes 0.82 s instead of
  1.10 s at 100k rows and 13.0 s instead of 16.1 s at 1M. A persistent delete
  takes 5.2 µs instead of 6.2 µs at 100k (p99 13.4 µs instead of 15.9 µs).
  HNSW builds gain 1% at 100k and 6% at 10k. Search speed, recall, reopen
  and single-row upserts measure the same as 0.6.10. The agent hook (open,
  query, write, close) takes 7.7 ms at 10k and 18.0 ms at 100k, against
  8.1 ms and 17.4 ms, inside the spread of the one upsert it makes. This
  removes the bulk flat insert cost listed under 0.6.10.
- Collection names containing `?`, `#` or a `%XX` sequence reach their
  collection. 0.6.10 sent them unescaped, so the server answered 405 or looked
  up another name.

## [0.6.10] - 2026-12-09

Affects: Both (every open of a persistent collection, including agent hooks
that reopen a store; persistent writes and closes; one fix to persistent
upserts)

### Changed

- **Opening a persistent collection reads only what changed since its last
  save.** `store.db` now logs the id of every write. The saved HNSW graph
  (`index.vxs`) and the saved keyword index (`text.vxs`) record the last
  change they cover, so open replays only later changes. Open maps
  `vectors.vex` instead of reading it into memory. Metadata loads as queries
  need it, and the keyword index loads on the first keyword or hybrid query.
  On ARM, HNSW cosine collections also save their 1-byte copies in
  `codes.vxc`, so open no longer encodes every vector. Measured in Docker on
  an M4 Mac mini against 0.6.9 in the same session, 768-d vectors with
  documents and metadata, fresh process per open, median of 15:

  | 100k rows | 0.6.9 | now |
  |---|---|---|
  | open, HNSW ↓ | 251 ms | 8.2 ms |
  | open, flat ↓ | 289 ms | 2.5 ms |
  | open + first query, HNSW, cold page cache ↓ | 303 ms | 68 ms |
  | agent hook: open, query, write, close ↓ | 321 ms | 19 ms |
  | memory after open, HNSW ↓ | 528 MB | 37 MB |
  | memory per process, two processes on one store ↓ | 536 MB | 237 MB |

  At 10k rows, an HNSW open goes from 38.5 ms to 1.3 ms and the agent hook
  from 51 ms to 18 ms. At 1M rows (HNSW with documents, median of 5), open
  goes from 4.4 s to 119 ms, the agent hook from 4.4 s to 92 ms, memory after
  open from 5.2 GB to 412 MB, and two processes on one store from 5.2 GB to
  1.4 GB each. A full hook process (Python start, import, open, query, write,
  close) takes 35 ms instead of 311 ms at 100k. In the README benchmark at
  100k, reopen drops from 0.043 s to 0.006 s (HNSW) and from 0.059 s to
  0.012 s (flat), ahead of every engine there. Results match 0.6.9: a store
  0.6.9 wrote returns the same ids for vector, filtered and keyword queries
  on its first open here and after that open saves, at 100k and 1M. HNSW
  recall@100 stays at 0.96 (10k), 0.90 (100k) and 0.88 (1M), and
  steady-state HNSW search, HNSW inserts and flat search up to 100k run at
  0.6.9's speed.

  What it costs:

  - The first query after an open reads its pages from the mapped files:
    3.3 ms instead of 0.4 ms at 100k HNSW, 18 ms instead of 5 ms at 100k
    flat. With a cold page cache it takes 49 ms (HNSW) and 91 ms (flat), and
    288 ms at 1M HNSW. The pages keep loading over the next queries: the
    first 500 top-100 queries at 100k HNSW take 44 ms longer in total.
  - Flat search scans the mapped `vectors.vex`. Where Linux backs memory with
    transparent huge pages by default (Docker Desktop does), 0.6.9's
    in-memory copy sat on 2 MB pages and the mapping sits on 4 KB pages, so a
    flat query at 1M rows takes 51 ms instead of 49 ms. HNSW search is
    unaffected.
  - The first keyword or hybrid query loads the keyword index: 37 ms at 100k
    instead of 6 ms, and 722 ms at 1M instead of 176 ms.
  - On ARM, `codes.vxc` takes 77 MB at 100k rows (768-d), so an HNSW store
    with documents grows from 341 MB to 443 MB (3.4 GB to 4.4 GB at 1M).
  - A close that saves syncs SQLite's journal and the copies first, so a
    crash can't leave a saved index that claims writes the store lost: 35 ms
    instead of 17 ms at 100k HNSW, and 141 ms instead of 63 ms after a bulk
    write with documents (4.2 s instead of 1.1 s after loading 1M rows). A
    close after a few writes doesn't save.
  - A persistent delete takes 7.0 µs instead of 5.4 µs (the change log).
  - Bulk inserts into a flat collection run 30% slower: 143,400 vectors/s
    instead of 204,784 at 100k in the README benchmark (768-d, no
    documents). That is 0.70 s instead of 0.49 s for 100k rows, still 3.6x
    zvec and 3.3x Qdrant Edge. HNSW inserts are unaffected (6,225/s instead of
    6,064).
  - Keyword search at 10k rows takes 394 µs instead of 365 µs at p50 (100k is
    faster: 3.9 ms instead of 4.5 ms).
  - The first open after upgrading reads every row once and saves: 165 ms at
    100k HNSW with documents, where 0.6.9 took 246 ms on every open. Later
    opens take 8.4 ms.
  - Going back to 0.6.9 works: it reads stores this version wrote and returns
    the same results. Its writes keep adding to the change log, which grows
    until this version opens the store again.

### Fixed

- An upsert without a document keeps the row's stored document. 0.6.9
  cleared it on disk while keyword search in the same process still found the
  row, so the row dropped out of keyword results after a reopen. To clear a
  document, delete the row and insert it again.

## [0.6.9] - 2026-12-09

Affects: Both (docs only)

### Changed

- The README benchmarks show the 1-byte HNSW walk from 0.6.8, measured on an
  M4 Mac mini next to zvec 0.8.1 in the same session. At equal recall, vxdb's
  HNSW search runs 2.0x as fast as zvec's at 10k vectors and 1.8x at 100k, and
  vxdb inserts 1.6x as fast on one thread.

The code matches 0.6.8. The v0.6.8 tag never reached PyPI: we stopped its
release so the PyPI page would carry these numbers.

## [0.6.8] - 2026-12-08

Affects: Database (HNSW cosine search and insert on ARM, every persistent HNSW open)

### Changed

- **HNSW with cosine walks the graph on a 1-byte copy of each vector, then
  scores the finalists on the full floats.** On ARM chips with dot-product
  instructions (Apple M-series, Graviton 2 and later), search and insert run 2
  to 3 times faster at the same recall, and every score you get back is the
  exact float score. Measured in Docker on an M4 Mac mini with arXiv title
  embeddings (768-d), m=16, ef_construction=200, top 100, median of 3 runs:

  | 100k vectors | 0.6.7 | now |
  |---|---|---|
  | QPS at recall@100 0.955 ↑ | 1,152 | 2,687 |
  | QPS, `ef_search=150` ↑ | 1,859 | 4,337 |
  | QPS on disk, 4 threads ↑ | 6,047 | 13,569 |
  | top-10 search on disk ↓ | 528 µs | 208 µs |
  | insert vec/s, one thread ↑ | 1,825 | 6,056 |
  | one-row insert on disk ↓ | 1,124 µs | 601 µs |
  | memory ↓ | 632 MB | 714 MB |

  At 10k vectors, QPS at recall@100 0.985 goes from 2,622 to 5,415 and insert
  from 5,307 to 10,912 vec/s. Recall@100 stays within 0.002 of 0.6.7, also
  after churn, after deleting half the rows, and after reopening.
- Every persistent HNSW open reads each vector once, on up to 4 threads past
  16,384 rows, and reads the SQLite rows with less copying. On ARM it builds
  the cosine copy in the same pass. Open plus the first search at 100k on the
  M4 takes 40.2 ms instead of 53.5 ms (51.7 ms on one core). At 1k rows it
  costs 0.03 ms more.

The copies live only in memory, so files on disk don't change. They cost one
byte per dimension per vector, 13% more memory at 100k. Flat search, and HNSW
search and insert on x86 or with l2 or dot, run as in 0.6.7.

## [0.6.7] - 2026-12-08

Affects: Database (persistent search)

### Changed

- **Searching a persistent collection without documents no longer asks SQLite
  for document text.** Measured in Docker on an M4 laptop with 100k 768-d
  vectors, HNSW defaults, median of 5 runs, same hits and scores:

  | no documents | 0.6.6 | now |
  |---|---|---|
  | QPS, `top_k=100` ↑ | 1,389 | 1,756 |
  | QPS, `top_k=100`, 4 threads ↑ | 4,567 | 5,941 |
  | first query after open, `top_k=10` ↓ | 924 µs | 805 µs |

  If another process or handle writes to the collection, searches go back to
  asking SQLite until you reopen it, so you still get documents written
  elsewhere.
- Searches that return documents reuse one SQL statement instead of building a
  new one per query: 1,267 QPS instead of 1,211 at `top_k=100`, close to the
  run-to-run spread.

## [0.6.6] - 2026-12-08

Affects: Database (persistent HNSW open)

### Added

- `Database.close()` saves each HNSW graph to `collections/<name>/index.vxs`
  and frees the database's memory and files. A `with vxdb.Database(path=...)
  as db:` block closes on exit, and interpreter exit closes any database still
  open. Calls on a closed database raise an error.

### Changed

- **Reopening a persistent HNSW collection loads the saved graph instead of
  rebuilding it.** Measured in Docker on an M4 with 768-d embeddings, 0.6.5
  measured in the same session:

  | vectors | 0.6.5 open ↓ | open now ↓ |
  |---|---|---|
  | 10k | 2.0 s | 0.006 s |
  | 100k | 64 s | 0.06 s |
  | 100k with metadata and documents | 69 s | 0.41 s |
  | 1M | 1,045 s | 1.35 s |

  The 1M row is a median of 3 opens. Its 0.6.5 figure and the documents row
  come from earlier sessions on the same machine. Documents still get re-tokenized for BM25 at
  every open, which is most of the 0.41 s.

  Results don't change: the same writes through 0.6.5 and this release return
  the same top-10 ids and scores, to the bit, for l2, cosine and dot.
- Rows written after the last save join the graph at the next open. When 20%
  of the graph was deleted, 10% was moved, or more than 10% of the rows need
  adding, the open rebuilds the graph and saves it.
- HNSW keeps its graph in flat arrays instead of one object per node. At 100k
  vectors, search runs at 1,415 QPS instead of 1,203, p99 latency drops from
  1.46 to 1.14 ms, and a build runs at 1,825 vectors/s instead of 1,531.
  Recall@100 stays at 0.914. Single-row upserts on a persistent 100k store
  take 1,116 µs instead of 1,349 (p50) and 1,735 µs instead of 3,340 (p99).
  An open peaks at 630 MB instead of 663 to 796 MB.
- **The first open after upgrading rebuilds once**, because 0.6.5 stores have
  no `index.vxs`. It takes as long as a 0.6.5 open (827 s at 1M), then saves
  the graph.

  The costs:
  - `index.vxs` adds 5.4% to a store: 16 MB at 100k, 160 MB at 1M.
  - `close()` takes 3.4 ms at 10k, 15.5 ms at 100k and 0.24 s at 1M. At 1M it
    holds up to 172 MB more while it writes.
  - A process killed before `close()` loses no data. If the saved graph is
    missing or too far behind, the next open rebuilds like 0.6.5 did (55 s at
    100k).
  - The wheel grows by about 56 KB (3.5%).

## [0.6.5] - 2026-12-06

Affects: Both (agent recall and match, flat and HNSW search, HNSW upserts and deletes)

### Changed

- **Queries run faster at the same recall.** Measured in Docker on an M4 with
  768-d embeddings (median of 3 runs, 0.6.4 measured in the same session),
  at 100k vectors:
  - Flat search goes from 99 to 194 QPS.
  - HNSW goes from 845 to 1,186 QPS with recall@100 unchanged at 0.914. A
    build runs at 1,521 vectors/s instead of 988, and reopening takes 65 s
    instead of 101 s.
  - Agent `recall` over 10k items drops from 555 to 243 µs at 384-d and
    from 1,932 to 951 µs at 1536-d. Filtered `recall` is faster at every
    size from 50 to 10k items.

  The changes:
  - Cosine reads each vector's stored inverse norm instead of recomputing it.
  - Flat search keeps the best k in a bounded heap instead of sorting every
    score, and sorts once when a query returns half the rows or more.
  - The flat index keeps its vectors in one contiguous buffer.
  - The NEON dot product runs 8 accumulators.
  - HNSW prefetches each neighbor's vector before scoring it.

  The costs:
  - `add` takes 0.1 to 0.3 µs longer (up to 4%), because it stores the
    vector's norm for later queries. At 10k items its slowest 1% went from
    7.7 to 9.6 µs (384-d), within run-to-run noise but seen in 3 of 3 runs.
  - A 100-item collection at 1536-d holds 128 KB more RAM (14% per item),
    because the vector buffer grows by doubling. At 384-d it holds 128 KB
    less. From 1k to 10k items, RAM per item moves between -4.5% and +3.4%.
  - Flat reopen at 100k takes 7 ms longer (0.064 s).
- **Scores can differ from 0.6.4 by a few ulp** (about 1e-7), because cosine
  now uses stored norms. Exact ties between such scores can come back in a
  different order.

### Fixed

- **HNSW returns an upserted id once, and churn no longer grows the graph.**
  Upserting an existing id left its old node searchable, so a query could
  return the id twice, once scored on its old vector. Now a changed vector
  moves the id's own node, an id added back after a delete takes a deleted
  node's slot, and an unchanged vector keeps its node. Re-embedding a 20k
  corpus 3 times keeps recall@10 at 0.97 and queries at 67 µs, where 0.6.4
  fell to 0.25 at 115 µs, and each re-sync takes 1.8 s instead of 2.7 s.
- **HNSW fills the result list when most ids are deleted.** Search walks the
  same nodes as 0.6.4. When deleted nodes leave fewer than `top_k` live hits,
  it returns the nearest live nodes it passed. With 95% of 20k ids deleted,
  recall@10 rises from 0.74 to 0.86 at the same speed, and no query comes
  back short (0.6.4: 364 of 500). A query on a collection whose ids are all
  deleted returns in 0.4 µs instead of 62 µs. Heavy deletes still cut
  recall, as in 0.6.4: at 99% deleted, recall@10 is 0.41 (0.6.4: 0.19).
  Reopening a persistent store rebuilds the graph without them.

## [0.6.4] - 2026-12-04

Affects: Database (persistent queries with a large top_k), Both (thread-scaling test)

### Fixed

- **A persistent query can return more than 32,766 hits.** Each query fetched
  its hits' documents with one SQL `IN` list, and SQLite binds at most 32,766
  parameters per statement. So `query`, `keyword_search` and `hybrid_query` on
  a `Database(path=...)` collection raised `ValueError: too many SQL variables`
  for a `top_k` above that, with the whole statement in the message. The
  lookup now runs in chunks. In Docker, `top_k=40,000` over 40,000 documents
  fails on 0.6.3 and now returns all 40,000 hits with their documents. A
  smaller `top_k` runs the same single statement as before.

### Changed

- **The thread-scaling test asks for 1.2x instead of 1.6x.**
  `test_concurrent_queries_scale_across_threads` failed on busy machines (1 of
  204 Docker runs). On 4 CPUs with 2 kept busy, 4 threads ran 1.43x to 3.22x
  faster than serial over 40 runs, and the 1.6x bar failed 1 of them. Queries
  that held the GIL would run about 1x, which the test still catches.

## [0.6.3] - 2026-12-01

Affects: Both (Python binding, dependencies)

### Security

- **PyO3 0.22 to 0.29.** Every wheel bundles PyO3, and 0.22 carries three
  advisories: an out-of-bounds read in the `PyList` and `PyTuple` iterators'
  `nth` (high), a missing `Sync` bound on `PyCFunction::new_closure` (medium)
  and an overflow risk in `PyString::from_object` (low). vxdb calls none of
  these APIs, and the Python API is unchanged.
- **Dependency bumps for the other 17 GitHub alerts.** openssl, rustls and
  rustls-webpki come in only through `reqwest`, which the server's tests use,
  so no wheel or server binary links them. They move to 0.10.82, 0.23.46 and
  0.103.17. rand moves from 0.8.5 to 0.8.8 (low: unsound with a custom
  logger).

## [0.6.2] - 2026-12-01

Affects: Both (BM25 index, hybrid and HNSW ties), Database (shared stores, re-created collections)

### Fixed

- **Opening a store with documents is linear again.** The BM25 index summed
  every document's length on each insert to refresh the average, so an open
  rebuilt it in O(n²). The index now keeps a running total. At 100k documents
  in Docker, open drops from 9.3 s to 1.1 s and a fresh 100k build from 10.7 s
  to 2.6 s.
- **Keyword ties come back in a stable order.** Equal BM25 scores used to
  follow hash order, which changed on every run (50 of 50 test queries
  reordered between two processes). `keyword_search` and the keyword side of
  `hybrid_query` now break ties by id, ascending. Scores are unchanged.
- **Hybrid results come back in a stable order.** RRF fusion returned tied
  fused scores in hash order, so `hybrid_query` reordered 50 of 50 test
  queries between two processes. Fused ties now break by id.
- **HNSW builds the same graph in every process on one machine.** The index
  drew node levels from an unseeded RNG and rebuilds its graph on open, so
  `query` on an HNSW collection returned a different top 10 for 4 to 6 of 50
  queries between two processes. A fixed seed makes the graph depend only on
  the inserts and the CPU's distance kernel, so machines with different SIMD
  support can still build different graphs. Recall is unchanged (0.80 at 20k
  vectors).
- **Processes that share a store no longer corrupt it.** Each process appended
  vectors at the count it read when it opened the store, so parallel writers
  overwrote each other's slots, and a stale count could shrink the file under
  another process (SIGBUS). Appends now hold a lock file, `vectors.vex.lock`,
  and start from the count on disk. In Docker, 8 processes writing one store
  for 5 rounds lost 11 to 42 writes per trial on 0.6.0 and all 400 new vectors
  came back under the wrong id. Now no write is lost and every vector returns
  its own id. Processes that open the store while others write no longer fail
  with "file truncated" or a panic. Tested on Linux and macOS; the Windows lock
  path is untested. Building from source now needs Rust 1.89.
- **Two processes creating the same collection no longer wipe it.** The second
  `create_collection` truncated the vectors file the first had already written
  to. It now raises `ValueError` (collection already exists); reopen the
  `Database` to get the collection.
- **A deleted and re-created collection keeps its data across a reopen.**
  `Database(path=...)` logs each `create_collection` and `delete_collection`
  and replays the log on the next open. Replay ran every entry, so after
  create, delete, create, the old delete removed the new collection's files
  and the store came back empty (0 of 100 rows in Docker, on 0.6.0). Replay now
  applies only the last create or delete per collection. Stores written by
  0.6.0 that still hold such a log open with their data intact.

### Changed

- **Smaller BM25 index.** Postings hold integer slots instead of id strings,
  and the index stores each document's distinct terms instead of its full
  token list. At 100k documents the index takes about 36 MB instead of 154 MB.
  Keyword search runs about 2x faster (33.6 to 17.5 ms per query).

## [0.6.1] - 2026-12-01

### Fixed

Affects: Database

- **Keyword and hybrid search no longer scan every vector.** `keyword_search`
  and `hybrid_query` searched the whole collection just to look up metadata
  for the few results they return. They now fetch each result's metadata by
  id. Medians of 30 queries from one Docker run, dim 384: at 300k vectors
  (flat index), `keyword_search` went from 139 ms to 0.35 ms and
  `hybrid_query` from 262 ms to 17 ms, about the cost of the vector search
  inside it. On a 100k HNSW collection, hybrid went from 136 ms to 1.8 ms.
  Full keyword results match 0.6.0 id for id and score for score, and the
  hybrid fusion code is unchanged.
- **Keyword and hybrid hits on HNSW collections could return empty metadata.**
  The old scan searched the HNSW graph with an all-zeros vector, which never
  reaches some nodes, so hits on those nodes came back with `{}`. Every hit now
  carries its own metadata.

### Changed

Affects: Both (docs)

- The logo is back to the monoline vxdb lettering, without the vx ligature
  mark. The favicon shows the lettering's "vx" on an ink tile.

## [0.6.0] - 2026-11-30

Affects: Agent

### Added

- **Importance-weighted recall.** `WorkingMemory.add(..., importance=)` and
  `add_many(..., importances=)` weight items (default 1.0, must be > 0).
  `recall` re-ranks the nearest `max(4k, 16)` items by similarity weighted by
  importance; a higher importance always ranks an item higher, including for
  the euclidean and dot metrics, where similarity is negative. Memories that
  never set an importance or a ttl skip the re-rank and recall exactly as
  before, at the same speed. Hits gain
  `.score` (the ranking key) and `.importance`; `.similarity` stays the raw
  value. `match` and `seen` ignore importance: dedup compares raw closeness.
- **TTL.** `add(..., ttl=)` and `add_many(..., ttl=)` take a lifetime in
  seconds. Expired items stop appearing in `recall` and `match` and are deleted
  from the store when a query meets them.
- **`WorkingMemory.stats()`**: item count, adds, recalls, expired purges, and
  latency summaries.

### Changed

- Recall hits now carry two extra keys, `score` and `importance`. Code that
  checks the exact key set of a hit needs updating.


### Changed

- **SIMD distance kernels.** Cosine, euclidean, and dot distance now use NEON
  on aarch64 (baseline, always available) and AVX2+FMA on x86_64 (detected at
  runtime), with the previous scalar loops kept as the fallback. No API or
  storage change; results are identical. Measured in Docker on 768-d data:
  flat search 2.3-2.5x QPS (10k: 399 -> 933; 100k: 40 -> 89), HNSW search
  ~1.2-1.4x, HNSW build ~1.4x faster.

## [0.5.0] - 2026-07-08

### Added

- **Per-query `ef_search`.** `collection.query(..., ef_search=N)` overrides the
  HNSW search breadth for a single query, trading latency for recall without
  rebuilding the index. Omit it (or pass `None`) to keep the index default
  (150); exact (`flat`) collections ignore the hint. Wired through the native
  binding, the Python `Collection` wrapper, and the type stubs. Higher
  `ef_search` recovers more of the exact top-k as a collection grows, where a
  fixed default silently loses recall at scale.

### Changed

- **Vector search releases the GIL.** `query`, `hybrid_query`, and
  `keyword_search` now run the Rust search with the GIL released, so concurrent
  queries from multiple threads execute in parallel across cores instead of
  serializing behind the interpreter lock. Single-threaded callers are
  unaffected. This makes the documented "zero GIL contention" hot path true for
  concurrent workloads such as a threaded server or an agent runtime.

## [0.4.1] - 2026-07-08

### Fixed

- **BM25 keyword search penalized documents for matching the query.**
  `Bm25Index` stored one posting entry per term occurrence instead of one per
  document, which corrupted scoring twice: document frequency counted
  corpus-wide occurrences (so a term repeated within documents could exceed
  the corpus size and flip the IDF negative), and the scoring loop added each
  term's score once per occurrence, defeating K1 saturation. The more a
  document repeated a query's words, the harder it was penalized, so
  `keyword_search` buried exactly the relevant results and dragged
  `hybrid_query` down with it through RRF. Postings are now
  `term -> (doc id -> term frequency)`: rankings match textbook BM25, and the
  per-posting term-frequency rescan of the document is gone. Expect
  `keyword_search` scores and rankings to change; the new numbers are the
  corrected ones, not a regression.

## [0.4.0] - 2026-07-06

### Added

- **`vxdb.agent`: ephemeral working memory for agents.** `WorkingMemory` (and
  the `scratch()` allocator) is an in-process semantic store an agent can
  consult on every step of its loop: `add`/`add_many` to write, `recall` for
  top-k reads, `match`/`seen` as a dedup and loop guard, context-manager
  lifecycle, and live per-op timing via `timing_summary()`. Store operations
  measure in the ~100 microsecond range, so in-loop memory costs nothing next
  to the LLM and embedder calls. Pure Python over the embedded `Database()`;
  no Rust changes.
- `examples/agent_working_memory.ipynb`: a with/without-memory A/B in notebook
  form, plus the system prompt and `remember`/`recall` tool wiring for a real
  OpenAI Agents SDK agent.
- `tests/test_agent_memory.py`: deterministic, offline coverage for the new
  module.

### Fixed

- `WorkingMemory` similarity was inverted for `metric="dot"`: the engine
  reports `-dot_product` as the distance, and the passthrough mapping returned
  that negated value, so `match`/`seen` thresholds could never fire. Recall
  ordering was unaffected. Similarity now negates the score back to the raw
  dot product.
- `import vxdb` no longer imports `httpx` eagerly. With httpx's CLI extras
  installed, the old module-level import dragged in rich and pygments (~100 ms
  and an `importlib.metadata` load, defeating 0.3.3's lazy-import work). The
  import now happens inside `Client()`, which is the only place it is needed.

### Changed

- README hero is dual-track: use vxdb as a database, or as agent working
  memory.

## [0.3.3] - 2026-06-25

### Changed

- `__version__` now resolves lazily on first access via `importlib.metadata`,
  keeping `import vxdb` startup under 10 ms. The value still single-sources
  from package metadata, so it cannot drift from pyproject/Cargo.

## [0.3.2] - 2026-06-25

### Added

- **`vxdb-server` is now a pip-installable package.** The standalone HTTP server
  ships as a separate, optional wheel built from the same workspace (maturin
  "bin" bindings), so `pip install vxdb-server` puts the `vxdb-server` binary on
  your `PATH` — making the README's "Server Mode" section true for pip users for
  the first time. The core `vxdb` wheel is unchanged (still dependency-free,
  ~1.4 MB); the server wheel (~2.6 MB) is only installed by those who want it.
  Versions stay in lockstep via the shared workspace version.

### Changed

- `tests/test_server_client.py` now discovers the `vxdb-server` binary on `PATH`
  (i.e. an installed wheel) before falling back to the cargo target dir, so the
  suite validates the shipped artifact.
- README "Server Mode" documents `pip install vxdb-server` and notes the server
  is in-memory only.

## [0.3.1] - 2026-06-24

### Fixed

- `Collection.hybrid_query` positional argument order regressed in 0.3.0: the
  wrapper declared `hybrid_query(query, vector=...)` instead of the native
  `hybrid_query(vector, query, ...)`, so positional calls like
  `hybrid_query(vec, "text")` raised `TypeError`. Restored the native order
  (`query` is still required; `vector` is embedded from it when omitted) and
  added a positional-call regression test.

## [0.3.0] - 2026-06-24

### Added

- Automatic embedding: create a collection with an `embedding_function` and pass
  raw `documents` to `upsert` / text via `query_text=` (and `hybrid_query`) — the
  vectors are computed for you. The embedding function may be an
  `EmbeddingFunction` instance or any callable `list[str] -> list[list[float]]`,
  and the collection dimension is inferred from it when omitted. Implemented as a
  thin Python wrapper over the native engine — no new dependencies, and fully
  backward compatible (passing `vectors`/`vector` behaves exactly as before).

### Fixed

- `upsert` no longer panics on a zero-width (`(n, 0)`) NumPy array; it now raises
  a clean `ValueError`.

### Changed

- CI now installs NumPy and runs the full `tests/` suite (previously only
  `test_embedded.py` ran, and the NumPy buffer-ingest path was untested).
- Added direct unit tests for the SIMD distance kernels across a range of
  dimensions (the chunked path was only covered indirectly before).

## [0.2.1] - 2026-06-24

### Fixed

- `vxdb.__version__` now derives from installed package metadata via
  `importlib.metadata` instead of a hardcoded string. It previously reported
  `0.1.0` even on the `0.2.0` release; it can no longer drift from the package
  version.
- `EmbeddingFunction` is now exported from the top-level `vxdb` package
  (`from vxdb import EmbeddingFunction`). Its docstring also showed a
  non-existent `collection.upsert(..., embedding_fn=...)` call that raised
  `TypeError`; it now shows the correct workflow — call `embed()` yourself and
  pass the result as `vectors`.

## [0.2.0] - 2026-06-24

### Added

- Zero-copy NumPy ingest: `Collection.upsert(vectors=...)` now accepts a 2-D
  `float32` NumPy array (or any object exposing the Python buffer protocol —
  torch, jax, `array.array`) and reads its memory directly. NumPy is never
  imported or required, so the zero-dependency guarantee is unchanged. Roughly
  halves peak memory during ingest.

### Changed

- HNSW distance computation rewritten for auto-vectorization: the
  `DistanceMetric` trait object was replaced with a monomorphized `Metric`
  enum, and the L2/cosine/dot kernels use multiple accumulators so the compiler
  emits SIMD (NEON on arm64, SSE on x86-64). ~2x faster HNSW build and ~2x
  faster queries — no new dependencies, no `unsafe`.
- HNSW search reuses a version-stamped visited buffer instead of allocating a
  `HashSet` per layer, further reducing build time.
- Default `ef_search` raised from 50 to 150, materially improving recall on
  high-dimensional data in exchange for a small amount of query latency.

### Removed

- Dropped support for Python 3.9 and 3.10 (both end-of-life). vxdb now requires
  **Python 3.11+** and ships an `abi3-py311` wheel. This is what enables the
  buffer-protocol NumPy ingest, which the older limited ABI does not expose.

## [0.1.0] - 2026-04-07

### Added

- Rust core engine with HNSW and flat (exact) vector indexes
- Distance metrics: cosine, euclidean, dot product
- PyO3 Python bindings with zero-copy in-process execution
- Persistent storage: mmap vectors, SQLite metadata, write-ahead log (WAL)
- In-memory (ephemeral) mode for prototyping
- Metadata filtering with 10 operators ($eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $and, $or)
- Built-in BM25 keyword search index
- Hybrid search (vector + BM25) fused via Reciprocal Rank Fusion with tunable alpha
- Standalone HTTP server (Axum) with REST API
- Python HTTP client for remote server access
- Pluggable embedding interface (`EmbeddingFunction` base class)
- Dockerfile for server deployment (~145 MB Debian-based image)
- Jupyter notebook examples for OpenAI, Sentence Transformers, LangChain, Cohere, and hybrid search

### Supported Platforms

- macOS (arm64, x86_64)
- Linux (x86_64, aarch64)
- Windows (x86_64)
- Python 3.9 - 3.13
