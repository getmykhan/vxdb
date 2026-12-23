<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/getmykhan/vxdb/main/docs/logo/dark.svg">
    <img src="https://raw.githubusercontent.com/getmykhan/vxdb/main/docs/logo/light.svg" alt="vxdb" width="280">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/vxdb/"><img src="https://img.shields.io/pypi/v/vxdb" alt="PyPI"></a>
  <a href="https://pypi.org/project/vxdb-server/"><img src="https://img.shields.io/pypi/v/vxdb-server?label=vxdb-server" alt="PyPI: vxdb-server"></a>
  <a href="https://github.com/getmykhan/vxdb/actions/workflows/ci.yml"><img src="https://github.com/getmykhan/vxdb/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/vxdb/"><img src="https://img.shields.io/pypi/pyversions/vxdb" alt="Python"></a>
  <a href="https://github.com/getmykhan/vxdb/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License"></a>
</p>

<p align="center"><strong>Memory in the loop: an in-process vector database fast enough for your agent to consult on every step.</strong></p>

<p align="center">One Rust engine, two modes. Ephemeral agent working memory, or a persistent vector database. One <code>pip install</code> away.</p>

```bash
pip install vxdb
```

## Two modes

| [Ephemeral: agent working memory](#memory-in-the-loop)                                                 | [Persistent: vector database](#the-vector-database-persistent)                                    |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Working memory your agent reads and writes on every step. Create it at the start of a run, drop it at the end, or `save()` its facts for the next run. | Persistent collections: mmap + SQLite + WAL, four ways to search, optional HTTP server. |
| `scratch(embed)`, then `recall` in about 100 microseconds.                                | `Database(path=...)` and the data survives restarts.                                  |
| [Jump to working memory](#memory-in-the-loop)                                             | [Jump to the database](#the-vector-database-persistent)                                  |

```python
# Ephemeral mode: working memory for an agent run
from vxdb.agent import scratch

wm = scratch(embed)
wm.add("user prefers concise answers")
wm.recall("how should I answer?", k=3)
```

```python
# Persistent mode: a vector database on disk
import vxdb

db = vxdb.Database(path="./my_data")
docs = db.create_collection("docs", dimension=384)
docs.upsert(ids=["a"], vectors=[embed("hello")], documents=["hello"])
```

`embed()` is any function that turns text into vectors: OpenAI, Sentence Transformers, Cohere, or your own. See [Embedding Providers](#embedding-providers).

## Memory in the loop

A query returns in about 100 microseconds in-process, three orders of magnitude below a networked database. At that latency your agent can check memory before every action and write memory after every observation. `scratch()` creates a semantic scratchpad in memory with no setup; it lasts for the run and `close()` drops it. `save()` turns a run into facts on disk, and the next run reads them with `load()`; see [Persistent facts](#persistent-facts).

### Create a scratchpad

```python
from vxdb.agent import scratch

wm = scratch(embed)   # in-memory, scoped to this run
wm.add("checkout depends on tax-service", metadata={"hop": 1})

hits = wm.recall("what does checkout use for tax", k=3)
hits[0].text        # "checkout depends on tax-service"
hits[0].similarity  # higher is better

wm.close()          # drop it
```

`WorkingMemory` is also a context manager: `with scratch(embed) as wm:` closes on exit. Hits carry `.text`, `.similarity`, `.metadata`, and `.id`, with `similarity` normalized so higher is better (the raw `query` API returns distance). `len(wm)` counts stored items, and `add_many(texts)` batches writes through a single embedding call.

Pass `importance=` to rank an item above equally relevant ones and `ttl=` (seconds) to let it expire; see [Importance and TTL](#importance-and-ttl). `stats()` reports item count, adds, recalls, expired purges, and latency.

### Tool integration

Register `remember` and `recall` as tools; the model decides what to store. The `seen` check rejects near-duplicates:

```python
from agents import Agent, function_tool  # OpenAI Agents SDK; any tool-calling framework works
from vxdb.agent import scratch

wm = scratch(embed)  # ephemeral scratchpad for this run

@function_tool
def remember(fact: str, importance: float = 1.0, ttl_seconds: float | None = None) -> str:
    """Save one fact, preference, constraint, or piece of temporary state.

    Args:
        fact: The text to store.
        importance: 0.5 background, 1 note, 2 user decision or constraint, 3 hard rule.
        ttl_seconds: Only for temporary state, such as a running build. Omit for facts and rules.
    """
    if wm.seen(fact, threshold=0.9):  # loop guard: near-duplicates are rejected
        return "already known"
    wm.add(fact, importance=importance, ttl=ttl_seconds)
    return "stored"

@function_tool
def recall(query: str) -> list[str]:
    """Fetch the stored facts most relevant to the query."""
    return [hit.text for hit in wm.recall(query, k=5)]

agent = Agent(
    name="assistant",
    instructions=(
        "The moment the user states a durable fact, preference, or constraint, "
        "call remember() with it. Never store small talk. Call recall() before "
        "answering anything about earlier context."
    ),
    tools=[remember, recall],
)
```

Each `remember` call costs microseconds of store time on top of the embedding call.

### Importance and TTL

`importance` weights an item at recall: an item at 2.0 outranks an equally relevant item at 1.0. Use one scale across the agent:

| importance | for | example |
|---|---|---|
| 0.5 | background | "the repo uses tabs" |
| 1.0 (default) | notes and observations | "the test suite takes 40 s" |
| 2.0 | user decisions and constraints | "use Postgres, not SQLite" |
| 3.0 | hard rules | "never deploy on Fridays" |

Higher values let an item outrank more relevant ones, so stay within this range.

`ttl` (seconds) is for state that goes stale: a running build, a pending review, the file being edited. Set it to how long the state stays true. Facts, decisions, and rules get no `ttl`.

When the model writes memories, put the scale in the tool's argument descriptions, as in the `remember` tool above.

### Loop guards

Use `match` and `seen` to check whether a planned action is a near-duplicate of a stored one:

```python
plan = "re-run the failing test with verbose logging"

if wm.seen(plan, threshold=0.9):
    pick_another_action()

hit = wm.match(plan, threshold=0.85)  # the near-duplicate memory, or None
if hit:
    print(f"tried before: {hit.text} ({hit.similarity:.2f})")
```

`match` returns the closest stored item when its similarity clears the threshold; `seen` is the boolean version. `match` and `recall` also take a `where=` metadata filter using the same operators as collection queries.

### Timing

`timing_summary()` reports per-operation latency for the current run and breaks out embedder time from store time:

```python
wm.timing_summary()
# {"embed_us": {...}, "write_us": {...}, "query_us": {...}}
# each with count / p50_us / p99_us / mean_us / max_us
```

### Persistent facts

The scratchpad holds a run verbatim. When the run ends, `save(path, distill=...)` turns it into facts and merges them into a vxdb database at `path`. Every run saves to the same path, and the next run reads all saved facts with `load()`:

```python
from vxdb.agent import load, scratch

facts = load("./agent-memory", embed)  # facts from earlier runs; empty on the first run
wm = scratch(embed)                    # this run's scratchpad

facts.recall("which database does the project use?", k=3)
wm.add("user: use Postgres, not SQLite", importance=2.0)

wm.save("./agent-memory", distill=distill)  # merge this run's facts; returns their ids
```

`distill` is your function, the same pattern as `embed`, so vxdb makes no model call. It receives the run's items as dicts with `id`, `text`, `metadata` and `importance`. Items with auto ids come in add order; custom ids sort by length, then text. It returns the facts to keep: strings, or dicts with `text` and optional `metadata`, `importance`, `source` and `replaces`. `source` records where a fact came from, and `replaces` takes the id of a saved fact that this one supersedes. Without `distill`, `save()` keeps every item as it is.

```python
def distill(items):
    notes = "\n".join(f"- {it['text']}" for it in items)
    reply = llm(f"List the durable facts in these notes, one per line:\n{notes}")  # your model
    return [line.removeprefix("- ") for line in reply.splitlines() if line.strip()]
```

`save()` follows these rules:

- Every save to a path writes to the same collection, so facts from all runs end up in one place. Fact ids carry the save's session number (`s1-0`, `s2-3`) and never collide.
- It skips a fact whose exact text is already saved and returns that fact's id. A fact that a newer fact `replaces` doesn't count, in the same run or a later one, so the agent can return to an earlier answer. `save()` never deletes or rewrites a saved fact.
- It keeps a `replaces` link when it names a saved fact or an item saved in the same call, and drops one that names an item it leaves out.
- It leaves out items added with a `ttl`, since those mark run state.
- It raises `ValueError` when your embedder's dimension or the scratchpad's metric differs from the saved facts, before it calls `distill`.
- It reads the scratchpad with one query, which lists every item on the default flat index. An HNSW scratchpad of a few thousand items can't list them all, so `save()` raises `RuntimeError` and writes nothing.
- Two processes can save to one path at the same time. They take turns on a lock file, and neither loses a fact (tested on Linux; the Windows lock path is untested). `save()` holds the lock while your embedder runs for the new facts, so a hung embedder blocks other saves to that path.

`save()` and `load()` take a str or a `pathlib.Path`. `load()` returns a read-only `WorkingMemory`: `recall`, `match`, `seen` and `stats` work as on a scratchpad, and `add` and `save` raise. It reads the facts saved when you call it, so call `load()` again to see a later save. The scratchpad stays in memory until you call `save()`, and `load()` on a path with no saved facts writes nothing.

The [agent working memory notebook](examples/agent_working_memory.ipynb) runs the full loop and a with/without A/B where a bounded-window agent fails without memory and succeeds with it.

## The vector database (persistent)

Pass a `path` and the same engine persists everything to disk:

```python
import vxdb

db = vxdb.Database(path="./my_data")  # data survives restarts
collection = db.create_collection("docs", dimension=384, metric="cosine")

collection.upsert(
    ids=["a", "b", "c"],
    vectors=[[0.1, 0.2, ...], [0.3, 0.4, ...], [0.5, 0.6, ...]],
    metadata=[{"type": "article"}, {"type": "blog"}, {"type": "article"}],
    documents=["intro to ML", "my favorite recipes", "deep learning guide"],
)
```

No Docker. No config files. No cloud account. Drop the `path` argument for an in-memory database.

### Search

```python
# 1. Vector similarity
results = collection.query(vector=[0.1, 0.2, ...], top_k=5)

# Trade recall for latency on HNSW: raise ef_search for more accurate results,
# lower it for faster ones. Defaults to the index setting when omitted.
results = collection.query(vector=[0.1, ...], top_k=5, ef_search=200)

# 2. Filtered (metadata constraints)
results = collection.query(
    vector=[0.1, ...], top_k=5,
    filter={"type": {"$eq": "article"}}
)

# 3. Hybrid (vector + keyword, the sweet spot)
results = collection.hybrid_query(
    vector=[0.1, ...],
    query="machine learning",
    top_k=5,
    alpha=0.5,  # 0=keyword only, 1=vector only
)

# 4. Keyword only (BM25)
results = collection.keyword_search(query="machine learning", top_k=5)
```

Every result returns `{"id", "score", "metadata", "document"}`. `query()` hits also carry `distance`, the same number as `score`: 0 means identical and lower is closer. Keyword and hybrid scores rank higher-is-better, so their hits have no `distance`.

### The persistence stack

`path=` turns on three layers: vectors in a memory-mapped file, metadata and documents in SQLite, and a write-ahead log that replays on open for crash recovery. HNSW collections also keep a copy of their graph in `index.vxs`, so open loads the graph instead of rebuilding it from the stored vectors. That file is a cache: open checks it against the stored rows, patches in what changed since it was written, and rebuilds when it is missing, stale or from another store. On ARM chips, cosine HNSW walks the graph on a 1-byte copy of each vector and scores the final candidates on the full vectors, so the scores you get back are exact. The entire hot path (distance computation, HNSW traversal, BM25 scoring, mmap I/O) is pure Rust, called from Python via PyO3 with no serialization and no subprocess. Search releases the GIL, so concurrent queries run in parallel across cores.

### Closing

```python
with vxdb.Database(path="./my_data") as db:
    docs = db.get_collection("docs")
    docs.upsert(ids=["d"], vectors=[[0.7, 0.8, ...]])
# closed: each HNSW graph is saved, and the next open loads it
```

`db.close()` does the same without `with`. vxdb also closes every open database when the interpreter exits, so a script that never calls `close()` still saves its graphs. Calls after close raise an error. A process killed before close loses no data. The next open starts from the last saved graph and adds the rows written since, or rebuilds the graph from the stored vectors when too much changed.

### Attaching an embedder

Attach an `embedding_function` to a collection and pass `documents` to `upsert` and `query_text` to `query`:

```python
from vxdb import Database, EmbeddingFunction

class MyEmbedder(EmbeddingFunction):
    def embed(self, texts: list[str]) -> list[list[float]]:
        return your_model.encode(texts)

db = Database()
docs = db.create_collection("docs", embedding_function=MyEmbedder())  # dimension inferred

docs.upsert(ids=["a", "b"], documents=["how to train a model", "best pasta recipe"])
docs.query(query_text="machine learning", top_k=5)
```

The `embedding_function` can be an `EmbeddingFunction` subclass or any callable `list[str] -> list[list[float]]`. Passing `vectors`/`vector` still works and bypasses embedding; vxdb does not require or import your model library.

### HTTP server

The server exposes the same engine over HTTP to multiple clients.

The server ships as a **separate, optional package**: `pip install vxdb-server` adds the `vxdb-server` binary without touching the core `vxdb` wheel.

```bash
# Install the standalone server (separate package, no extra deps)
pip install vxdb-server

# Start it
vxdb-server --host 0.0.0.0 --port 8080
```

The Python `Client` lives in the core package and uses only the Python standard library, so `pip install vxdb` is all it needs. `pip install 'vxdb[server]'` still works and installs the same thing.

By default the server keeps collections in memory, and a restart starts empty. Pass `--path` (or set `VXDB_PATH`) to store them in the same files `vxdb.Database(path=...)` uses:

```bash
vxdb-server --path ./my_data
```

On SIGTERM or Ctrl-C the server finishes the requests in flight, then closes the store the way `db.close()` does and saves its indexes. At 100,000 rows (768-d, HNSW, with documents), a restarted server answers its first query 11 ms after launch, or 58 ms with a cold page cache. An in-memory server needs 44 s to get the same rows back over HTTP. A server process that crashes or gets `kill -9` loses no write it acknowledged: the next start replays what changed since the last save.

Embedded processes can open the same directory while the server runs. A process sees rows another process wrote once it reopens the store, and for the server that means a restart.

**Python client:**

```python
from vxdb import Client

client = Client("http://localhost:8080")
coll = client.create_collection("docs", dimension=384)
coll.upsert(ids=["a"], vectors=[[0.1, ...]], documents=["hello world"])
results = coll.hybrid_query(vector=[0.1, ...], query="hello", top_k=5)
```

**cURL:**

```bash
# Create collection
curl -X POST localhost:8080/collections \
  -H "Content-Type: application/json" \
  -d '{"name": "docs", "dimension": 384}'

# Upsert
curl -X POST localhost:8080/collections/docs/upsert \
  -H "Content-Type: application/json" \
  -d '{"ids": ["a"], "vectors": [[0.1, 0.2]], "documents": ["hello world"]}'

# Query
curl -X POST localhost:8080/collections/docs/query \
  -H "Content-Type: application/json" \
  -d '{"vector": [0.1, 0.2], "top_k": 5}'
```

**Docker:**

```bash
docker build -t vxdb .
docker run -p 8080:8080 vxdb    # 115 MB Debian-based image (arm64, uncompressed), in-memory
docker run -p 8080:8080 -v vxdb-data:/data -e VXDB_PATH=/data vxdb    # keeps data in a volume
```

## Architecture

![vxdb architecture](docs/vxdb-architecture.png)

## Installation

```bash
pip install vxdb
```

One native wheel **under 2 MB** with **zero Python dependencies**: no numpy, no scipy, no protobuf, no grpcio version conflicts. Starts in **under 10 ms**. Works on **macOS, Linux, Windows**, Python 3.11+.

No infrastructure, no network calls at query time. vxdb runs on a laptop, a CI runner, a Raspberry Pi, an AWS Lambda, or an air-gapped server.

For the HTTP client (talking to a remote vxdb server):

```bash
pip install 'vxdb[server]'
```

## Embedding Providers

vxdb stores **pre-computed vectors**: bring any embedding model. Pass the same function to `scratch(embed)` or call it yourself before `upsert`. Step-by-step notebooks for each provider:

| Provider                     | Install                             | API Key?   | Notebook                                                                     |
| ---------------------------- | ----------------------------------- | ---------- | ---------------------------------------------------------------------------- |
| **OpenAI**                   | `pip install openai`                | Yes        | [examples/openai_embeddings.ipynb](examples/openai_embeddings.ipynb)         |
| **Sentence Transformers**    | `pip install sentence-transformers` | No (local) | [examples/sentence_transformers.ipynb](examples/sentence_transformers.ipynb) |
| **LangChain** (any provider) | `pip install langchain-openai`      | Depends    | [examples/langchain_integration.ipynb](examples/langchain_integration.ipynb) |
| **Cohere**                   | `pip install cohere`                | Yes        | [examples/cohere_embeddings.ipynb](examples/cohere_embeddings.ipynb)         |
| **Ollama** (local LLMs)      | `pip install ollama`                | No (local) | n/a                                                                          |

To skip the manual embedding step, [attach an embedder to a collection](#attaching-an-embedder).

## Hybrid Search

`hybrid_query` fuses vector search and keyword search in a single call. vxdb computes BM25 from the documents you already upserted: you run no separate sparse encoder and pass no pre-computed sparse vectors.

**How it works:**

1. **You upsert with documents.** vxdb tokenizes the raw text into a built-in BM25 index alongside your vectors.
2. **At query time,** vector search and BM25 run in parallel, then Reciprocal Rank Fusion merges both ranked lists.
3. **You control the blend:** `alpha=1.0` (pure vector) → `alpha=0.5` (balanced) → `alpha=0.0` (pure keyword).

**When to use it:** Specific product names, error codes, proper nouns: anything where exact terms matter alongside semantic meaning. See [examples/hybrid_search.ipynb](examples/hybrid_search.ipynb) for side-by-side comparisons.

```python
results = collection.hybrid_query(
    vector=embed("lightweight laptop for students"),
    query="MacBook Air M4",
    top_k=5,
    alpha=0.5,
)
```

## How vxdb compares

|                                        | vxdb                         | Zvec (Alibaba)               | ChromaDB                     | Qdrant                       | Pinecone                     | Milvus                       | Weaviate                     |
| -------------------------------------- | ---------------------------- | ---------------------------- | ---------------------------- | ---------------------------- | ---------------------------- | ---------------------------- | ---------------------------- |
| **Language**                           | Rust                         | C++ (Proxima)                | Rust core, Python client     | Rust                         | Closed source                | Go/C++; Milvus Lite 3 is Python | Go                           |
| **Embedded mode**                      | PyO3, in-process             | In-process (alpha)           | In-process                   | Qdrant Edge, in-process (beta); client local mode is pure Python | No                           | Milvus Lite 3, pure Python, in-process | Experimental: downloads the server and runs it as a subprocess |
| **Server mode**                        | Yes; in memory, or on disk with `--path` | No                           | Yes (single node)            | Yes                          | Managed cloud only           | Yes                          | Yes                          |
| **`pip install` just works**           | Yes                          | Yes                          | Yes                          | Yes (Edge, client)           | Client only                  | Yes (`pymilvus` + `milvus-lite`) | Client yes; embedded on Linux and macOS only |
| **Python dependencies** ↓              | **0**, HTTP client included  | 1 (numpy)                    | 83                           | Edge **0**, client 19        | Client 12                    | 19                           | Client 20                    |
| **Wheel size** ↓                       | **1.5-1.8 MB**               | 11.7-20.1 MB                 | 21.7-23.5 MB                 | Edge 11.4-14.1 MB            | Client 3.0-3.6 MB            | 0.7 MB pure Python, pulls faiss-cpu and pyarrow | Client 0.7 MB; embedded downloads a 70-146 MB server |
| **Startup, embedded** ↓                | 9.2 ms                       | 78 ms                        | 310 ms                       | Edge **9.0 ms**              | N/A                          | Lite 779 ms                  | Not measured                 |
| **Startup, server** ↓                  | **0.11 s**                   | N/A                          | 0.13 s                       | 0.14 s                       | N/A                          | 0.90 s                       | 2.29 s                       |
| **Hybrid search**                      | BM25 + RRF, weighted by `alpha` | BM25 + RRF or weighted       | Chroma Cloud only            | RRF, DBSF                    | Sparse-dense query; RRF client-side | RRF, weighted                | BM25 + relative-score or ranked fusion |
| **BM25 without external encoder**      | Yes                          | Yes (native FTS)             | No (client-side BM25 function) | Yes (server-side, 1.15.2+)   | Yes (full-text search, GA 2026-09) | Yes (BM25 function, 2.5+)    | Yes                          |
| **Sparse vectors**                     | No                           | Yes                          | Chroma Cloud only            | Yes                          | Yes                          | Yes                          | No                           |
| **Multi-vector queries**               | No                           | Named vectors, fused         | No                           | Named vectors; MaxSim (ColBERT) | No                           | Up to 10 vector fields; MaxSim | Named vectors; MaxSim (ColBERT) |
| **Metadata filtering**                 | 10 operators, applied after the search | SQL-like expressions         | Metadata and document filters | Nested, geo, range, full-text | 12 operators                 | Boolean expressions, JSON, arrays | Comparison, Like, geo, null, contains |
| **Persistence**                        | mmap vectors, SQLite, WAL, saved HNSW graph and BM25 index, change log | Segments (Arrow/Parquet, RocksDB) | SQLite + HNSW files          | Gridstore + mmap             | Managed object storage       | Object storage + etcd        | LSM store + HNSW commit log  |
| **Crash recovery**                     | WAL                          | WAL                          | WAL                          | WAL                          | Request log                  | WAL                          | WAL                          |
| **Quantization**                       | No: float32 in memory and on disk. On ARM, HNSW cosine walks 1-byte copies, then rescores on floats | FP16, INT8, INT4, PQ, RaBitQ | No                           | Scalar, product, binary, TurboQuant | Not exposed                  | SQ8, PQ, PRQ, RaBitQ, binary | PQ, BQ, SQ, RQ               |
| **Docker image, arm64 uncompressed** ↓ | **115 MB**, build from repo  | N/A (no server)              | 648 MB                       | 208 MB                       | None (Pinecone Local ended Oct 2026) | 1.88 GB                      | 193 MB                       |
| **Runs offline**                       | Yes                          | Yes                          | Yes                          | Yes                          | No                           | Yes                          | Yes                          |
| **License**                            | Apache 2.0                   | Apache 2.0                   | Apache 2.0                   | Apache 2.0                   | Proprietary                  | Apache 2.0                   | BSD-3, except enterprise features in `wl/` |

Checked on December 9, 2026 against vxdb 0.6.10, Zvec 0.9.0, Chroma 1.5.9, Qdrant 1.20.3 (Edge 0.9.0, client 1.20.0), Milvus 3.0.7 (Lite 3.2.2), Weaviate 1.41.2 (client 4.25.1) and Pinecone's documentation. Dependency counts are transitive, from a fresh Python 3.12 environment. Wheel sizes run from the smallest to the largest platform wheel on PyPI.

Startup times and image sizes come from Docker on the same M4 Mac mini as the benchmarks, linux/arm64. Embedded startup is a fresh Python process that imports the package, opens a store on disk and creates an empty 768-d collection, median of 15. Runs this short vary by a few milliseconds, so vxdb and Qdrant Edge tie. Server startup runs from `docker run` to the first 200 from the list-collections endpoint, median of 5, and `docker run` alone takes about 105 ms of it. Weaviate came up in 0.3 s on 2 of 5 starts and in 2.3 s on the other 3. Compressed, the images are 34 MB (vxdb), 72 MB (Qdrant), 91 MB (Weaviate), 165 MB (Chroma) and 970 MB (Milvus).

### Benchmarks

Each engine ran alone in a Docker container on an M4 Mac mini in December 2026. The data is arXiv title embeddings (InstructorXL, 768-d, cosine) at 10,000 and 100,000 vectors. One thread sent 1,000 held-out queries in a loop, each asking for the top 100. Numbers are medians of 3 runs (6 for vxdb HNSW at 10k), and bold marks the best in each column.

**Exact search** is vxdb's default. Every engine here returns the true top 100:

| Engine                            | QPS, 10k ↑ | QPS, 100k ↑ | p99 ms, 100k ↓ | Insert vec/s, 100k ↑ | Reopen s, 100k ↓ |
| --------------------------------- | ---------- | ----------- | -------------- | -------------------- | ---------------- |
| vxdb 0.6.12                       | **1,864**  | **203**     | **8.65**       | 219,539              | **0.013**        |
| Qdrant Edge 0.9.0 (beta)          | 1,493      | 172         | 9.33           | 43,788               | 0.122            |
| zvec 0.9.0                        | 1,045      | 84          | 17.09          | 41,325               | 0.019            |
| LanceDB 0.42.1 (no index)         | 213        | 29          | 49.71          | **268,781**          | 0.036            |
| sqlite-vec 0.1.9                  | 104        | 10          | 132.47         | 17,719               | 0.092            |

At 100k, a LanceDB query used 7 cores. The others used one.

**Install size**, in a fresh Python 3.12 environment on linux/arm64:

| Package               | Python dependencies ↓ | Installed, with dependencies ↓ |
| --------------------- | --------------------- | ------------------------------ |
| sqlite-vec 0.1.9      | **0**                 | **0.2 MB**                     |
| vxdb 0.6.12           | **0**                 | 3.6 MB                         |
| qdrant-edge-py 0.9.0  | **0**                 | 33 MB                          |
| zvec 0.9.0            | 1                     | 94 MB                          |
| chromadb 1.5.9        | 83                    | 356 MB                         |
| lancedb 0.42.1        | 15                    | 415 MB                         |

**HNSW (approximate)**, with m=16, ef_construction=200 and ef_search=150 unless noted. Higher ef_search finds more true matches and takes longer per query:

| Engine                            | Recall@100, 10k ↑ | QPS, 10k ↑ | Recall@100, 100k ↑ | QPS, 100k ↑ | Insert vec/s, 100k ↑ | Reopen s, 100k ↓ |
| --------------------------------- | ----------------- | ---------- | ------------------ | ----------- | -------------------- | ---------------- |
| vxdb 0.6.12                       | 0.978             | **7,019**  | 0.941              | **4,018**   | **5,421**            | **0.006**        |
| vxdb 0.6.12, ef_search=200        | **0.989**         | 5,727      | **0.961**          | 3,251       | **5,421**            | **0.006**        |
| zvec 0.9.0                        | 0.985             | 2,491      | 0.955              | 1,444       | 3,753                | 0.007            |
| Qdrant Edge 0.9.0 (beta)          | 0.984             | 1,984      | 0.956              | 1,002       | 3,500                | 0.096            |
| Chroma 1.5.9                      | 0.978             | 697        | 0.942              | 538         | 2,234                | 0.079            |

At ef_search=150, vxdb answers faster than the other databases and finds fewer of the true top 100. Raise ef_search to 200 and it finds more of them than any of the others. There it runs 2.3x as fast as zvec at 10k and 2.25x at 100k, and ahead of Qdrant Edge and Chroma at both sizes. vxdb builds its graph on one thread and still inserts fastest here. From 0.6.12, vxdb picks each node's links with the diversity heuristic hnswlib uses, which raised recall at ef_search=150 from 0.913 to 0.941 at 100k. These runs are on ARM, where vxdb walks the graph on 1-byte copies of the vectors. On x86 it compares full floats, as in 0.6.7.

turbovec 1.1.2 stores 4-bit codes instead of full vectors. It reached 5,193 QPS at 0.961 recall at 10k, and 2,801 QPS at 0.958 at 100k using 3.7 cores per query.

vxdb 0.6.12 ran on December 17 next to zvec 0.9.0, whose QPS matched its December 10 run within 3%. The vxdb rows come from a wheel built the way CI builds the one on PyPI. zvec 0.9.0 first ran on December 10 next to zvec 0.8.1, which matched its December 8 run within 2%. The rest ran on December 7.

## API Reference

### Agent working memory

```python
from vxdb.agent import load, scratch

wm = scratch(embed)  # embed: EmbeddingFunction or callable list[str] -> list[list[float]]

wm.add(text, metadata=None, *, id=None, importance=1.0, ttl=None)  # embed + store one item; returns its id
wm.add_many(texts, metadatas=None, *, ids=None, importances=None, ttl=None)  # batch add; one embedding call
wm.recall(query, k=5, *, where=None)              # top-k by similarity weighted by importance
wm.match(text, threshold=0.85, *, where=None)     # closest hit above threshold, or None
wm.seen(text, threshold=0.85)                     # True if match() finds one
wm.timing_summary()                               # live latency: embed vs store, p50/p99
wm.stats()                                        # items, adds, recalls, expired_purged, timing
len(wm)                                           # items currently stored
wm.save(path, *, distill=None)                    # merge this run's facts into path; one fact id per fact
wm.close()                                        # drop the scratchpad (idempotent)

facts = load(path, embed)                         # read-only WorkingMemory over the facts saved at path
```

`WorkingMemory` is a context manager: `with scratch(embed) as wm:` closes on exit. Recall hits expose `.text`, `.similarity` (higher is better), `.score` (similarity weighted by importance, the ranking key), `.importance`, `.metadata`, and `.id`, and are plain dicts underneath, so they serialize to JSON as-is. `where=` takes the same filter operators as `collection.query`. `distill(items)` gets dicts with `id`, `text`, `metadata` and `importance` and returns strings or dicts with `text` and optional `metadata`, `importance`, `source` and `replaces`; see [Persistent facts](#persistent-facts).

### Python (Embedded)

```python
# Database
db = vxdb.Database()                  # in-memory (ephemeral)
db = vxdb.Database(path="./my_data")  # persistent (data survives restarts)
db.create_collection(name, dimension, metric="cosine", index="flat")
db.get_collection(name)
db.list_collections()
db.delete_collection(name)
db.close()                            # save HNSW graphs; with-blocks and interpreter exit call it

# Collection
collection.upsert(ids, vectors, metadata=None, documents=None)
collection.query(vector, top_k=10, filter=None, ef_search=None)
collection.hybrid_query(vector, query, top_k=10, alpha=0.5)
collection.keyword_search(query, top_k=10)
collection.delete(ids)
collection.count()
```

`vectors` accepts a `list[list[float]]` or a 2-D `float32` NumPy array. vxdb reads NumPy arrays zero-copy via the buffer protocol and does not import or require NumPy.

### REST API

| Method   | Endpoint                      | Description                           |
| -------- | ----------------------------- | ------------------------------------- |
| `POST`   | `/collections`                | Create collection                     |
| `GET`    | `/collections`                | List collections                      |
| `DELETE` | `/collections/{name}`         | Delete collection                     |
| `POST`   | `/collections/{name}/upsert`  | Upsert vectors (+ optional documents) |
| `POST`   | `/collections/{name}/query`   | Vector search (+ optional filter)     |
| `POST`   | `/collections/{name}/hybrid`  | Hybrid vector + keyword search        |
| `POST`   | `/collections/{name}/keyword` | BM25 keyword search                   |
| `POST`   | `/collections/{name}/delete`  | Delete vectors by ID                  |
| `GET`    | `/collections/{name}/count`   | Count vectors                         |

### Parameters

| Parameter | Values                                                          | Default    |
| --------- | --------------------------------------------------------------- | ---------- |
| `metric`  | `"cosine"`, `"euclidean"`, `"dot"`                              | `"cosine"` |
| `index`   | `"flat"` (exact), `"hnsw"` (approximate)                        | `"flat"`   |
| `filter`  | `$eq` `$ne` `$gt` `$gte` `$lt` `$lte` `$in` `$nin` `$and` `$or` | none       |
| `alpha`   | `0.0` (keyword) to `1.0` (vector)                               | `0.5`      |
| `ef_search` | HNSW candidates explored per query; higher lifts recall, costs latency | `150` (index default) |

## Examples

Interactive Jupyter notebooks with step-by-step walkthroughs:

| Notebook                                                            | What you'll build                          |
| ------------------------------------------------------------------- | ------------------------------------------ |
| [agent_working_memory.ipynb](examples/agent_working_memory.ipynb)   | An agent with memory in the loop, plus a with/without A/B |
| [quickstart.ipynb](examples/quickstart.ipynb)                       | Every feature in 5 min (no API keys)       |
| [openai_embeddings.ipynb](examples/openai_embeddings.ipynb)         | Semantic search with OpenAI embeddings     |
| [sentence_transformers.ipynb](examples/sentence_transformers.ipynb) | Free, local embeddings (no API key)        |
| [langchain_integration.ipynb](examples/langchain_integration.ipynb) | LangChain + RAG pipeline                   |
| [cohere_embeddings.ipynb](examples/cohere_embeddings.ipynb)         | Multilingual search with Cohere            |
| [hybrid_search.ipynb](examples/hybrid_search.ipynb)                 | Deep dive: vector vs keyword vs hybrid     |

## Development

```bash
git clone https://github.com/getmykhan/vxdb.git && cd vxdb

# Rust
cargo build --all
cargo test --all        # 120+ tests

# Python
uv venv .venv && source .venv/bin/activate
uv pip install maturin pytest httpx
maturin develop
PYTHONPATH=python pytest tests/ -v
```

The codebase is a Cargo workspace:

```
vxdb/
├── crates/
│   ├── vxdb-core/       # Engine: indexes, distance, storage, hybrid search
│   ├── vxdb-python/     # PyO3 bindings
│   └── vxdb-server/     # Axum REST API server
├── python/vxdb/         # Python package (agent memory, client SDK, embedding interface)
├── examples/             # Jupyter notebooks
└── tests/                # Python integration tests
```

## Roadmap

- ~~Persistent collections (mmap + SQLite + WAL)~~ **Done**
- ~~SIMD-accelerated distance computation~~ **Done** (v0.5.1: NEON on arm64, AVX2 on x86_64)
- Quantization (int8/binary) for reduced memory
- GPU acceleration (CUDA/Metal)
- ~~HNSW graph serialization (fast restart for large indexes)~~ **Done** (v0.6.6: `index.vxs`, a 100k collection reopens in 0.07 s instead of 64 s)
- Streaming upsert for large datasets
- Sparse vector support
- gRPC API
- Official LangChain `VectorStore` integration
- Kubernetes Helm chart
- Benchmarks suite vs Qdrant, ChromaDB, Zvec

## License

Apache 2.0
