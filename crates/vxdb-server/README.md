# vxdb-server

The standalone HTTP server for [**vxdb**](https://github.com/getmykhan/vxdb) — the
same Rust engine that powers vxdb's embedded mode, exposed over a REST API.

```bash
pip install vxdb-server
vxdb-server --host 0.0.0.0 --port 8080
```

This package ships only the compiled `vxdb-server` binary. To talk to it from
Python, install the core library and use its HTTP client:

```bash
pip install vxdb   # core engine + the HTTP client, no dependencies
```

```python
from vxdb import Client

client = Client("http://localhost:8080")
coll = client.create_collection("docs", dimension=384)
coll.upsert(ids=["a"], vectors=[[0.1, 0.2, ...]], documents=["hello world"])
results = coll.query(vector=[0.1, 0.2, ...], top_k=5)
```

## Configuration

| Flag / env | Default | Description |
| --- | --- | --- |
| `--host` / `VXDB_HOST` | `0.0.0.0` | Bind address |
| `--port` / `VXDB_PORT` | `8080` | Bind port |
| `--path` / `VXDB_PATH` | none (in-memory) | Keep collections in this directory |

Without `--path` the server keeps everything in memory and a restart starts
empty. With it, the server stores collections in the same files as
`vxdb.Database(path=...)`. On SIGTERM or Ctrl-C it finishes the requests in
flight and saves its indexes, so the next start opens them instead of
rebuilding. A server process that crashes or gets `kill -9` loses no write it
acknowledged: the next start replays what changed since the last save.

See the [main vxdb README](https://github.com/getmykhan/vxdb#server-mode) for the
full REST API and `curl` examples.

Licensed under Apache-2.0.
