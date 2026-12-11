"""HTTP client for vxdb server mode. Standard library only."""

from __future__ import annotations

import json
import os
from collections import deque
from functools import cache
from typing import Any

_TIMEOUT = 30.0  # seconds, for connecting and for each read


class VexClientError(Exception):
    """Raised when the server returns an error."""

    pass


class RemoteCollection:
    """Proxy for a collection on a remote vxdb server."""

    def __init__(self, client: Client, name: str):
        self._client = client
        self.name = name

    def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        metadata: list[dict[str, Any]] | None = None,
        documents: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"ids": ids, "vectors": vectors}
        if metadata is not None:
            payload["metadata"] = metadata
        if documents is not None:
            payload["documents"] = documents
        return self._client._post(f"/collections/{self.name}/upsert", payload, repeatable=True)

    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"vector": vector, "top_k": top_k}
        if filter is not None:
            payload["filter"] = filter
        resp = self._client._post(f"/collections/{self.name}/query", payload, repeatable=True)
        return resp["results"]

    def hybrid_query(
        self,
        vector: list[float],
        query: str,
        top_k: int = 10,
        alpha: float = 0.5,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "vector": vector,
            "query": query,
            "top_k": top_k,
            "alpha": alpha,
        }
        resp = self._client._post(f"/collections/{self.name}/hybrid", payload, repeatable=True)
        return resp["results"]

    def keyword_search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"query": query, "top_k": top_k}
        resp = self._client._post(f"/collections/{self.name}/keyword", payload, repeatable=True)
        return resp["results"]

    def delete(self, ids: list[str]) -> list[bool]:
        resp = self._client._post(f"/collections/{self.name}/delete", {"ids": ids})
        return resp["deleted"]

    def count(self) -> int:
        resp = self._client._get(f"/collections/{self.name}/count")
        return resp["count"]

    def __repr__(self) -> str:
        return f"RemoteCollection(name='{self.name}')"


class Client:
    """HTTP client for a remote vxdb server.

    Example::

        client = Client("http://localhost:8080")
        coll = client.create_collection("docs", dimension=384)
        coll.upsert(ids=["a"], vectors=[[0.1, ...]])
        results = coll.query(vector=[0.1, ...], top_k=5)
    """

    def __init__(self, base_url: str = "http://localhost:8080"):
        from urllib.parse import urlsplit

        self._base_url = base_url.rstrip("/")
        url = urlsplit(self._base_url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError(f"base_url must be an http:// or https:// URL, got {base_url!r}")
        https = url.scheme == "https"
        self._host, self._port, self._prefix = url.hostname, url.port, url.path
        self._headers = {"Content-Type": "application/json"}
        if url.username or url.password:
            self._headers["Authorization"] = _basic_auth(url)
        # Where to open sockets, and whether to speak TLS there.
        self._tls, self._connect_to, self._tunnel = https, (self._host, self._port), None
        proxy = _proxy_for(url.scheme, self._host, self._port)
        if proxy:
            p = urlsplit(proxy if "://" in proxy else "http://" + proxy)
            # ponytail: https:// proxies for https URLs (TLS inside TLS) and socks proxies are
            # refused; httpx took both (socks with its socksio extra).
            if p.scheme not in ("http", "https") or not p.hostname or (https and p.scheme == "https"):
                raise ValueError(f"unsupported proxy {proxy!r} for {url.scheme}:// URLs")
            auth = {"Proxy-Authorization": _basic_auth(p)} if p.username or p.password else {}
            self._tls, self._connect_to = https or p.scheme == "https", (p.hostname, p.port)
            if https:  # tunnel through the proxy with CONNECT, then TLS to the server
                self._tunnel = (self._host, self._port, auth)
            else:  # the proxy forwards requests that carry the absolute URL
                self._prefix = f"http://{url.netloc.rpartition('@')[2]}{url.path}"
                self._headers.update(auth)
        self._timeout = _TIMEOUT
        self._idle: deque = deque()  # kept-alive connections; a thread takes one per request
        self._closed = False

    def _request(self, method: str, path: str, payload: Any = None, repeatable: bool = False) -> tuple[int, bytes]:
        # Imported here, not at module top: http.client loads ssl and email, which
        # must not tax `import vxdb` for embedded-only users.
        import http.client
        from urllib.parse import quote

        if self._closed:
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        body = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        target = self._prefix + quote(path, safe="/:@!$&'()*+,;=")
        while True:
            try:
                conn, reused = self._idle.pop(), True
            except IndexError:
                cls = http.client.HTTPSConnection if self._tls else http.client.HTTPConnection
                conn, reused = cls(*self._connect_to, timeout=self._timeout), False
                if self._tunnel:
                    conn.set_tunnel(*self._tunnel)
            if reused and conn.sock is not None and _readable(conn.sock):
                conn.close()  # the server closed it while idle, as httpcore checks
                continue
            connecting = conn.sock is None
            try:
                if connecting:
                    conn.connect()
                    connecting = False
                conn.request(method, target, body, self._headers)
                resp = conn.getresponse()
                data = resp.read()
            except (OSError, http.client.HTTPException) as exc:
                conn.close()
                if reused and repeatable and isinstance(exc, ConnectionError):
                    # The server closed a kept-alive connection as the request went out. Resend
                    # only what is safe to apply twice; a delete or create may have landed.
                    continue
                err = _transport_error(exc, connecting)
                if err is exc:
                    raise
                raise err from exc
            if self._closed:
                conn.close()
            else:
                self._idle.append(conn)
            break
        if resp.status >= 400:
            text = data.decode("utf-8", "replace")
            try:
                detail = json.loads(data).get("error", text)
            except Exception:
                detail = text
            raise VexClientError(f"{resp.status}: {detail}")
        return resp.status, data

    def _post(self, path: str, payload: Any, repeatable: bool = False) -> Any:
        status, data = self._request("POST", path, payload, repeatable)
        return {} if status == 204 else json.loads(data)

    def _get(self, path: str) -> Any:
        return json.loads(self._request("GET", path, repeatable=True)[1])

    def _delete(self, path: str) -> None:
        self._request("DELETE", path)

    def create_collection(
        self,
        name: str,
        dimension: int,
        metric: str = "cosine",
        index: str = "flat",
    ) -> RemoteCollection:
        self._post(
            "/collections",
            {
                "name": name,
                "dimension": dimension,
                "metric": metric,
                "index": index,
            },
        )
        return RemoteCollection(self, name)

    def get_collection(self, name: str) -> RemoteCollection:
        return RemoteCollection(self, name)

    def list_collections(self) -> list[str]:
        resp = self._get("/collections")
        return resp["collections"]

    def delete_collection(self, name: str) -> None:
        self._delete(f"/collections/{name}")

    def close(self) -> None:
        self._closed = True
        while True:
            try:
                conn = self._idle.pop()
            except IndexError:
                return
            conn.close()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Client(base_url='{self._base_url}')"


def _basic_auth(url: Any) -> str:
    from base64 import b64encode
    from urllib.parse import unquote

    userpass = f"{unquote(url.username or '')}:{unquote(url.password or '')}"
    return "Basic " + b64encode(userpass.encode()).decode()


def _env(name: str) -> str | None:
    """A proxy variable, lowercase first, as urllib and httpx read them."""
    value = os.environ.get(name)
    if value is None and not (name == "http_proxy" and "REQUEST_METHOD" in os.environ):
        value = os.environ.get(name.upper())  # skipped for CGI, where HTTP_PROXY comes from a request header
    return value or None


def _proxy_for(scheme: str, host: str, port: int | None) -> str | None:
    """The proxy URL httpx would pick for this server from HTTP(S)_PROXY, ALL_PROXY and NO_PROXY."""
    proxy = _env(f"{scheme}_proxy") or _env("all_proxy")
    if proxy is None:
        return None
    for entry in (_env("no_proxy") or "").lower().split(","):
        entry = entry.strip()
        if entry == "*":
            return None
        if "://" in entry:  # a URL pattern, matched as written
            entry_scheme, _, entry = entry.partition("://")
            if entry_scheme not in ("all", scheme):
                continue
            entry = entry.split("/", 1)[0]
        else:  # a host, widened the way httpx widens it
            entry = entry.split("/", 1)[0]  # 10.0.0.0/8 matches 10.0.0.0 only
            if not entry or entry.startswith("*"):
                continue  # httpx turns "*.x" into a pattern that matches nothing
            if entry != "localhost" and entry.count(":") < 2 and not entry.replace(".", "").isdigit():
                entry = "*" + entry  # x.com: x.com and its subdomains; .x.com: subdomains only
        if entry.count(":") == 1:  # host:port; IPv6 literals have more colons
            entry, _, entry_port = entry.partition(":")
            if entry_port.isdigit() and int(entry_port) != port:
                continue
        if not entry:  # "http://": httpx lets it replace the proxy for that scheme
            matched = True
        elif entry.startswith("*."):
            matched = host.endswith(entry[1:])
        elif entry.startswith("*"):
            matched = host == entry[1:] or host.endswith("." + entry[1:])
        else:
            matched = host == entry
        if matched:
            return None
    return proxy


def _readable(sock: Any) -> bool:
    """True when an idle socket has data or EOF waiting: the server closed it."""
    import select

    if hasattr(select, "poll"):
        poller = select.poll()
        poller.register(sock, select.POLLIN)
        return bool(poller.poll(0))
    return bool(select.select([sock], [], [], 0)[0])


# Compatibility shim, delete in 0.7. Up to 0.6.10 the client used httpx, so
# callers may catch httpx errors. Where httpx is installed, a transport error is
# also an instance of the httpx type 0.6.10 raised.
def _transport_error(exc: Exception, connecting: bool) -> Exception:
    try:
        import httpx
    except ImportError:
        return exc
    import http.client
    import warnings

    warnings.warn(
        "vxdb.Client no longer uses httpx and raises standard-library errors (OSError, TimeoutError). "
        "Catching httpx exceptions from it is deprecated and stops working in vxdb 0.7.",
        DeprecationWarning,
        stacklevel=5,  # _transport_error, _request, _post/_get/_delete, the public method, its caller
    )
    if isinstance(exc, TimeoutError):
        hx = httpx.ConnectTimeout if connecting else httpx.ReadTimeout
    elif connecting:
        hx = httpx.ConnectError
    elif isinstance(exc, http.client.HTTPException):
        hx = httpx.RemoteProtocolError
    else:
        hx = httpx.ReadError
    return _with_base(type(exc), hx)(*exc.args)


@cache
def _with_base(std: type, hx: type) -> type:
    return type(std.__name__, (std, hx), {"__module__": std.__module__})
