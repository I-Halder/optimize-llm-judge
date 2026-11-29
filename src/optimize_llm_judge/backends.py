"""Model backends.

:class:`OpenAICompatible` talks to any server that implements the OpenAI
``/chat/completions`` and ``/completions`` endpoints (OpenAI, vLLM, SGLang,
llama.cpp, Ollama, LM Studio, Together, OpenRouter, ...). It uses only the
standard library, keeps one persistent connection per thread, honours
``HTTPS_PROXY``/``HTTP_PROXY``/``NO_PROXY``, retries transient failures with
exponential backoff, and fails fast when the server cannot be reached.
"""

from __future__ import annotations

import base64
import email.utils
import http.client
import ipaddress
import json
import logging
import math
import os
import random
import socket
import ssl
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol
from urllib.parse import unquote, urlsplit

from ._concurrency import check_cancelled, interruptible_sleep
from ._version import __version__

__all__ = ["Backend", "BackendError", "OpenAICompatible", "CallableBackend", "make_backend", "RESERVED_SAMPLING_KEYS"]

log = logging.getLogger(__name__)

_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
_FATAL_CONNECT = (ConnectionRefusedError, socket.gaierror, ssl.SSLCertVerificationError)
RESERVED_SAMPLING_KEYS = frozenset({"model", "messages", "prompt", "n", "temperature", "max_tokens",
                                    "max_completion_tokens", "top_p", "stop", "seed"})
_BREAKER_THRESHOLD = 8  # consecutive requests that could not connect
_LOOPBACK = ("localhost", "127.0.0.1", "::1")


class BackendError(RuntimeError):
    """A request failed permanently (after retries, or with a non-retryable status)."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Backend(Protocol):
    name: str

    def chat(self, messages: Sequence[Mapping[str, str]], *, n: int = 1, **sampling: Any) -> list[str]: ...

    def complete(self, prompt: str, *, n: int = 1, **sampling: Any) -> list[str]: ...


def _no_proxy(host: str, port: int | None = None) -> bool:
    """``NO_PROXY`` semantics of curl/requests: ``*``, domains (with or without a
    leading dot), ``host:port`` entries and CIDR blocks for IP addresses."""
    if host in _LOOPBACK:
        return True
    h = host.lower()
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        ip = None
    for e in (x.strip().lower() for x in (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").split(",")):
        if not e:
            continue
        if e == "*":
            return True
        if "/" in e:
            if ip is not None:
                try:
                    if ip in ipaddress.ip_network(e, strict=False):
                        return True
                except ValueError:
                    pass
            continue
        if e.count(":") == 1:  # host:port (IPv6 literals have more colons)
            e, _, eport = e.partition(":")
            if eport.isdigit() and port is not None and int(eport) != port:
                continue
        e = e.lstrip(".")
        if h == e or h.endswith("." + e):
            return True
    return False


def _proxy_for(https: bool, host: str, port: int | None = None) -> tuple[str, int, str | None] | None:
    """``(proxy_host, proxy_port, Proxy-Authorization value or None)`` from the environment."""
    if _no_proxy(host, port):
        return None
    names = ("HTTPS_PROXY", "https_proxy") if https else ("HTTP_PROXY", "http_proxy")
    for name in names:
        val = os.environ.get(name)
        if val:
            parts = urlsplit(val if "://" in val else "http://" + val)
            if parts.hostname:
                auth = None
                if parts.username:
                    cred = f"{unquote(parts.username)}:{unquote(parts.password or '')}"
                    auth = "Basic " + base64.b64encode(cred.encode("utf-8")).decode("ascii")
                return parts.hostname, parts.port or 3128, auth
    return None


class OpenAICompatible:
    """Client for an OpenAI-compatible endpoint.

    Parameters
    ----------
    model : model name sent with every request.
    base_url : e.g. ``http://localhost:8000/v1`` or ``https://api.openai.com/v1``.
    api_key / api_key_env : the key itself, or the environment variable that
        holds it. The default (``"auto"``) reads ``OPENAI_API_KEY`` only for
        api.openai.com, so that key is never sent to another host; set
        ``api_key_env`` for other providers. Local servers need no key.
    headers_env : extra headers read from environment variables,
        ``{"api-key": "AZURE_OPENAI_KEY"}``; use it instead of putting secrets
        in ``headers``.
    extra_body : fields merged into every request (e.g. vLLM's
        ``{"top_k": -1, "skip_special_tokens": False}``).
    max_tokens_field : ``"auto"`` sends ``max_completion_tokens`` for chat
        requests to api.openai.com (required by its reasoning models) and
        ``max_tokens`` elsewhere.
    supports_n : send ``n`` for several samples in one request. If the server
        returns a single choice, the client switches to one request per sample.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        *,
        api_key: str | None = None,
        api_key_env: str | None = "auto",
        timeout: float = 600.0,
        max_retries: int = 8,
        extra_body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        headers_env: Mapping[str, str] | None = None,
        max_tokens_field: str = "auto",
        supports_n: bool = True,
        name: str | None = None,
    ) -> None:
        parts = urlsplit(base_url.rstrip("/"))
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"base_url must be an http(s) URL, got {base_url!r}")
        if parts.query or parts.username or parts.password:
            raise ValueError("base_url must not contain a query string or credentials; use extra_body / headers_env")
        if max_tokens_field not in ("auto", "max_tokens", "max_completion_tokens"):
            raise ValueError("max_tokens_field must be 'auto', 'max_tokens' or 'max_completion_tokens'")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._https = parts.scheme == "https"
        self._host = parts.hostname
        self._port = parts.port or (443 if self._https else 80)
        self._prefix = parts.path
        self._proxy = _proxy_for(self._https, self._host, self._port)
        if api_key_env == "auto":
            api_key_env = "OPENAI_API_KEY" if self._host == "api.openai.com" else None
        key = api_key if api_key is not None else (os.environ.get(api_key_env) if api_key_env else None)
        self._secrets: list[str] = []
        if self._proxy and self._proxy[2]:
            self._secrets.append(self._proxy[2])
        self._headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": f"optimize-llm-judge/{__version__}"}
        if key:
            key = key.strip()
            if any(ord(c) < 32 or ord(c) == 127 for c in key):
                raise ValueError("the API key contains control characters (check the environment variable for stray line breaks)")
            self._headers["Authorization"] = f"Bearer {key}"
            self._secrets.append(key)
            if not self._https and self._host not in _LOOPBACK:
                log.warning("sending an API key over plain HTTP to %s; use https or a loopback address", self._host)
        for hname, value in (headers or {}).items():
            self._headers[str(hname)] = str(value)
        for hname, env in (headers_env or {}).items():
            value = (os.environ.get(env) or "").strip()
            if not value:
                raise ValueError(f"environment variable {env!r} for header {hname!r} is empty or unset")
            if any(ord(c) < 32 for c in value):
                raise ValueError(f"environment variable {env!r} contains control characters")
            self._headers[str(hname)] = value
            self._secrets.append(value)
        bad = sorted(set(extra_body or {}) & RESERVED_SAMPLING_KEYS)
        if bad:
            raise ValueError(f"extra_body cannot set {bad}; use the dedicated generation/judge options")
        if max_tokens_field == "auto":
            self._chat_tokens_field = "max_completion_tokens" if self._host == "api.openai.com" else "max_tokens"
        else:
            self._chat_tokens_field = max_tokens_field
        self.max_tokens_field = max_tokens_field
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.extra_body = dict(extra_body or {})
        self.supports_n = bool(supports_n)
        self.name = name or model
        self._local = threading.local()
        self._fail_lock = threading.Lock()
        self._failed_requests = 0  # consecutive requests that could not connect
        self._open_until = 0.0
        self._cooldown = 5.0

    def __repr__(self) -> str:  # never shows secrets
        return f"OpenAICompatible(model={self.model!r}, base_url={self.base_url!r})"

    def _redact(self, text: str) -> str:
        for sec in self._secrets:
            if sec:
                text = text.replace(sec, "***")
        return text

    # -- transport -------------------------------------------------------------
    def _new_conn(self, timeout: float) -> http.client.HTTPConnection:
        if self._proxy and self._https:
            conn = http.client.HTTPSConnection(self._proxy[0], self._proxy[1], timeout=timeout, context=ssl.create_default_context())
            conn.set_tunnel(self._host, self._port, headers={"Proxy-Authorization": self._proxy[2]} if self._proxy[2] else None)
            return conn
        if self._proxy:
            return http.client.HTTPConnection(self._proxy[0], self._proxy[1], timeout=timeout)
        if self._https:
            return http.client.HTTPSConnection(self._host, self._port, timeout=timeout, context=ssl.create_default_context())
        return http.client.HTTPConnection(self._host, self._port, timeout=timeout)

    def _conn(self) -> http.client.HTTPConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._local.conn = self._new_conn(self.timeout)
        return conn

    def _request_headers(self) -> dict[str, str]:
        if self._proxy and not self._https and self._proxy[2]:
            return {**self._headers, "Proxy-Authorization": self._proxy[2]}
        return self._headers

    def _drop_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        self._local.conn = None

    def _target(self, path: str) -> str:
        url = self._prefix + path
        if self._proxy and not self._https:  # absolute-form for a plain HTTP proxy
            return f"http://{self._host}:{self._port}{url}"
        return url

    def _note_request(self, connected: bool) -> None:
        """Circuit breaker: after ``_BREAKER_THRESHOLD`` consecutive requests that
        could not connect, fail fast for a cool-down (5 s, doubling up to 60 s);
        then let requests through again. Any request that connects resets it."""
        with self._fail_lock:
            if connected:
                self._failed_requests, self._cooldown = 0, 5.0
                return
            self._failed_requests += 1
            if self._failed_requests >= _BREAKER_THRESHOLD:
                self._open_until = time.monotonic() + self._cooldown
                self._cooldown = min(self._cooldown * 2.0, 60.0)

    def _breaker_check(self) -> None:
        with self._fail_lock:
            wait = self._open_until - time.monotonic()
            if self._failed_requests >= _BREAKER_THRESHOLD and wait > 0:
                raise BackendError(f"{self.base_url} is unreachable (repeated connection failures; next attempt in "
                                   f"{wait:.0f} s); is the server running?")

    def _request(self, method: str, path: str, body: bytes | None, timeout: float | None = None) -> tuple[int, bytes, str | None]:
        conn = self._conn()
        if timeout is not None:
            conn.timeout = timeout
        try:
            conn.request(method, self._target(path), body=body, headers=self._request_headers())
        except (ValueError, TypeError) as exc:  # e.g. an invalid header value
            self._drop_conn()
            raise BackendError(self._redact(f"invalid request ({type(exc).__name__}): {exc}")) from None
        resp = conn.getresponse()
        data = resp.read()
        if (resp.getheader("connection") or "").lower() == "close":
            self._drop_conn()
        return resp.status, data, resp.getheader("retry-after")

    @staticmethod
    def _retry_wait(retry_after: str | None, fallback: float) -> float:
        if retry_after:
            try:
                wait = float(retry_after)
            except ValueError:
                try:
                    when = email.utils.parsedate_to_datetime(retry_after)
                    wait = when.timestamp() - time.time()
                except (TypeError, ValueError, IndexError, OverflowError):
                    wait = fallback
            if math.isfinite(wait):
                return min(max(wait, 0.0), 120.0)
        return fallback

    def _post(self, path: str, payload: Mapping[str, Any]) -> dict:
        body = json.dumps(payload).encode("utf-8")
        delay = 1.0
        fatal_tries = 0
        self._breaker_check()
        for attempt in range(self.max_retries + 1):
            check_cancelled()
            try:
                status, data, retry_after = self._request("POST", path, body)
            except _FATAL_CONNECT as exc:
                self._drop_conn()
                transient_dns = isinstance(exc, socket.gaierror) and exc.errno == getattr(socket, "EAI_AGAIN", None)
                fatal_tries += 0 if transient_dns else 1
                if fatal_tries > 2 or attempt >= self.max_retries:
                    self._note_request(False)
                    raise BackendError(self._redact(f"cannot connect to {self.base_url}: {exc}")) from None
                interruptible_sleep(delay * (1.0 + random.random()))
                delay = min(delay * 2.0, 60.0)
                continue
            except (http.client.HTTPException, OSError) as exc:
                self._drop_conn()
                if "Tunnel connection failed" in str(exc):  # the proxy refused (407 / 403): retrying cannot help
                    raise BackendError(self._redact(f"proxy refused the connection to {self.base_url}: {exc}")) from None
                if attempt >= self.max_retries:
                    raise BackendError(self._redact(f"request to {self.base_url}{path} failed: {exc}")) from None
                interruptible_sleep(delay * (1.0 + random.random()))
                delay = min(delay * 2.0, 60.0)
                continue
            self._note_request(True)
            if status == 200:
                try:
                    return json.loads(data)
                except json.JSONDecodeError:
                    raise BackendError(f"invalid JSON from {self.base_url}{path}", status) from None
            message = self._redact(data[:500].decode("utf-8", errors="replace"))
            if status in _RETRY_STATUS and attempt < self.max_retries:
                interruptible_sleep(self._retry_wait(retry_after, delay * (1.0 + random.random())))
                delay = min(delay * 2.0, 60.0)
                continue
            raise BackendError(f"HTTP {status} from {self.base_url}{path}: {message}", status)
        raise BackendError("unreachable")  # pragma: no cover

    def ping(self, timeout: float = 15.0) -> None:
        """Fail fast if the server cannot be reached (``GET /models``).

        HTTP errors are ignored (some servers do not implement the endpoint);
        only connection failures raise :class:`BackendError`.
        """
        conn = self._new_conn(timeout)  # a separate connection: its short timeout must not stick to the pooled one
        try:
            conn.request("GET", self._target("/models"), headers=self._request_headers())
            conn.getresponse().read()
        except (ValueError, TypeError) as exc:
            raise BackendError(self._redact(f"invalid request ({type(exc).__name__}): {exc}")) from None
        except (http.client.HTTPException, OSError) as exc:
            raise BackendError(self._redact(f"cannot reach {self.base_url}: {exc}")) from None
        finally:
            conn.close()
        self._note_request(True)

    # -- sampling --------------------------------------------------------------
    def _payload(self, chat: bool, temperature, max_tokens, top_p, stop, seed, extra) -> dict:
        p: dict[str, Any] = {"model": self.model}
        if temperature is not None:
            p["temperature"] = float(temperature)
        if max_tokens is not None:
            p[self._chat_tokens_field if chat else "max_tokens"] = int(max_tokens)
        if top_p is not None:
            p["top_p"] = float(top_p)
        if stop:
            p["stop"] = [stop] if isinstance(stop, str) else list(stop)
        if seed is not None:
            p["seed"] = int(seed)
        p.update(self.extra_body)
        bad = sorted(set(extra or {}) & RESERVED_SAMPLING_KEYS)
        if bad:
            raise ValueError(f"sampling options {bad} are set through dedicated arguments, not extra fields")
        p.update(extra or {})
        return p

    def _sample(self, path: str, payload: dict, n: int, seed: int | None, text_of: Callable[[dict], str]) -> list[str]:
        """``n`` samples. Sample ``j`` uses seed ``seed + j`` when it needs its own request."""
        out: list[str] = []
        if n > 1 and self.supports_n:
            res = self._post(path, dict(payload, n=n))
            choices = sorted(res.get("choices") or [], key=lambda c: c.get("index", 0))
            out = [text_of(c) for c in choices][:n]
            if len(out) == 1:
                self.supports_n = False  # the server ignores n
                log.info("%s ignores the n parameter; falling back to one request per sample", self.base_url)
        calls = 0
        while len(out) < n:
            p = dict(payload)
            p.pop("n", None)
            if seed is not None:
                p["seed"] = int(seed) + len(out)
            res = self._post(path, p)
            choices = res.get("choices") or []
            if not choices:
                raise BackendError(f"no choices returned by {self.base_url}{path}")
            out.append(text_of(choices[0]))
            calls += 1
            if calls > 2 * n:  # pragma: no cover - defensive
                raise BackendError("server returned too few choices")
        return out

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        n: int = 1,
        temperature: float | None = 0.0,
        max_tokens: int | None = 512,
        top_p: float | None = None,
        stop: str | Sequence[str] | None = None,
        seed: int | None = None,
        **extra: Any,
    ) -> list[str]:
        payload = self._payload(True, temperature, max_tokens, top_p, stop, seed, extra)
        payload["messages"] = [dict(m) for m in messages]
        return self._sample("/chat/completions", payload, n, seed, lambda c: (c.get("message") or {}).get("content") or "")

    def complete(
        self,
        prompt: str,
        *,
        n: int = 1,
        temperature: float | None = 0.0,
        max_tokens: int | None = 512,
        top_p: float | None = None,
        stop: str | Sequence[str] | None = None,
        seed: int | None = None,
        **extra: Any,
    ) -> list[str]:
        payload = self._payload(False, temperature, max_tokens, top_p, stop, seed, extra)
        payload["prompt"] = prompt
        return self._sample("/completions", payload, n, seed, lambda c: c.get("text") or "")


class CallableBackend:
    """Wrap Python functions (e.g. an in-process vLLM ``LLM`` or a HF pipeline).

    ``chat_fn(messages, n=..., **sampling) -> list[str]`` and/or
    ``complete_fn(prompt, n=..., **sampling) -> list[str]``.
    """

    def __init__(self, chat_fn=None, complete_fn=None, name: str = "callable"):
        if chat_fn is None and complete_fn is None:
            raise ValueError("provide chat_fn and/or complete_fn")
        self._chat, self._complete, self.name = chat_fn, complete_fn, name

    def chat(self, messages, *, n: int = 1, **sampling) -> list[str]:
        if self._chat is None:
            raise BackendError("this backend has no chat function")
        return list(self._chat(messages, n=n, **sampling))

    def complete(self, prompt, *, n: int = 1, **sampling) -> list[str]:
        if self._complete is None:
            raise BackendError("this backend has no completion function")
        return list(self._complete(prompt, n=n, **sampling))


def make_backend(spec: Mapping[str, Any]) -> Backend:
    """Build a backend from a config mapping.

    ``{"type": "openai", "model": ..., "base_url": ..., "api_key_env": ...}``
    (the default type) or ``{"type": "simulated", ...}`` for offline demos.
    """
    spec = dict(spec)
    kind = spec.pop("type", "openai")
    if kind in ("openai", "openai_compatible", "vllm"):
        if "api_key" in spec:
            raise ValueError("put API keys in an environment variable and set api_key_env, not api_key")
        return OpenAICompatible(**spec)
    if kind == "simulated":
        from .simulate import SimulatedBackend

        return SimulatedBackend(**spec)
    raise ValueError(f"unknown backend type {kind!r}")
