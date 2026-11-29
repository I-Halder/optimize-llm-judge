import base64
import json
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from optimize_llm_judge.backends import BackendError, OpenAICompatible, make_backend


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state = {"fail_once": 0, "seen": []}

    def log_message(self, *a):  # silence
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n))
        self.state["seen"].append({"path": self.path, "auth": self.headers.get("Authorization"), "req": req})
        model = req.get("model")
        if model == "flaky" and self.state["fail_once"] == 0:
            self.state["fail_once"] = 1
            return self._send(429, {"error": "slow down"})
        if model == "bad":
            return self._send(400, {"error": "bad request"})
        k = 1 if model == "no-n" else int(req.get("n", 1))
        if self.path.endswith("/chat/completions"):
            choices = [{"index": i, "message": {"role": "assistant", "content": f"chat-{i}-{req.get('seed')}"}} for i in range(k)]
        else:
            choices = [{"index": i, "text": f"text-{i}-{req['prompt'][:5]}"} for i in range(k)]
        return self._send(200, {"choices": choices[::-1]})  # out of order on purpose


class TestOpenAICompatible(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        except PermissionError as exc:  # some sandboxes forbid binding sockets
            raise unittest.SkipTest(f"cannot bind a local test server: {exc}") from exc
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}/v1"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_chat_n_and_order(self):
        b = OpenAICompatible("m", self.url, api_key="secret-key")
        out = b.chat([{"role": "user", "content": "hi"}], n=3, seed=5)
        self.assertEqual(out, ["chat-0-5", "chat-1-5", "chat-2-5"])
        last = _Handler.state["seen"][-1]
        self.assertEqual(last["auth"], "Bearer secret-key")
        self.assertEqual(last["req"]["n"], 3)
        self.assertNotIn("secret", repr(b))

    def test_completion_and_stop(self):
        b = OpenAICompatible("m", self.url, api_key_env=None, extra_body={"add_special_tokens": True})
        out = b.complete("Question: x", n=2, stop=["Question:"], temperature=0.6, max_tokens=7)
        self.assertEqual(out, ["text-0-Quest", "text-1-Quest"])
        req = _Handler.state["seen"][-1]["req"]
        self.assertEqual((req["stop"], req["temperature"], req["max_tokens"], req["add_special_tokens"]), (["Question:"], 0.6, 7, True))
        self.assertIsNone(_Handler.state["seen"][-1]["auth"])

    def test_server_ignoring_n_falls_back(self):
        b = OpenAICompatible("no-n", self.url, api_key_env=None)
        out = b.chat([{"role": "user", "content": "x"}], n=3, seed=1)
        self.assertEqual(len(out), 3)
        self.assertFalse(b.supports_n)
        seeds = [s["req"].get("seed") for s in _Handler.state["seen"][-3:]]
        self.assertEqual(len(set(seeds)), 3)  # each extra request gets its own seed

    def test_retry_then_error(self):
        b = OpenAICompatible("flaky", self.url, api_key_env=None, max_retries=2)
        b.chat([{"role": "user", "content": "x"}])  # first call gets 429, then succeeds
        with self.assertRaises(BackendError) as ctx:
            OpenAICompatible("bad", self.url, api_key_env=None).chat([{"role": "user", "content": "x"}])
        self.assertEqual(ctx.exception.status, 400)

    def test_unreachable_server(self):
        b = OpenAICompatible("m", "http://127.0.0.1:9/v1", api_key_env=None, max_retries=0, timeout=2)
        with self.assertRaises(BackendError):
            b.chat([{"role": "user", "content": "x"}])

    def test_make_backend_validation(self):
        with self.assertRaises(ValueError):
            make_backend({"model": "m", "api_key": "x"})
        with self.assertRaises(ValueError):
            OpenAICompatible("m", "ftp://host")
        self.assertEqual(make_backend({"type": "simulated"}).name, "simulated")


class TestOffline(unittest.TestCase):
    """Client logic that needs no network (transport stubbed)."""

    def setUp(self):
        self._sleep = time.sleep
        time.sleep = lambda s: None  # no real backoff in tests

    def tearDown(self):
        time.sleep = self._sleep

    def _client(self, **kw):
        return OpenAICompatible("m", "http://127.0.0.1:9/v1", api_key_env=None, **kw)

    def test_key_and_url_validation(self):
        b = OpenAICompatible("m", "http://h/v1", api_key="abc\r\n")  # a trailing line break is stripped
        self.assertEqual(b._headers["Authorization"], "Bearer abc")
        with self.assertRaises(ValueError) as ctx:
            OpenAICompatible("m", "http://h/v1", api_key="ab\rcd-secret")
        self.assertNotIn("secret", str(ctx.exception))
        for url in ("http://h/v1?key=1", "http://user:pw@h/v1", "ftp://h/v1"):
            with self.assertRaises(ValueError):
                OpenAICompatible("m", url)

    def test_fatal_connection_errors_fail_fast_and_trip_breaker(self):
        b = self._client(max_retries=8)
        calls = []

        def refuse(*a, **k):
            calls.append(1)
            raise ConnectionRefusedError("refused")

        b._request = refuse
        with self.assertRaises(BackendError):
            b.chat([{"role": "user", "content": "x"}])
        self.assertEqual(len(calls), 3)  # 1 try + 2 retries, not 9
        for _ in range(7):  # 8 failed requests open the breaker
            with self.assertRaises(BackendError):
                b.chat([{"role": "user", "content": "x"}])
        n = len(calls)
        with self.assertRaises(BackendError) as ctx:
            b.chat([{"role": "user", "content": "x"}])
        self.assertEqual(len(calls), n)  # circuit open: no new connection attempt
        self.assertIn("unreachable", str(ctx.exception))
        # after the cool-down the breaker lets a request through; a success closes it
        b._open_until = 0.0
        b._request = lambda *a, **k: (200, b'{"choices": [{"message": {"content": "ok"}}]}', None)
        self.assertEqual(b.chat([{"role": "user", "content": "x"}]), ["ok"])
        self.assertEqual(b._failed_requests, 0)

    def test_cancelled_batch_stops_retrying(self):
        from concurrent.futures import CancelledError

        from optimize_llm_judge import _concurrency

        b = self._client(max_retries=8)
        calls = []

        def flaky(*a, **k):
            calls.append(1)
            return (503, b"busy", None)

        b._request = flaky
        ev = threading.Event()
        ev.set()  # the batch was interrupted
        _concurrency._state.cancel = ev
        try:
            with self.assertRaises(CancelledError):
                b.chat([{"role": "user", "content": "x"}])
        finally:
            _concurrency._state.cancel = None
        self.assertEqual(len(calls), 0)

    def test_openai_key_only_sent_to_openai(self):
        from unittest import mock

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            self.assertEqual(OpenAICompatible("m", "https://api.openai.com/v1")._headers.get("Authorization"), "Bearer sk-test")
            self.assertNotIn("Authorization", OpenAICompatible("m", "https://openrouter.ai/api/v1")._headers)
            self.assertNotIn("Authorization", OpenAICompatible("m", "http://10.0.0.7:8000/v1")._headers)
            explicit = OpenAICompatible("m", "https://openrouter.ai/api/v1", api_key_env="OPENAI_API_KEY")
            self.assertEqual(explicit._headers.get("Authorization"), "Bearer sk-test")

    def test_extra_body_cannot_override_sampling(self):
        for key in ("temperature", "max_tokens", "seed", "top_p", "stop", "max_completion_tokens"):
            with self.assertRaises(ValueError):
                self._client(extra_body={key: 1})
        self.assertEqual(self._client(extra_body={"top_k": -1}).extra_body, {"top_k": -1})

    def test_error_bodies_are_redacted(self):
        b = OpenAICompatible("m", "http://h/v1", api_key="sk-secret-123")
        b._request = lambda *a, **k: (401, b'{"error": "invalid key sk-secret-123"}', None)
        with self.assertRaises(BackendError) as ctx:
            b.chat([{"role": "user", "content": "x"}])
        self.assertNotIn("sk-secret-123", str(ctx.exception))
        self.assertEqual(ctx.exception.status, 401)

    def test_invalid_header_value_is_a_backend_error(self):
        b = self._client(headers={"X-Test": "a\nb"})
        with self.assertRaises(BackendError):
            b.chat([{"role": "user", "content": "x"}])

    def test_retry_after(self):
        import email.utils

        w = OpenAICompatible._retry_wait
        self.assertEqual(w("2", 9.0), 2.0)
        self.assertEqual(w("nan", 9.0), 9.0)
        self.assertEqual(w("inf", 9.0), 9.0)
        self.assertEqual(w("soon", 9.0), 9.0)
        self.assertEqual(w("1000", 9.0), 120.0)
        self.assertEqual(w(email.utils.formatdate(time.time() - 60, usegmt=True), 9.0), 0.0)
        future = w(email.utils.formatdate(time.time() + 30, usegmt=True), 9.0)
        self.assertTrue(20 <= future <= 31, future)

    def test_payload_fields(self):
        sent = []
        b = OpenAICompatible("m", "https://api.openai.com/v1", api_key_env=None, supports_n=False)
        b._post = lambda path, payload: (sent.append(payload), {"choices": [{"message": {"content": "x"}}]})[1]
        b.chat([{"role": "user", "content": "x"}], n=3, temperature=None, max_tokens=5, seed=10)
        self.assertEqual([p["seed"] for p in sent], [10, 11, 12])
        self.assertNotIn("temperature", sent[0])
        self.assertEqual(sent[0]["max_completion_tokens"], 5)
        self.assertNotIn("max_tokens", sent[0])
        local = self._client()
        local._post = lambda path, payload: (sent.append(payload), {"choices": [{"text": "x"}]})[1]
        local.complete("p", max_tokens=5)
        self.assertEqual(sent[-1]["max_tokens"], 5)
        with self.assertRaises(ValueError):
            local.chat([{"role": "user", "content": "x"}], max_completion_tokens=3)
        with self.assertRaises(ValueError):
            self._client(extra_body={"n": 2})

    def test_proxy_selection(self):
        from unittest import mock

        from optimize_llm_judge.backends import _proxy_for

        env = {"HTTPS_PROXY": "http://alice:p%40ss@proxy.example:3128", "NO_PROXY": "internal.example,.corp,10.0.0.0/8,gpu-node-12:8000"}
        with mock.patch.dict(os.environ, env, clear=False):
            host, port, auth = _proxy_for(True, "api.openai.com", 443)
            self.assertEqual((host, port), ("proxy.example", 3128))
            self.assertEqual(auth, "Basic " + base64.b64encode(b"alice:p@ss").decode())
            self.assertIsNone(_proxy_for(True, "internal.example", 443))
            self.assertIsNone(_proxy_for(True, "x.corp", 443))
            self.assertIsNone(_proxy_for(True, "localhost", 443))
            self.assertIsNone(_proxy_for(True, "10.1.2.3", 8000))
            self.assertIsNone(_proxy_for(True, "gpu-node-12", 8000))
            self.assertIsNotNone(_proxy_for(True, "gpu-node-12", 9000))
            b = OpenAICompatible("m", "https://api.openai.com/v1", api_key_env=None)
            self.assertNotIn("alice", repr(b))
            self.assertEqual(b._redact(auth), "***")

    def test_proxy_refusal_is_not_retried(self):
        b = self._client(max_retries=8)
        calls = []

        def refuse(*a, **k):
            calls.append(1)
            raise OSError("Tunnel connection failed: 407 Proxy Authentication Required")

        b._request = refuse
        with self.assertRaises(BackendError) as ctx:
            b.chat([{"role": "user", "content": "x"}])
        self.assertEqual(len(calls), 1)
        self.assertIn("proxy", str(ctx.exception))

    def test_headers_env(self):
        from unittest import mock

        with mock.patch.dict(os.environ, {"MY_KEY": "k-123"}):
            b = OpenAICompatible("m", "http://h/v1", api_key_env=None, headers_env={"api-key": "MY_KEY"})
            self.assertEqual(b._headers["api-key"], "k-123")
            self.assertNotIn("k-123", repr(b))
        with self.assertRaises(ValueError):
            OpenAICompatible("m", "http://h/v1", api_key_env=None, headers_env={"api-key": "UNSET_VAR_FOR_TEST"})


if __name__ == "__main__":
    unittest.main()
