"""Persistent warm Antigravity ACP (Agent Client Protocol) stdio JSON-RPC client."""

from __future__ import annotations

import atexit
from collections.abc import Iterator
import json
import os
import select
import subprocess
import threading
import time
from typing import Any


class AgyAcpTransport:
    """Thread-safe warm `agy acp --stdio` JSON-RPC 2.0 transport with real-time token streaming."""

    def __init__(self, agy_bin: str, idle_timeout_sec: float | None = None) -> None:
        self.agy_bin = agy_bin
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._req_id = 0
        self._initialized = False
        self._sessions: dict[str, str] = {}
        self._session_models: dict[str, str] = {}
        self._atexit_registered = False
        self._rx_buf = bytearray()
        self.idle_timeout_sec = float(
            idle_timeout_sec
            if idle_timeout_sec is not None
            else (os.environ.get("SYSAGENT_ACP_IDLE_SEC", "900") or "900")
        )
        self._last_used = time.monotonic()

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def has_live_session(self, session_key: str | None) -> bool:
        return bool(
            session_key
            and self.is_alive()
            and self._initialized
            and session_key in self._sessions
        )

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._initialized = False
            self._sessions.clear()
            self._session_models.clear()
            self._rx_buf.clear()
            if proc is not None:
                for stream in (proc.stdin, proc.stdout):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                if proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=1)
                        except Exception:
                            pass

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _send(self, payload: dict[str, Any]) -> None:
        with self._write_lock:
            if self._proc is None or self._proc.stdin is None:
                raise RuntimeError("ACP process stdin unavailable")
            data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self._proc.stdin.write(data)
            self._proc.stdin.flush()

    def _read_line_nonblock(self, deadline: float) -> str | None:
        """Read one UTF-8 line from stdout using raw os.read so select() never misses buffered bytes."""
        if self._proc is None or self._proc.stdout is None:
            return None
        fd = self._proc.stdout.fileno()
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl != -1:
                raw = bytes(self._rx_buf[:nl])
                del self._rx_buf[: nl + 1]
                return raw.decode("utf-8", errors="replace").strip()
            rem = deadline - time.monotonic()
            if rem <= 0 or self._proc.poll() is not None:
                return None
            try:
                ready, _, _ = select.select([fd], [], [], min(0.25, rem))
            except (OSError, ValueError):
                return None
            if not ready:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                if self._rx_buf:
                    raw = bytes(self._rx_buf)
                    self._rx_buf.clear()
                    return raw.decode("utf-8", errors="replace").strip()
                return None
            self._rx_buf.extend(chunk)

    def _ensure_started(self) -> None:
        if self.is_alive() and self._initialized:
            return
        self.close()
        self._proc = subprocess.Popen(
            [self.agy_bin, "acp", "--stdio", "--disable-telemetry"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            cwd="/tmp",
            env=os.environ.copy(),
        )
        if not self._atexit_registered:
            atexit.register(self.close)
            self._atexit_registered = True

        init_id = self._next_id()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": init_id,
                "method": "initialize",
                "params": {"protocolVersion": 1, "clientCapabilities": {}},
            }
        )
        resp = self._read_until_response(init_id, timeout=15.0)
        if not resp or "error" in resp:
            self.close()
            raise RuntimeError(f"ACP initialize failed: {resp}")
        self._initialized = True

    def _handle_server_request(self, obj: dict[str, Any]) -> None:
        """Respond safely to any unsolicited server->client JSON-RPC request (e.g. permission requests)."""
        req_id = obj.get("id")
        method = str(obj.get("method") or "")
        if req_id is None:
            return
        if "permission" in method.lower():
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"outcome": {"outcome": "cancelled"}},
                }
            )
        else:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": f"Method not supported by SysAgent ACP client: {method}",
                    },
                }
            )

    def _read_until_response(
        self,
        target_id: int,
        timeout: float = 90.0,
        on_chunk: Any = None,
        on_thought: Any = None,
    ) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self._read_line_nonblock(deadline)
            if line is None:
                return None
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            if obj.get("id") == target_id and ("result" in obj or "error" in obj):
                return obj

            if "method" in obj and "id" in obj:
                self._handle_server_request(obj)
                continue

            if obj.get("method") == "session/update":
                params = obj.get("params") or {}
                upd = params.get("update") if isinstance(params, dict) else None
                if isinstance(upd, dict):
                    kind = str(upd.get("sessionUpdate") or "")
                    content = upd.get("content")
                    if isinstance(content, dict) and content.get("type") == "text":
                        txt = str(content.get("text") or "")
                        if txt:
                            if kind == "agent_message_chunk" and callable(on_chunk):
                                on_chunk(txt)
                            elif kind == "agent_thought_chunk" and callable(on_thought):
                                on_thought(txt)
        return None

    def _get_or_create_session(self, session_key: str | None = None) -> str:
        key = session_key or "_oneshot"
        existing = self._sessions.get(key)
        if existing:
            return existing
        req_id = self._next_id()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/new",
                "params": {"cwd": "/tmp", "mcpServers": []},
            }
        )
        resp = self._read_until_response(req_id, timeout=15.0)
        if not resp or "error" in resp or not isinstance(resp.get("result"), dict):
            raise RuntimeError(f"ACP session/new failed: {resp}")
        sid = str(resp["result"].get("sessionId") or "")
        if not sid:
            raise RuntimeError("ACP session/new returned empty sessionId")
        if session_key:
            self._sessions[key] = sid
            if len(self._sessions) > 64:
                oldest = next(iter(self._sessions))
                self._close_session(self._sessions.pop(oldest))
                self._session_models.pop(oldest, None)
        return sid

    def _close_session(self, sid: str) -> None:
        if not sid or not self.is_alive():
            return
        try:
            req_id = self._next_id()
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "session/close",
                    "params": {"sessionId": sid},
                }
            )
            self._read_until_response(req_id, timeout=3.0)
        except Exception:
            pass

    def _set_model_if_needed(self, sid: str, agy_model: str, session_key: str | None) -> None:
        if not agy_model:
            return
        if session_key and self._session_models.get(session_key) == agy_model:
            return
        req_id = self._next_id()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/set_model",
                "params": {"sessionId": sid, "modelId": agy_model},
            }
        )
        resp = self._read_until_response(req_id, timeout=10.0)
        if resp and "error" not in resp and session_key:
            self._session_models[session_key] = agy_model

    def prompt(
        self,
        prompt_text: str,
        agy_model: str,
        session_key: str | None = None,
        timeout: float = 90.0,
        on_chunk: Any = None,
        on_thought: Any = None,
    ) -> str:
        """Send a prompt over the warm ACP stdio process and return the full assistant text."""
        with self._lock:
            self._last_used = time.monotonic()
            self._ensure_started()
            ephemeral = session_key is None
            sid = self._get_or_create_session(session_key)
            try:
                self._set_model_if_needed(sid, agy_model, session_key)
                chunks: list[str] = []

                def _collect(tok: str) -> None:
                    chunks.append(tok)
                    if callable(on_chunk):
                        on_chunk(tok)

                req_id = self._next_id()
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "session/prompt",
                        "params": {
                            "sessionId": sid,
                            "prompt": [{"type": "text", "text": prompt_text}],
                        },
                    }
                )
                resp = self._read_until_response(
                    req_id,
                    timeout=timeout,
                    on_chunk=_collect,
                    on_thought=on_thought,
                )
                if resp is None:
                    self.close()
                    raise RuntimeError("ACP session/prompt timed out or process exited")
                if "error" in resp:
                    err = resp["error"]
                    msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                    raise RuntimeError(f"ACP prompt error: {msg}")
                return "".join(chunks).strip()
            finally:
                self._last_used = time.monotonic()
                if ephemeral:
                    self._close_session(sid)

    def stream_prompt(
        self,
        prompt_text: str,
        agy_model: str,
        session_key: str | None = None,
        timeout: float = 90.0,
    ) -> Iterator[tuple[str, str]]:
        """Yield `(kind, text)` tuples (`'text'` or `'thought'`) in real time from warm ACP stdio."""
        with self._lock:
            self._last_used = time.monotonic()
            self._ensure_started()
            ephemeral = session_key is None
            sid = self._get_or_create_session(session_key)
            try:
                self._set_model_if_needed(sid, agy_model, session_key)
                req_id = self._next_id()
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "session/prompt",
                        "params": {
                            "sessionId": sid,
                            "prompt": [{"type": "text", "text": prompt_text}],
                        },
                    }
                )
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    line = self._read_line_nonblock(deadline)
                    if line is None:
                        break
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("id") == req_id and ("result" in obj or "error" in obj):
                        if "error" in obj:
                            err = obj["error"]
                            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            raise RuntimeError(f"ACP stream error: {msg}")
                        return
                    if "method" in obj and "id" in obj:
                        self._handle_server_request(obj)
                        continue
                    if obj.get("method") == "session/update":
                        params = obj.get("params") or {}
                        upd = params.get("update") if isinstance(params, dict) else None
                        if isinstance(upd, dict):
                            kind = str(upd.get("sessionUpdate") or "")
                            content = upd.get("content")
                            if isinstance(content, dict) and content.get("type") == "text":
                                txt = str(content.get("text") or "")
                                if txt:
                                    if kind == "agent_message_chunk":
                                        yield ("text", txt)
                                    elif kind == "agent_thought_chunk":
                                        yield ("thought", txt)
                self.close()
                raise RuntimeError("ACP stream timed out or process exited")
            finally:
                self._last_used = time.monotonic()
                if ephemeral:
                    self._close_session(sid)

    def reap_if_idle(self, now: float | None = None) -> bool:
        """Close the warm ACP subprocess if it has been idle longer than `idle_timeout_sec`."""
        if self.idle_timeout_sec <= 0 or not self.is_alive():
            return False
        cur = time.monotonic() if now is None else now
        if (cur - self._last_used) < self.idle_timeout_sec:
            return False
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self.is_alive() and (cur - self._last_used) >= self.idle_timeout_sec:
                self.close()
                return True
            return False
        finally:
            self._lock.release()

    def cancel_session(self, session_key: str) -> bool:
        """Send a non-blocking JSON-RPC `session/cancel` notification for an active session."""
        sid = self._sessions.get(session_key)
        if not sid or not self.is_alive():
            return False
        try:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "method": "session/cancel",
                    "params": {"sessionId": sid},
                }
            )
            return True
        except Exception:
            return False

    def close_session_key(self, session_key: str) -> bool:
        """Close and evict a cached persistent ACP session by its caller key."""
        with self._lock:
            sid = self._sessions.pop(session_key, None)
            self._session_models.pop(session_key, None)
            if not sid:
                return False
            self._close_session(sid)
            return True


_SHARED_LOCK = threading.Lock()
_SHARED_TRANSPORTS: dict[str, AgyAcpTransport] = {}


def get_shared_acp_transport(agy_bin: str) -> AgyAcpTransport:
    """Return a process-wide shared warm ACP transport for `agy_bin`."""
    with _SHARED_LOCK:
        tr = _SHARED_TRANSPORTS.get(agy_bin)
        if tr is None:
            tr = AgyAcpTransport(agy_bin)
            _SHARED_TRANSPORTS[agy_bin] = tr
        return tr


def close_shared_acp_transport() -> None:
    """Close and clear all process-wide shared ACP transports."""
    with _SHARED_LOCK:
        transports = list(_SHARED_TRANSPORTS.values())
        _SHARED_TRANSPORTS.clear()
    for tr in transports:
        try:
            tr.close()
        except Exception:
            pass


def reap_idle_acp_transports() -> int:
    """Close any shared ACP transports that exceeded their idle timeout; return count reaped."""
    with _SHARED_LOCK:
        transports = list(_SHARED_TRANSPORTS.values())
    reaped = 0
    for tr in transports:
        try:
            if tr.reap_if_idle():
                reaped += 1
        except Exception:
            pass
    return reaped
