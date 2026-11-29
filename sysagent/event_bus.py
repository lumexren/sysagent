"""Zero-polling Linux inotify & D-Bus realtime event watchers for SysAgent."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import ctypes
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import struct
import sys

# Linux inotify constants
_IN_MODIFY = 0x00000002
_IN_CLOSE_WRITE = 0x00000008
_IN_MOVED_TO = 0x00000080
_IN_CREATE = 0x00000100
_IN_NONBLOCK = 0x00000800
_IN_CLOEXEC = 0x00080000
_INOTIFY_WATCH_MASK = _IN_CREATE | _IN_MOVED_TO | _IN_CLOSE_WRITE | _IN_MODIFY
_INOTIFY_EVENT_HDR = struct.Struct("iIII")

_DBUS_SIG_RE = re.compile(r"path=([^;\s]+);\s*interface=([^;\s]+);\s*member=([^\s;]+)")


@dataclass(frozen=True)
class RealtimeEvent:
    """Normalized realtime OS event emitted by `inotify` or `dbus`."""

    source: str  # "inotify" | "dbus"
    event_type: str  # "file_created" | "file_modified" | "dbus_event"
    detail: str
    path: Path | None = None
    meta: dict[str, str] = field(default_factory=dict)


def parse_dbus_signal_header(line: str) -> dict[str, str] | None:
    """Parse a `dbus-monitor` signal header line into `{path, interface, member}`."""
    txt = (line or "").strip()
    if not txt.startswith("signal "):
        return None
    m = _DBUS_SIG_RE.search(txt)
    if not m:
        return None
    return {
        "path": m.group(1),
        "interface": m.group(2),
        "member": m.group(3),
    }


class InotifyDirWatcher:
    """Pure-Python libc `inotify` watcher attached directly to an asyncio event loop."""

    def __init__(self) -> None:
        self._fd: int = -1
        self._wd_to_dir: dict[int, Path] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._callback: Callable[[RealtimeEvent], Awaitable[object]] | None = None
        self._libc: ctypes.CDLL | None = None

    @property
    def active(self) -> bool:
        return self._fd >= 0 and bool(self._wd_to_dir)

    @property
    def watched_dirs(self) -> list[str]:
        return [str(p) for p in self._wd_to_dir.values()]

    def start(
        self,
        loop: asyncio.AbstractEventLoop,
        dirs: list[str],
        callback: Callable[[RealtimeEvent], Awaitable[object]],
    ) -> bool:
        if not sys.platform.startswith("linux"):
            return False
        self.stop()
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.inotify_init1.argtypes = [ctypes.c_int]
            libc.inotify_init1.restype = ctypes.c_int
            libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
            libc.inotify_add_watch.restype = ctypes.c_int
            fd = int(libc.inotify_init1(_IN_NONBLOCK | _IN_CLOEXEC))
        except Exception:
            return False
        if fd < 0:
            return False

        self._libc = libc
        self._fd = fd
        self._loop = loop
        self._callback = callback
        self._wd_to_dir.clear()

        for d in dirs:
            p = Path(d).expanduser()
            if not p.is_dir():
                continue
            try:
                wd = int(libc.inotify_add_watch(fd, os.fsencode(str(p)), _INOTIFY_WATCH_MASK))
                if wd >= 0:
                    self._wd_to_dir[wd] = p
            except Exception:
                continue

        if not self._wd_to_dir:
            self.stop()
            return False

        loop.add_reader(self._fd, self._on_readable)
        return True

    def _on_readable(self) -> None:
        if self._fd < 0:
            return
        try:
            buf = os.read(self._fd, 65536)
        except BlockingIOError:
            return
        except OSError:
            return
        if not buf or self._loop is None or self._callback is None:
            return

        offset = 0
        hdr_size = _INOTIFY_EVENT_HDR.size
        n = len(buf)
        while offset + hdr_size <= n:
            wd, mask, _cookie, name_len = _INOTIFY_EVENT_HDR.unpack_from(buf, offset)
            offset += hdr_size
            raw_name = buf[offset : offset + name_len]
            offset += name_len
            name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            base_dir = self._wd_to_dir.get(wd)
            if not base_dir or not name:
                continue
            full_path = base_dir / name
            ev_type = "file_created" if (mask & (_IN_CREATE | _IN_MOVED_TO)) else "file_modified"
            ev = RealtimeEvent(
                source="inotify",
                event_type=ev_type,
                detail=str(full_path),
                path=full_path,
                meta={"name": name},
            )
            self._loop.create_task(self._callback(ev))

    def stop(self) -> None:
        if self._fd >= 0 and self._loop is not None:
            try:
                self._loop.remove_reader(self._fd)
            except Exception:
                pass
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
        self._fd = -1
        self._wd_to_dir.clear()
        self._loop = None
        self._callback = None


class DbusEventWatcher:
    """Async `dbus-monitor --system` watcher for power, network, and systemd unit signals."""

    _MATCH_RULES = (
        "type='signal',interface='org.freedesktop.UPower.Device'",
        "type='signal',interface='org.freedesktop.NetworkManager',member='StateChanged'",
        "type='signal',interface='org.freedesktop.systemd1.Manager',member='UnitNew'",
        "type='signal',interface='org.freedesktop.systemd1.Manager',member='JobRemoved'",
    )

    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._task: asyncio.Task[None] | None = None
        self._callback: Callable[[RealtimeEvent], Awaitable[object]] | None = None

    @property
    def active(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def start(
        self,
        loop: asyncio.AbstractEventLoop,
        callback: Callable[[RealtimeEvent], Awaitable[object]],
    ) -> bool:
        if not sys.platform.startswith("linux") or not shutil.which("dbus-monitor"):
            return False
        self._callback = callback
        self._task = loop.create_task(self._run())
        return True

    async def _run(self) -> None:
        cmd = ["dbus-monitor", "--system", *self._MATCH_RULES]
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except Exception:
            self._proc = None
            return

        stdout = self._proc.stdout
        if stdout is None:
            return
        try:
            while True:
                raw = await stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                parsed = parse_dbus_signal_header(line)
                if not parsed or self._callback is None:
                    continue
                detail = f"{parsed['interface']}.{parsed['member']} ({parsed['path']})"
                ev = RealtimeEvent(
                    source="dbus",
                    event_type="dbus_event",
                    detail=detail,
                    meta=parsed,
                )
                await self._callback(ev)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._proc is not None and self._proc.returncode is None:
            try:
                self._proc.terminate()
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
        self._callback = None
