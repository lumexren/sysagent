"""Declarative tool registry unifying tool dispatch, safety, and cacheability metadata."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolContext:
    """Execution context passed to registered built-in tool handlers."""

    args: dict[str, Any]
    watcher: Any
    storage: Any
    plugins: Any = None
    auth: Any = None
    batch_id: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    """Metadata + handler descriptor for a declarative built-in tool."""

    name: str
    handler: Callable[[ToolContext], str]
    safe: bool = False
    cacheable: bool = False


_REGISTRY: dict[str, ToolSpec] = {}


def register_tool(
    name: str,
    *,
    safe: bool = False,
    cacheable: bool = False,
) -> Callable[[Callable[[ToolContext], str]], Callable[[ToolContext], str]]:
    """Register a tool handler with unified dispatch, safety, and cacheability metadata."""

    def _decorator(fn: Callable[[ToolContext], str]) -> Callable[[ToolContext], str]:
        _REGISTRY[name] = ToolSpec(
            name=name,
            handler=fn,
            safe=safe,
            cacheable=cacheable,
        )
        return fn

    return _decorator


def get_tool_spec(name: str) -> ToolSpec | None:
    """Return the registered `ToolSpec` for `name`, if any."""
    return _REGISTRY.get(name)


def get_tool_handler(name: str) -> Callable[[ToolContext], str] | None:
    """Return the registered handler callable for `name`, if any."""
    spec = _REGISTRY.get(name)
    return spec.handler if spec is not None else None


def list_registered_tools() -> list[str]:
    """Return sorted names of all declaratively registered tools."""
    return sorted(_REGISTRY.keys())


def get_safe_tool_names() -> frozenset[str]:
    """Return names of all registered tools marked `safe=True`."""
    return frozenset(name for name, spec in _REGISTRY.items() if spec.safe)


def get_cacheable_tool_names() -> frozenset[str]:
    """Return names of all registered tools marked `cacheable=True`."""
    return frozenset(name for name, spec in _REGISTRY.items() if spec.cacheable)
