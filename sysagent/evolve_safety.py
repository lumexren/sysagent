"""Safety and blast-radius filters for SysAgent self-evolution."""

from __future__ import annotations

import ast
import difflib
from pathlib import Path
from typing import Any


PROTECTED_CORE_MODULES = {
    "safety.py",
    "evolve_safety.py",
    "evolve_patch.py",
    "storage.py",
    "storage_brain.py",
    "evolve.py",
    "server.py",
    "agent.py",
    "auth.py",
    "config.py",
    "tools.py",
}


def check_blast_radius(
    rel_name: str,
    original_content: str,
    new_content: str,
    protected_modules: set[str] | None = None,
) -> tuple[bool, str]:
    """Reject oversized deletions on core modules to prevent accidental gutting."""
    protected = protected_modules if protected_modules is not None else PROTECTED_CORE_MODULES
    orig_lines = original_content.splitlines()
    new_lines = new_content.splitlines()
    removed = sum(
        1
        for ln in difflib.unified_diff(orig_lines, new_lines, n=0)
        if ln.startswith("-") and not ln.startswith("---")
    )
    limit = (
        max(40, int(len(orig_lines) * 0.25))
        if rel_name in protected
        else max(80, int(len(orig_lines) * 0.45))
    )
    if removed > limit:
        return False, f"Blast-radius guard: removed {removed} lines > limit {limit} in {rel_name}"
    return True, "ok"


def build_codebase_call_graph(pkg_dir: Path | None = None) -> dict[str, dict[str, list[str]]]:
    """Parse sysagent/*.py via AST and build module import/reverse-dependency/symbol maps."""
    root = pkg_dir if pkg_dir is not None else Path(__file__).resolve().parent
    py_files = sorted(p for p in root.glob("*.py") if p.name != "__init__.py")
    known = {p.stem for p in py_files}
    graph: dict[str, dict[str, list[str]]] = {
        stem: {"imports": [], "imported_by": [], "symbols": []} for stem in known
    }

    for p in py_files:
        stem = p.stem
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        imports: list[str] = []
        symbols: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                symbols.append(node.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level and node.module:
                dep = node.module.split(".")[0]
                if dep in known and dep != stem and dep not in imports:
                    imports.append(dep)
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("sysagent."):
                dep = node.module.split(".")[1]
                if dep in known and dep != stem and dep not in imports:
                    imports.append(dep)
        graph[stem]["imports"] = sorted(imports)
        graph[stem]["symbols"] = symbols[:12]

    for stem, info in graph.items():
        for dep in info["imports"]:
            if dep in graph and stem not in graph[dep]["imported_by"]:
                graph[dep]["imported_by"].append(stem)
    for info in graph.values():
        info["imported_by"].sort()
    return graph


def analyze_module_impact(
    target: str,
    pkg_dir: Path | None = None,
    tests_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute direct/transitive module dependents and affected test files for a target module."""
    root = pkg_dir if pkg_dir is not None else Path(__file__).resolve().parent
    t_dir = tests_dir if tests_dir is not None else (root.parent / "tests")
    stem = Path(target).stem
    graph = build_codebase_call_graph(root)

    direct = list(graph.get(stem, {}).get("imported_by") or [])
    seen: set[str] = set(direct)
    queue = list(direct)
    while queue:
        cur = queue.pop(0)
        for nxt in graph.get(cur, {}).get("imported_by") or []:
            if nxt != stem and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    transitive = sorted(seen)

    watched = {stem, *direct}
    affected_tests: list[str] = []
    if t_dir.is_dir():
        for tf in sorted(t_dir.glob("test_*.py")):
            try:
                tree = ast.parse(tf.read_text(encoding="utf-8"))
            except Exception:
                continue
            hit = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("sysagent.") and alias.name.split(".")[1] in watched:
                            hit = True
                            break
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith("sysagent.") and node.module.split(".")[1] in watched:
                        hit = True
                    elif node.module == "sysagent":
                        for alias in node.names:
                            if alias.name in watched:
                                hit = True
                if hit:
                    break
            if hit:
                affected_tests.append(tf.name)

    return {
        "module": stem,
        "direct_dependents": direct,
        "transitive_dependents": transitive,
        "affected_tests": affected_tests,
    }
