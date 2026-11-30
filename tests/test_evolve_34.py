import ast
import tempfile
from pathlib import Path
from unittest.mock import patch
from sysagent.evolve_ast import build_codebase_call_graph

with tempfile.TemporaryDirectory() as tmp:
    pdir = Path(tmp) / "pkg"
    pdir.mkdir()
    (pdir / "a.py").write_text("def foo():\n    return bar()\n", encoding="utf-8")
    (pdir / "b.py").write_text("def bar():\n    return 42\n", encoding="utf-8")
    orig_parse = ast.parse
    calls = []
    def counting_parse(*args, **kwargs):
        calls.append(1)
        return orig_parse(*args, **kwargs)
    with patch("sysagent.evolve_ast.ast.parse", side_effect=counting_parse):
        graph = build_codebase_call_graph(pkg_dir=pdir)
    assert len(calls) == 2, f"Expected 2 ast.parse calls for 2 files, got {len(calls)}"
    assert "bar" in graph["call_graph"]["a.py:foo"]
