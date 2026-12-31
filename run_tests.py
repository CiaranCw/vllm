"""Run the offload suites from a checkout without unrelated model test imports."""

import ast
import sys
import tempfile
import types
from pathlib import Path

import pytest
from vllm.v1.kv_offload.cpu import shared_offload_region

fixtures = types.ModuleType("upstream_log_fixtures")
fixtures.pytest = pytest
tree = ast.parse(Path("tests/conftest.py").read_text())
tree.body = [
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in {"caplog_vllm", "temporary_enable_log_propagate"}
]
assert len(tree.body) == 2
exec(compile(tree, "tests/conftest.py", "exec"), vars(fixtures))  # noqa: S102
with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as shm:
    if sys.platform == "darwin":
        shared_offload_region.SHM_PATH = shm
    raise SystemExit(
        pytest.main(
            ["--confcutdir=tests/v1/kv_offload", "-q", "--tb=short", *sys.argv[1:]],
            plugins=[fixtures],
        )
    )
