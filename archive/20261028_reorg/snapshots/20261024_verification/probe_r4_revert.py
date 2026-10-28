"""Prove the P2-10 test is revert-red: unbounded dict and FIFO both fail it."""
import sys
import types
from pathlib import Path

import torch

SRC = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit\code\retnet_hf\retention_fast.py")
text = SRC.read_text(encoding="utf-8")


def load(src: str, name: str):
    mod = types.ModuleType(name)
    mod.__dict__["__name__"] = name
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


def run_assertions(mod) -> None:
    """Same body as the shipped test, against a candidate implementation."""
    mod._INDEX_CACHE.clear()
    for chunk in range(1, mod._INDEX_CACHE_MAX + 1):
        mod._index_tables(chunk, "cpu")
    assert len(mod._INDEX_CACHE) == mod._INDEX_CACHE_MAX
    first, second = (1, "cpu"), (2, "cpu")
    mod._index_tables(1, "cpu")
    mod._index_tables(mod._INDEX_CACHE_MAX + 1, "cpu")
    assert len(mod._INDEX_CACHE) == mod._INDEX_CACHE_MAX
    assert first in mod._INDEX_CACHE
    assert second not in mod._INDEX_CACHE


# 1) current implementation passes
run_assertions(load(text, "rf_current"))
print("current: PASS")

# 2) unbounded dict (eviction loop removed) must fail
while_src = """
    _INDEX_CACHE[key] = tables
    while len(_INDEX_CACHE) > _INDEX_CACHE_MAX:
        _INDEX_CACHE.popitem(last=False)          # 淘汰最久未用的
    return tables
"""
assert while_src in text
unbounded = text.replace(while_src, "\n    _INDEX_CACHE[key] = tables\n    return tables\n")
try:
    run_assertions(load(unbounded, "rf_unbounded"))
except AssertionError as exc:
    print("unbounded: FAILS as required ->", exc)
else:
    raise SystemExit("unbounded cache passed the test: it is vacuous")

# 3) FIFO (no move_to_end) must fail the LRU assertion
fifo = text.replace("        _INDEX_CACHE.move_to_end(key)\n", "")
assert fifo != text
try:
    run_assertions(load(fifo, "rf_fifo"))
except AssertionError as exc:
    print("fifo: FAILS as required ->", exc)
else:
    raise SystemExit("FIFO cache passed the LRU test: it is vacuous")
