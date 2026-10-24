"""P2-4：引用插入器必须识别围栏代码块，且入口点必须在**当前文档**上跑得通。

旧 `_add_citations.py` 把“（参 [03]）”插在小节最后一个非空字符之后。
当小节以未闭合的 ```python 结尾时，插入点落在代码块内部 —— docs/02 里就出现过
“```python / 空行 / （参 [03]）/ # S1 ...”这种被引用标记切开的伪代码，
渲染成散文、py 语法也坏了。

围栏修复之后还有一个残留：DOC00/DOC02 仍指向改名前的
``docs/00_错误总表.md`` / ``docs/02_续训恢复计划_220元.md``，MAP00 的锚点
也还是旧版单 ID 标题。于是脚本第一步就 ``找不到小节``。这里同时守住
**路径存在**与**每个锚点存在**，并真的跑一次入口点。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import _add_citations as AC  # noqa: E402
from _add_citations import _safe_insert  # noqa: E402


def test_open_fence_moves_insert_point_before_the_fence():
    text = "## 1. 小节\n\n正文。\n\n```python\n# S1 停机规则\nif x:\n    pass\n"
    before = _safe_insert(text, len(text))
    # 插入点即围栏起点：引用落在代码块“之前”而不是内部
    assert before <= text.index("```python"), before
    new = text[:before] + "\n\n（参 [03]）" + text[before:]
    assert new.index("（参 [03]）") < new.index("```python")
    # 标记之后代码块仍然完整
    assert new.rstrip().endswith("pass")


def test_closed_fence_keeps_insert_point():
    text = "## 1. 小节\n\n```python\nx = 1\n```\n\n正文结束。\n"
    assert _safe_insert(text, len(text.rstrip())) == len(text.rstrip())


def test_no_fence_is_unchanged():
    text = "## 1. 小节\n\n只有正文。\n"
    assert _safe_insert(text, len(text.rstrip())) == len(text.rstrip())


def test_entry_points_target_the_current_documents():
    """路径与锚点都要对得上当前树，否则入口点第一步就 SystemExit。"""
    assert AC.DOC00.is_file(), f"DOC00 指向不存在的文件：{AC.DOC00}"
    assert AC.DOC02.is_file(), f"DOC02 指向不存在的文件：{AC.DOC02}"
    text00 = AC.DOC00.read_text(encoding="utf-8")
    for anchor, _refs in AC.MAP00:
        assert anchor in text00, f"00 的锚点不存在：{anchor!r}"
    text02 = AC.DOC02.read_text(encoding="utf-8")
    for anchor, _refs in AC.MAP02:
        assert anchor in text02, f"02 的锚点不存在：{anchor!r}"


def test_add_00_runs_and_inserts_after_a_closed_fence(tmp_path, monkeypatch):
    doc = tmp_path / "00.md"
    doc.write_text("### E01–E04 Growth\n\n正文。\n\n```python\nx = 1\n```\n\n---\n\n"
                   "### E05 Next\n\n正文2\n", encoding="utf-8")
    monkeypatch.setattr(AC, "DOC00", doc)
    monkeypatch.setattr(AC, "MAP00", [("### E01–E04", ["07"])])
    AC.add_00()
    text = doc.read_text(encoding="utf-8")
    assert "（参 [07]）" in text
    assert text.index("（参 [07]）") > text.index("x = 1"), "引用插进了代码块"


def test_add_02_runs_on_a_minimal_document(tmp_path, monkeypatch):
    doc = tmp_path / "02.md"
    doc.write_text("## 0. Start\n\n正文。\n\n## 1. Next\n\n正文2\n", encoding="utf-8")
    monkeypatch.setattr(AC, "DOC02", doc)
    monkeypatch.setattr(AC, "MAP02", [("## 0.", ["01"])])
    AC.add_02()
    text = doc.read_text(encoding="utf-8")
    assert "（参 [01]）" in text
    assert text.index("（参 [01]）") < text.index("## 1. Next")
