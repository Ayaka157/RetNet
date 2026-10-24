"""P2-4：引用插入器必须识别围栏代码块，且入口点必须在**当前文档**上跑得通。

旧 `_add_citations.py` 把“（参 [03]）”插在小节最后一个非空字符之后。
当小节以未闭合的 ```python 结尾时，插入点落在代码块内部 —— docs/02 里就出现过
“```python / 空行 / （参 [03]）/ # S1 ...”这种被引用标记切开的伪代码，
渲染成散文、py 语法也坏了。

围栏修复之后还有一个残留：DOC00/DOC02 仍指向改名前的
``docs/00_错误总表.md`` / ``docs/02_续训恢复计划_220元.md``，MAP00 的锚点
也还是旧版单 ID 标题。于是脚本第一步就 ``找不到小节``。这里同时守住
**路径存在**与**每个锚点存在**，并真的跑一次入口点。

2026-10-24（第二轮审计）暴露了两个更深的缺陷，下面每个用例都对准其中一个：

* 小节结束点用 ``re.search("^### ")`` 扫全文，```python 里的 ``# S1 ...``
  被当成标题 —— docs/02 §6 因此结束在围栏的下一行，引用被挪到围栏前再粘成
  ``（参 [03]）```python``。修法是逐行扫描并跟踪围栏状态（``_section_end``）。
* 调用方插入 ``"\\n\\n" + line`` 时没有处理“插入点是围栏行首”的情况。
  修法是统一的 ``_insert_citation``：下一个字符不是换行就补一个。
* 参考文献守卫查中文 ``## 参考文献``，而 ``refs_md()`` 写的是 ``## References``，
  于是每次运行都再追加一份参考文献表。修法是两种标题都认。
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import _add_citations as AC  # noqa: E402
from _add_citations import _safe_insert  # noqa: E402


def _fence_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.lstrip().startswith("```")]


def test_open_fence_moves_insert_point_before_the_fence():
    text = "## 1. 小节\n\n正文。\n\n```python\n# S1 停机规则\nif x:\n    pass\n"
    before = _safe_insert(text, len(text), floor=text.index("##"))
    # 插入点即围栏起点：引用落在代码块“之前”而不是内部
    assert before <= text.index("```python"), before
    new = AC._insert_citation(text, before, "（参 [03]）")
    assert new.index("（参 [03]）") < new.index("```python")
    # 引用与围栏之间必须有换行，否则围栏计数变奇数、代码块不渲染
    assert not re.search(r"（参 .*```", new)
    assert _fence_lines(new) == _fence_lines(text)
    assert "\n```python\n" in new
    # 标记之后代码块仍然完整
    assert new.rstrip().endswith("pass")


def test_insert_citation_never_glues_to_a_fence():
    text = "## 1. 小节\n\n正文。\n\n```python\nx = 1\n"
    pos = text.index("```python")
    new = AC._insert_citation(text, pos, "（参 [03]）")
    lines = new.splitlines()
    assert lines.count("（参 [03]）") == 1
    assert any(ln.startswith("```python") for ln in lines)
    assert not any(re.search(r"（参 .*```", ln) for ln in lines)


def test_closed_fence_keeps_insert_point():
    text = "## 1. 小节\n\n```python\nx = 1\n```\n\n正文结束。\n"
    assert _safe_insert(text, len(text.rstrip()), floor=text.index("##")) == len(text.rstrip())


def test_no_fence_is_unchanged():
    text = "## 1. 小节\n\n只有正文。\n"
    assert _safe_insert(text, len(text.rstrip())) == len(text.rstrip())


def test_section_end_ignores_headings_inside_a_fence():
    """```python 里的 ``# ...`` / ``## ...`` 不是标题（revert-red）。"""
    text = ("## 5. Section\n\nprose\n\n```python\n# not a heading\n"
            "## also code\n```\n\ntail after the block\n\n## 6. Real next\n")
    start = text.index("## 5.")
    end = AC._section_end(text, start, level=2)
    block = text[start:end]
    assert block.rstrip().endswith("tail after the block"), block
    assert "Real next" not in block


def test_section_end_stops_at_the_separator_outside_a_fence():
    """docs/00 的 ``---`` 分隔符也必须跳过围栏内的内容。"""
    text = ("### E01 Growth\n\nprose\n\n```python\n### not a heading\n```\n\n"
            "tail\n\n---\n\n### E05 Next\n")
    start = text.index("### E01")
    end = AC._section_end(text, start, level=3, separators=True)
    block = text[start:end]
    assert block.rstrip().endswith("tail"), block
    assert "E05" not in block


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
    assert _fence_lines(text) == ["```python", "```"]


def test_add_00_ignores_a_heading_inside_a_fence(tmp_path, monkeypatch):
    """旧 ``_section_end`` 会把围栏里的 ``###`` 当成下一个小节（revert-red）。"""
    doc = tmp_path / "00.md"
    doc.write_text("### E01–E04 Growth\n\n正文。\n\n```python\n### not a heading\n```\n\n"
                   "tail after the block\n\n---\n\n### E05 Next\n\n正文2\n",
                   encoding="utf-8")
    monkeypatch.setattr(AC, "DOC00", doc)
    monkeypatch.setattr(AC, "MAP00", [("### E01–E04", ["07"])])
    AC.add_00()
    text = doc.read_text(encoding="utf-8")
    assert text.index("（参 [07]）") > text.index("tail after the block")
    assert text.index("（参 [07]）") < text.index("### E05 Next")
    assert _fence_lines(text) == ["```python", "```"]


def test_add_02_runs_on_a_minimal_document(tmp_path, monkeypatch):
    doc = tmp_path / "02.md"
    doc.write_text("## 0. Start\n\n正文。\n\n## 1. Next\n\n正文2\n", encoding="utf-8")
    monkeypatch.setattr(AC, "DOC02", doc)
    monkeypatch.setattr(AC, "MAP02", [("## 0.", ["01"])])
    AC.add_02()
    text = doc.read_text(encoding="utf-8")
    assert "（参 [01]）" in text
    assert text.index("（参 [01]）") < text.index("## 1. Next")


def test_add_02_places_the_citation_after_a_closed_fence_and_is_idempotent(
        tmp_path, monkeypatch):
    """围栏里的 ``#``/``##`` 不能截断小节；重复执行不得追加第二份参考文献。"""
    doc = tmp_path / "02.md"
    doc.write_text("## 0. Start\n\nprose\n\n```python\n# not a heading\n"
                   "## also code\n```\n\ntail after the block\n\n## 1. Next\n\nend\n",
                   encoding="utf-8")
    monkeypatch.setattr(AC, "DOC02", doc)
    monkeypatch.setattr(AC, "MAP02", [("## 0.", ["01"])])
    AC.add_02()
    text = doc.read_text(encoding="utf-8")
    assert text.index("（参 [01]）") > text.index("tail after the block")
    assert text.index("（参 [01]）") < text.index("## 1. Next")
    assert _fence_lines(text) == ["```python", "```"]
    assert text.count("（参 [01]）") == 1
    assert text.count("## References") == 1
    AC.add_02()
    assert doc.read_text(encoding="utf-8") == text, "第二次运行不是幂等的"


def test_add_02_on_the_shipped_plan_keeps_every_fence(tmp_path, monkeypatch):
    """P2-4 验收：在 docs/02 的副本上跑入口点，围栏与段落都不能被破坏。

    旧行为在这一步把 §6 的引用插到围栏前并粘成 ``（参 [03]）```python``，
    围栏行数从 12 变 11；即使只补换行、不修小节结束点，引用也会落在代码块
    之前而不是整个小节之后。这里两条都断言。
    """
    src = AC.DOC02
    copy = tmp_path / "02.md"
    shutil.copy2(src, copy)
    monkeypatch.setattr(AC, "DOC02", copy)
    before = copy.read_text(encoding="utf-8")
    fences_before = _fence_lines(before)
    assert len(fences_before) == 12 and len(fences_before) % 2 == 0

    AC.add_02()
    text = copy.read_text(encoding="utf-8")
    assert _fence_lines(text) == fences_before, "围栏被引用插入破坏"
    assert not any(re.search(r"（参 .*```", ln) for ln in text.splitlines())
    for m in re.finditer(r"^（参 ", text, re.M):
        fences = sum(1 for ln in text[:m.start()].splitlines()
                     if ln.lstrip().startswith("```"))
        assert fences % 2 == 0, "引用被插进了代码围栏"
    citations = [ln for ln in text.splitlines() if ln.startswith("（参 ")]
    assert len(citations) == len(AC.MAP02), f"每个小节应恰好一条引用：{citations}"

    # §6 的真实结束点在表格之后；引用必须跟在整个小节后面，而不是代码块之前
    s6 = text.index(AC.MAP02[-1][0])
    pos6 = text.index(AC._line(AC.MAP02[-1][1]), s6)
    assert "| S8 plan |" in text[s6:pos6], "引用仍被插到 §6 的代码块之前"

    AC.add_02()
    assert copy.read_text(encoding="utf-8") == text, "第二次运行不是幂等的"
