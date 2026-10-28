"""P2-4: the citation inserter must understand fenced code blocks, and the entry points
must work on the **current** documents.

The old `_add_citations.py` inserted "（参 [03]）" after the last non-empty character
of a section. When a section ended with an unclosed ```python block, the insertion
point fell inside the code - docs/02 contained "```python / blank line / （参 [03]）/
# S1 ...", which rendered the pseudo-code as prose and broke its Python syntax.

After the fence fix there was another residual: DOC00/DOC02 still pointed at the
pre-rename ``docs/00_错误总表.md`` / ``docs/02_续训恢复计划_220元.md``, and MAP00 used
the old single-ID headings. The script therefore exited at its first step with
``找不到小节``. These tests cover **path existence** and **every anchor**, and run the
real entry points.

The 2026-10-24 second-round audit exposed two deeper defects; each test below targets
one of them:

* The section end was found with ``re.search("^### ")`` over the whole text, so a
  ``# S1 ...`` comment inside a ```python block counted as a heading. docs/02 §6
  therefore ended at the line after the fence opener, the citation was moved in front
  of the fence, and the two were glued into ``（参 [03]）```python``. The fix scans
  line by line and tracks the fence state (``_section_end``).
* Callers inserted ``"\\n\\n" + line`` without handling "the insertion point is a
  fence line start". The fix is the shared ``_insert_citation``: add a newline when
  the next character is not one.
* The reference-section guard looked for the Chinese ``## 参考文献``, while
  ``refs_md()`` writes ``## References``, so every run appended another table. The
  fix accepts both headings.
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
    text = "## 1. Section\n\nbody.\n\n```python\n# S1 stop rule\nif x:\n    pass\n"
    before = _safe_insert(text, len(text), floor=text.index("##"))
    # The insertion point is the fence start: the citation lands before the code,
    # not inside it.
    assert before <= text.index("```python"), before
    new = AC._insert_citation(text, before, "（参 [03]）")
    assert new.index("（参 [03]）") < new.index("```python")
    # A newline must separate the citation and the fence, otherwise the fence count
    # becomes odd and the code block stops rendering.
    assert not re.search(r"（参 .*```", new)
    assert _fence_lines(new) == _fence_lines(text)
    assert "\n```python\n" in new
    # The code block is still complete after the marker.
    assert new.rstrip().endswith("pass")


def test_insert_citation_never_glues_to_a_fence():
    text = "## 1. Section\n\nbody.\n\n```python\nx = 1\n"
    pos = text.index("```python")
    new = AC._insert_citation(text, pos, "（参 [03]）")
    lines = new.splitlines()
    assert lines.count("（参 [03]）") == 1
    assert any(ln.startswith("```python") for ln in lines)
    assert not any(re.search(r"（参 .*```", ln) for ln in lines)


def test_closed_fence_keeps_insert_point():
    text = "## 1. Section\n\n```python\nx = 1\n```\n\nbody ends.\n"
    assert _safe_insert(text, len(text.rstrip()), floor=text.index("##")) == len(text.rstrip())


def test_no_fence_is_unchanged():
    text = "## 1. Section\n\nbody only.\n"
    assert _safe_insert(text, len(text.rstrip())) == len(text.rstrip())


def test_section_end_ignores_headings_inside_a_fence():
    """``# ...`` / ``## ...`` inside a ```python block are not headings (revert-red)."""
    text = ("## 5. Section\n\nprose\n\n```python\n# not a heading\n"
            "## also code\n```\n\ntail after the block\n\n## 6. Real next\n")
    start = text.index("## 5.")
    end = AC._section_end(text, start, level=2)
    block = text[start:end]
    assert block.rstrip().endswith("tail after the block"), block
    assert "Real next" not in block


def test_section_end_stops_at_the_separator_outside_a_fence():
    """The docs/00 ``---`` separator must also skip content inside a fence."""
    text = ("### E01 Growth\n\nprose\n\n```python\n### not a heading\n```\n\n"
            "tail\n\n---\n\n### E05 Next\n")
    start = text.index("### E01")
    end = AC._section_end(text, start, level=3, separators=True)
    block = text[start:end]
    assert block.rstrip().endswith("tail"), block
    assert "E05" not in block


def test_entry_points_target_the_current_documents():
    """Paths and anchors must match the current tree, or the entry point exits at step one."""
    assert AC.DOC00.is_file(), f"DOC00 points at a missing file: {AC.DOC00}"
    assert AC.DOC02.is_file(), f"DOC02 points at a missing file: {AC.DOC02}"
    text00 = AC.DOC00.read_text(encoding="utf-8")
    for anchor, _refs in AC.MAP00:
        assert anchor in text00, f"00 anchor is missing: {anchor!r}"
    text02 = AC.DOC02.read_text(encoding="utf-8")
    for anchor, _refs in AC.MAP02:
        assert anchor in text02, f"02 anchor is missing: {anchor!r}"


def test_add_00_runs_and_inserts_after_a_closed_fence(tmp_path, monkeypatch):
    doc = tmp_path / "00.md"
    doc.write_text("### E01–E04 Growth\n\nbody.\n\n```python\nx = 1\n```\n\n---\n\n"
                   "### E05 Next\n\nbody2\n", encoding="utf-8")
    monkeypatch.setattr(AC, "DOC00", doc)
    monkeypatch.setattr(AC, "MAP00", [("### E01–E04", ["07"])])
    AC.add_00()
    text = doc.read_text(encoding="utf-8")
    assert "（参 [07]）" in text
    assert text.index("（参 [07]）") > text.index("x = 1"), "citation was inserted into the code block"
    assert _fence_lines(text) == ["```python", "```"]


def test_add_00_ignores_a_heading_inside_a_fence(tmp_path, monkeypatch):
    """The old ``_section_end`` treated a fenced ``###`` as the next section (revert-red)."""
    doc = tmp_path / "00.md"
    doc.write_text("### E01–E04 Growth\n\nbody.\n\n```python\n### not a heading\n```\n\n"
                   "tail after the block\n\n---\n\n### E05 Next\n\nbody2\n",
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
    doc.write_text("## 0. Start\n\nbody.\n\n## 1. Next\n\nbody2\n", encoding="utf-8")
    monkeypatch.setattr(AC, "DOC02", doc)
    monkeypatch.setattr(AC, "MAP02", [("## 0.", ["01"])])
    AC.add_02()
    text = doc.read_text(encoding="utf-8")
    assert "（参 [01]）" in text
    assert text.index("（参 [01]）") < text.index("## 1. Next")


def test_add_02_places_the_citation_after_a_closed_fence_and_is_idempotent(
        tmp_path, monkeypatch):
    """``#``/``##`` inside a fence must not truncate the section; reruns must not append a second table."""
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
    assert doc.read_text(encoding="utf-8") == text, "the second run is not idempotent"


def test_add_02_on_the_shipped_plan_keeps_every_fence(tmp_path, monkeypatch):
    """P2-4 acceptance: run the entry point on a copy of docs/02; fences and placement must survive.

    The old behaviour turned §6's citation into ``（参 [03]）```python`` and reduced the
    fence lines from 12 to 11; even a newline-only patch would put the citation before
    the code block instead of after the whole section. This test asserts both.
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
    assert _fence_lines(text) == fences_before, "citation insertion broke the fences"
    assert not any(re.search(r"（参 .*```", ln) for ln in text.splitlines())
    for m in re.finditer(r"^（参 ", text, re.M):
        fences = sum(1 for ln in text[:m.start()].splitlines()
                     if ln.lstrip().startswith("```"))
        assert fences % 2 == 0, "citation was inserted inside a code fence"
    citations = [ln for ln in text.splitlines() if ln.startswith("（参 ")]
    assert len(citations) == len(AC.MAP02), f"one citation per section expected: {citations}"

    # §6's real end is after the table; the citation must follow the whole section,
    # not sit before its code block.
    s6 = text.index(AC.MAP02[-1][0])
    pos6 = text.index(AC._line(AC.MAP02[-1][1]), s6)
    assert "| S8 plan |" in text[s6:pos6], "citation still lands before §6's code block"

    AC.add_02()
    assert copy.read_text(encoding="utf-8") == text, "the second run is not idempotent"
