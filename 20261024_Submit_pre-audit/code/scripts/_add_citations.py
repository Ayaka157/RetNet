"""给 docs/00 与 docs/02 加文内引用（按段），并在末尾附参考文献表。

01 与 00F1 由各自的生成器加引用，这个脚本只管手写文档，避免两套逻辑打架。
重复执行是幂等的：已有"（参 …）"的段落不会再加。

2026-10-24（P2-4 残留）：旧实现把 ``DOC00`` / ``DOC02`` 指向改名前的
``docs/00_错误总表.md`` / ``docs/02_续训恢复计划_220元.md``，并且 ``MAP00``
用的还是旧版 ``### E01 `` 这种单 ID 标题；重写后的 00 是
``### E01–E04 Growth Script`` 这样的合并小节。于是脚本在**当前树上第一步**
就 ``找不到小节`` —— 围栏感知的修复再正确也跑不到。现在：

* 文档根目录自动识别（主仓库 ``<root>/docs``，快照 ``<snapshot>/docs``）；
  可用 ``RETNET_DOC_ROOT`` 显式覆盖；
* 锚点改成当前 00/02 的真实标题；``test_doc_tools.py`` 会断言每个锚点
  都存在于真实文档里，避免下一次改名又把入口点弄死。
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent))
from _refs import refs_md  # noqa: E402


def _find_doc_root() -> Path:
    """``docs/`` 所在目录：显式环境变量优先，其次仓库根，最后快照根。"""
    env = os.environ.get("RETNET_DOC_ROOT")
    if env:
        return Path(env)
    for cand in (_THIS.parent.parent, _THIS.parent.parent.parent):
        if (cand / "docs" / "00_error_table.md").is_file():
            return cand
    return _THIS.parent.parent


ROOT = _find_doc_root()
DOC00 = ROOT / "docs" / "00_error_table.md"
DOC02 = ROOT / "docs" / "02_resume_plan_220cny.md"

#: 00：每个 E/N 小节末尾（以 --- 或下一个 ### 结束）加一行引用。
#: 键必须是当前 00 里**真实存在**的标题前缀；合并小节用合并后的标题。
MAP00 = [
    ("### E01–E04", ["07", "08", "09", "10"]),
    ("### E05", ["08", "09", "13"]),
    ("### E09–E11", ["16"]),
    ("### E12", ["16"]),
    ("### E16", ["01", "04"]),
    ("### N01", ["03"]),
    ("### N02 / N03", ["03"]),
]

#: 02：每个小节末尾（下一个同级或更高级标题之前）加一行引用。
MAP02 = [
    ("## 0.", ["01", "03"]),
    ("## 2.", ["07", "08", "09", "10", "13"]),
    ("### 3.1", ["16", "17"]),
    ("## 4.", ["15"]),
    ("## 5.", ["15"]),
    ("## 6.", ["03"]),
]


def _line(refs: list[str]) -> str:
    return "（参 " + "".join(f"[{r}]" for r in refs) + "）"


#: Heading of the reference section. ``refs_md()`` writes "## References", but the
#: old guard looked only for the Chinese "## 参考文献" - so every run appended
#: another reference table and the module's documented idempotency was false
#: (docs/02 already had a "## References" section). Accept both headings.
_REF_HEADINGS = ("## References", "## 参考文献")


def _needs_references(text: str) -> bool:
    """True when the document has no reference section yet."""
    return not any(h in text for h in _REF_HEADINGS)


def _inside_fence(text: str, pos: int) -> bool:
    """Whether ``pos`` falls inside an unclosed fence (odd number of ``` lines)."""
    fences = sum(1 for ln in text[:pos].splitlines() if ln.lstrip().startswith("```"))
    return fences % 2 == 1


def _safe_insert(text: str, pos: int, floor: int = 0) -> int:
    """Move the insertion point out of a **fenced code block** (P2-4).

    The old implementation inserted the citation after "the last non-empty
    character of the section". If the section ended with an unclosed/just-opened
    ```python block, the point fell inside the code, and docs/02 ended up with
    "```python / blank line / （参 [03]）/ # S1 ...": the marker split the
    pseudo-code, which then rendered as prose and broke the Python syntax.

    Rule: count fence lines between ``floor`` (the section start) and ``pos``; an
    odd count means the point is still inside a fence, so move it to the **start
    of that fence** (the citation lands before the code block, which also reads
    correctly). A closed fence (even count) is left alone.

    Only the section is scanned, not the whole document: if an earlier section
    had an unclosed fence, a whole-document scan would move a later section's
    citation in front of that earlier fence (into the wrong section, and
    repeated runs would stack more markers there).
    """
    lines = text[floor:pos].splitlines(keepends=True)
    fence_start = None
    inside = False
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith("```"):
            if not inside:
                fence_start = i
            inside = not inside
    if not inside or fence_start is None:
        return pos
    return floor + sum(len(x) for x in lines[:fence_start])


def _insert_citation(text: str, pos: int, line: str) -> str:
    """Insert the citation as its **own line** at ``pos``, never glued to a fence opener (P2-4).

    When ``_safe_insert`` moves ``pos`` to the start of a fence line, ``text[pos]``
    is a backtick. The old callers always concatenated ``"\\n\\n" + line`` and
    produced ``（参 [03]）```python``, which made the fence count odd and the code
    block stop rendering. This helper appends a newline when needed: at a line
    start it adds one; at a line end (next character already ``\\n``, or EOF) it
    does not.
    """
    tail = "" if pos >= len(text) or text[pos] == "\n" else "\n"
    return text[:pos] + "\n\n" + line + tail + text[pos:]


def _section_end(text: str, start: int, level: int = 3,
                 separators: bool = False) -> int:
    """End of a section: the first same-or-higher-level heading outside a fence (optional ``---``).

    2026-10-24 (P2-4 residual): the old implementation used
    ``re.search("^### ")`` over the whole text, so ``# S1 ...`` inside a
    ```python block was treated as a heading. docs/02 §6 therefore ended at the
    line after the fence opener, the citation was moved in front of the fence,
    and the two were glued onto one line. This scans line by line, tracks the
    fence state, and ignores every heading inside a fence.

    With ``separators=True``, ``---`` also ends the section (docs/00 layout);
    ``level`` is the anchor's own heading level, so a same-or-higher-level
    heading ends the section.
    """
    line_end = text.find("\n", start)
    if line_end < 0:
        return len(text)
    cursor = line_end + 1                 # scan from the line after the anchor
    if _inside_fence(text, cursor):
        raise SystemExit(
            f"小节锚点落在代码围栏内：{text[start:line_end].strip()!r}；"
            f"MAP00/MAP02 的锚点或文档本身有误，拒绝插入引用")
    inside = False
    offset = cursor
    for line in text[cursor:].splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```"):
            inside = not inside
        elif not inside:
            if separators and stripped.startswith("---"):
                return offset
            if re.match(r"^#{1,%d} " % level, line):
                return offset
        offset += len(line)
    return len(text)


def _missing(text: str, anchor: str, where: str) -> None:
    if anchor not in text:
        raise SystemExit(f"[{where}] 找不到小节 {anchor!r}：文档改名或标题变了，"
                         f"先更新 _add_citations.py 的锚点表")


def add_00() -> None:
    text = DOC00.read_text(encoding="utf-8")
    # 从后往前插，避免前面的插入改变后面小节的位置。
    anchors = sorted(MAP00, key=lambda kv: -text.find(kv[0]))
    for anchor, refs in anchors:
        _missing(text, anchor, "00")
        start = text.find(anchor)
        end = _section_end(text, start, level=3, separators=True)
        block = text[start:end]
        if "（参 " in block:
            continue
        chunk = block.rstrip()
        insert_at = _safe_insert(text, start + len(chunk), floor=start)
        text = _insert_citation(text, insert_at, _line(refs))
    if _needs_references(text):
        text = text.rstrip() + "\n\n---\n\n" + refs_md() + "\n"
    DOC00.write_text(text, encoding="utf-8")
    print("[00] 引用已写入")


def add_02() -> None:
    text = DOC02.read_text(encoding="utf-8")
    for anchor, refs in MAP02:
        _missing(text, anchor, "02")
        start = text.find(anchor)
        level = len(anchor) - len(anchor.lstrip("#"))
        end = _section_end(text, start, level=level)
        block = text[start:end]
        if "（参 " in block:
            continue
        # 插到该小节最后一个非空行之后，避免落在下一个标题的空行里；
        # 若末尾是代码围栏，_safe_insert 会挪到围栏之前（P2-4）。
        chunk = text[start:end].rstrip()
        insert_at = _safe_insert(text, start + len(chunk), floor=start)
        text = _insert_citation(text, insert_at, _line(refs))
    if _needs_references(text):
        text = text.rstrip() + "\n\n---\n\n" + refs_md() + "\n"
    DOC02.write_text(text, encoding="utf-8")
    print("[02] 引用已写入")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                       # noqa: BLE001
            pass
    add_00()
    add_02()
