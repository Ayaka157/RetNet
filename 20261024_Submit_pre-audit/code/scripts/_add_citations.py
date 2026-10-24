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


#: 参考文献小节的标题。``refs_md()`` 默认写英文 "References"，但旧守卫只查
#: 中文 "## 参考文献" —— 于是每次运行都再追加一份参考文献表，模块文档声称的
#: “重复执行是幂等的”并不成立（docs/02 自己已经有一节 "## References"）。
#: 两种标题都认，避免旧文档被重复追加。
_REF_HEADINGS = ("## References", "## 参考文献")


def _needs_references(text: str) -> bool:
    return not any(h in text for h in _REF_HEADINGS)


def _inside_fence(text: str, pos: int) -> bool:
    """``pos`` 之前是否有未闭合的围栏（按行统计 ``` 的奇偶）。"""
    fences = sum(1 for ln in text[:pos].splitlines() if ln.lstrip().startswith("```"))
    return fences % 2 == 1


def _safe_insert(text: str, pos: int, floor: int = 0) -> int:
    """把插入点挪出**围栏代码块**（P2-4）。

    旧实现直接把引用插在“小节最后一个非空字符之后”。如果小节以未闭合/
    刚打开的 ```python 结尾，插入点就落在代码块内部 —— docs/02 就出现过
    “```python / 空行 / （参 [03]）/ # S1 ...”这种被引用标记切开的伪代码，
    渲染成散文，py 语法也坏了。

    规则：统计 ``floor``（小节起点）到 ``pos`` 之间的围栏行；奇数说明还在
    围栏里，就把插入点移到那段围栏的**开头之前**（引用落在代码块前面，读起来
    也是对的）。闭合的围栏（偶数）不受影响。

    只扫小节内部而不是整篇文档：前一小节若有未闭合围栏，整篇扫描会把后一
    小节的引用也挪到前一个围栏之前（引用跑到别的小节，重复执行还会叠加）。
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
    """把引用作为**独立一行**插到 ``pos``，避免和围栏首行粘在一起（P2-4）。

    当 ``pos`` 被 ``_safe_insert`` 挪到围栏行首时，``text[pos]`` 是反引号；
    旧调用方无条件拼 ``"\\n\\n" + line``，于是得到
    ``（参 [03]）```python``，围栏计数变奇数、代码块整段不渲染。这里在插入
    内容后按需补一个换行：插入点本来就是行首时补，行尾（下一个字符已是
    ``\\n``，或已到 EOF）不补。
    """
    tail = "" if pos >= len(text) or text[pos] == "\n" else "\n"
    return text[:pos] + "\n\n" + line + tail + text[pos:]


def _section_end(text: str, start: int, level: int = 3,
                 separators: bool = False) -> int:
    """小节结束位置：围栏之外的第一个同级/更高级标题（可选 ``---`` 分隔符）。

    2026-10-24（P2-4 残留）：旧实现用 ``re.search("^### ")`` 扫整段文本，
    ```python 代码块里的 ``# S1 ...`` 也被当成标题。docs/02 §6 的结束点因此
    落在围栏的下一行，引用插入点被挪到围栏前，再和围栏粘成一行。这里逐行
    扫描并跟踪围栏状态，围栏内的标题一律不算。

    ``separators=True`` 时 ``---`` 也算小节结束（docs/00 的排版）；
    ``level`` 是锚点自身的标题级别，同级或更高级的标题结束本节。
    """
    line_end = text.find("\n", start)
    if line_end < 0:
        return len(text)
    cursor = line_end + 1                 # 从锚点行的下一行开始扫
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
