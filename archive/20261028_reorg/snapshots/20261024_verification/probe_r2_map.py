"""Where does _safe_insert land for each shipped anchor, and which fences stay open?"""
import sys
from pathlib import Path

SNAP = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit")
sys.path.insert(0, str(SNAP / "code" / "scripts"))
import _add_citations as AC


def fence_lines(text):
    return [(i, ln) for i, ln in enumerate(text.splitlines()) if ln.lstrip().startswith("```")]


for name, doc, table in (("00", AC.DOC00, AC.MAP00), ("02", AC.DOC02, AC.MAP02)):
    text = doc.read_text(encoding="utf-8")
    print(f"=== docs/{name}: {len(fence_lines(text))} fence lines, parity={len(fence_lines(text)) % 2}")
    for anchor, _refs in table:
        start = text.find(anchor)
        if name == "00":
            end = AC._section_end(text, start)
        else:
            level = len(anchor) - len(anchor.lstrip("#"))
            import re
            m = re.compile(r"^#{1,%d} " % level, re.M).search(text, start + len(anchor))
            end = m.start() if m else len(text)
        chunk = text[start:end].rstrip()
        pos = start + len(chunk)
        ins = AC._safe_insert(text, pos)
        line_no = text[:ins].count("\n") + 1
        # fence state at the section start
        pre = [ln for ln in text[:start].splitlines() if ln.lstrip().startswith("```")]
        print(f"  {anchor!r:16} start=L{text[:start].count(chr(10))+1:<4} end=L{text[:end].count(chr(10))+1:<4} "
              f"insert=L{line_no:<4} moved={'YES' if ins != pos else 'no ':3} "
              f"before_anchor={ins < start} fences_before_anchor={len(pre)} "
              f"next_line={text[ins:ins+18].splitlines()[0] if ins < len(text) else '<EOF>'!r}")
