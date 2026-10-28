"""Apply single-defect reverts to a scratch copy of the code tree (round-3 R3/R4).

Usage: python patch_reverts.py <scratch_code_dir> <mode>
mode: baseline | eos_prefix | lru_unbounded | lru_fifo
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])
mode = sys.argv[2]
data_py = root / "retnet_hf" / "data.py"
rf_py = root / "retnet_hf" / "retention_fast.py"

NEW_WINDOW = '''        if not self.shards:
            return
        per = max(1, sample // len(self.shards))
        width = max(1, per // self._BOUNDARY_WINDOWS)
        seen = 0
        for _p, arr, _n in self.shards:
            n = int(arr.shape[0])
            if n <= 0:
                continue
            span = max(0, n - width)
            starts = sorted({span * k // max(1, self._BOUNDARY_WINDOWS - 1)
                             for k in range(self._BOUNDARY_WINDOWS)})
            for off in starts:
                seg = np.asarray(arr[off:off + width])
                seen += int(seg.shape[0])
                if int((seg == 2).sum()) > 0:
                    return
            if seen >= sample:
                break
'''

OLD_PREFIX = '''        if not self.shards:
            return
        per = max(1, sample // len(self.shards))
        seen = 0
        for _p, arr, _n in self.shards:
            take = min(int(arr.shape[0]), per)
            if take <= 0:
                continue
            seg = np.asarray(arr[:take])
            seen += take
            if int((seg == 2).sum()) > 0:
                return
            if seen >= sample:
                break
'''

LRU_BOUND = '''    _INDEX_CACHE[key] = tables
    while len(_INDEX_CACHE) > _INDEX_CACHE_MAX:
        _INDEX_CACHE.popitem(last=False)          # 淘汰最久未用的
'''
LRU_UNBOUNDED = '''    _INDEX_CACHE[key] = tables
'''
TOUCH = '''        _INDEX_CACHE.move_to_end(key)
'''
TOUCH_NONE = '''        pass  # FIFO variant: no move_to_end
'''

if mode == "baseline":
    print("no patch")
elif mode == "eos_prefix":
    text = data_py.read_text(encoding="utf-8")
    assert text.count(NEW_WINDOW) == 1, f"window block count={text.count(NEW_WINDOW)}"
    data_py.write_text(text.replace(NEW_WINDOW, OLD_PREFIX), encoding="utf-8")
    print("patched _check_boundaries -> prefix scan")
elif mode == "citation_newline":
    ac_py = root / "scripts" / "_add_citations.py"
    text = ac_py.read_text(encoding="utf-8")
    new = '''    tail = "" if pos >= len(text) or text[pos] == "\\n" else "\\n"
    return text[:pos] + "\\n\\n" + line + tail + text[pos:]
'''
    old = '''    return text[:pos] + "\\n\\n" + line + text[pos:]
'''
    assert text.count(new) == 1, f"insert body count={text.count(new)}"
    ac_py.write_text(text.replace(new, old), encoding="utf-8")
    print("patched _insert_citation -> no trailing newline")
elif mode == "citation_regex_section_end":
    ac_py = root / "scripts" / "_add_citations.py"
    text = ac_py.read_text(encoding="utf-8")
    start = text.index("    line_end = text.find(\"\\n\", start)")
    end = text.index("\n\ndef _missing", start)
    old_body = '''    a = text.find("\\n---", start) if separators else -1
    m = re.search(r"^#{1,%d} " % level, text[start + 1:], re.M)
    b = start + 1 + m.start() if m else -1
    cands = [x for x in (a, b) if x >= 0]
    return min(cands) if cands else len(text)'''
    ac_py.write_text(text[:start] + old_body + text[end:], encoding="utf-8")
    print("patched _section_end -> old fence-unaware regex scan")
elif mode == "lru_unbounded":
    text = rf_py.read_text(encoding="utf-8")
    assert text.count(LRU_BOUND) == 1
    rf_py.write_text(text.replace(LRU_BOUND, LRU_UNBOUNDED), encoding="utf-8")
    print("patched _index_tables -> unbounded dict")
elif mode == "lru_fifo":
    text = rf_py.read_text(encoding="utf-8")
    assert text.count(TOUCH) == 1
    rf_py.write_text(text.replace(TOUCH, TOUCH_NONE), encoding="utf-8")
    print("patched _index_tables -> FIFO")
else:
    raise SystemExit(f"unknown mode {mode}")
