"""Round-3 independent probe for R2: report the fence state of a document."""
import hashlib
import json
import re
import sys
from pathlib import Path

p = Path(sys.argv[1])
text = p.read_text(encoding="utf-8")
lines = text.splitlines()
fences = [ln for ln in lines if ln.lstrip().startswith("```")]
glued = [ln for ln in lines if re.search(r"（参 .*```", ln)]
citations = [ln for ln in lines if ln.startswith("（参 ")]
info = {
    "file": p.name,
    "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    "bytes": len(text.encode("utf-8")),
    "fences": len(fences),
    "fence_parity_even": len(fences) % 2 == 0,
    "glued_lines": glued,
    "citation_count": len(citations),
    "citations": citations,
    "references_heading_count": text.count("## References"),
    "chinese_references_count": text.count("## 参考文献"),
    "ends_with_newline": text.endswith("\n"),
}
odd_parity_citations = []
for m in re.finditer(r"^（参 ", text, re.M):
    n = sum(1 for ln in text[:m.start()].splitlines() if ln.lstrip().startswith("```"))
    if n % 2:
        odd_parity_citations.append(text[m.start():text.find("\n", m.start())])
info["citations_at_odd_fence_parity"] = odd_parity_citations
if "| S8 plan |" in text:
    s6 = text.index("## 6.")
    pos = text.find("（参 [03]）", s6)
    info["s6_citation"] = None if pos < 0 else {
        "after_s8_row": text.index("| S8 plan |", s6) < pos,
        "before_next_heading": pos < text.index("## 7.", s6) if "## 7." in text[s6:] else None,
    }
print(json.dumps(info, ensure_ascii=False, indent=1))
