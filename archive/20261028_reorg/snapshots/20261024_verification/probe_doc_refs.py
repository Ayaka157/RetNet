"""Round-3b doc/code cross-reference probe.

Extracts from the hand-written docs (00, 01, 02, 03, 04, README):
  * documented CLI flags vs flags appearing in code
  * documented code/config/doc paths vs files that exist
  * documented `file.py Lx–Ly` spans vs file bounds
  * documented test counts vs the measured suite
  * documented helper names (backticked) vs AST names
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "20261024_Submit_pre-audit"
CODE = ROOT / "code"
DOCS = ["docs/00_error_table.md", "docs/00F1_fix_matrix.md",
        "docs/01_function_reference.md", "docs/02_resume_plan_220cny.md",
        "docs/03_architecture_changes.md", "docs/04_math_and_loss.md", "README.md"]
MEASURED = {"passed": 120, "skipped": 4}
DATA_PREFIX = ("data_cache/", "checkpoints/", "hf_cache/", "logs/", "Papers/",
               "configs/tasks/")  # configs are checked separately (root-level)


def read(p):
    return (ROOT / p).read_text(encoding="utf-8")


def resolve(rel: str):
    rel = rel.replace("\\", "/").lstrip("./")
    for base in (ROOT, CODE, ROOT.parent, CODE.parent):
        p = base / rel
        if p.exists():
            return p
    return None


def py_names():
    names = set()
    for p in CODE.rglob("*.py"):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
    return names


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    texts = {p: read(p) for p in DOCS}

    # ---- flags -------------------------------------------------------------
    impl = set()
    for p in list(CODE.rglob("*.py")):
        t = p.read_text(encoding="utf-8", errors="replace")
        impl |= set(re.findall(r"""add_argument\(\s*["'](--[A-Za-z0-9][\w-]*)""", t))
        impl |= set(re.findall(r"""["'](--[A-Za-z0-9][\w-]*)["']""", t))
    documented = {}
    for p, t in texts.items():
        documented[p] = set(re.findall(r"--[A-Za-z][\w-]*", t))
    all_doc = set().union(*documented.values())
    missing = sorted(f for f in all_doc if f not in impl)
    print(f"[flags] documented={len(all_doc)} implemented={len(impl)} "
          f"documented-but-not-in-code={missing}")

    # ---- paths -------------------------------------------------------------
    path_re = re.compile(r"[\w./\\-]+\.(?:py|json|md|jsonl|npy|safetensors)")
    unresolved = {}
    for p, t in texts.items():
        for m in path_re.findall(t):
            cand = m.strip("`'\"()[],;")
            if cand.startswith(DATA_PREFIX) or "/" not in cand:
                continue
            if resolve(cand) is None:
                unresolved.setdefault(cand, set()).add(p)
    print(f"[paths] unresolved code/doc paths: {len(unresolved)}")
    for k, v in sorted(unresolved.items())[:20]:
        print("   ", k, "<-", ",".join(sorted(v)))

    # ---- line spans in the hand-written docs -------------------------------
    span_re = re.compile(r"`([\w./-]+\.py)`[^\n`]{0,12}`L(\d+)(?:[–-]L?(\d+))?`")
    bad_spans, checked = [], 0
    for p, t in texts.items():
        if p.startswith("docs/01") or p.startswith("docs/00F1"):
            continue  # verify.py A/E already checks these spans
        for m in span_re.finditer(t):
            f, a, b = m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))
            src = resolve(f)
            if src is None:
                bad_spans.append((p, f, a, b, "file unresolved"))
                continue
            n = len(src.read_text(encoding="utf-8", errors="replace").splitlines())
            checked += 1
            if not (1 <= a <= b <= n):
                bad_spans.append((p, f, a, b, f"out of bounds (file has {n} lines)"))
    print(f"[spans] hand-written doc spans checked={checked} bad={bad_spans}")

    # ---- test counts -------------------------------------------------------
    counts = {}
    for p, t in texts.items():
        for m in re.finditer(r"(\d+)\s+passed\s*[,/]?\s*(\d+)?\s*skipped", t):
            counts.setdefault((int(m.group(1)), int(m.group(2) or 0)), set()).add(p)
        for m in re.finditer(r"(\d+)\s+passed", t):
            if int(m.group(1)) != MEASURED["passed"]:
                counts.setdefault((int(m.group(1)), None), set()).add(p)
    print(f"[tests] measured={MEASURED}; claims={ {k: sorted(v) for k, v in counts.items()} }")

    # ---- referenced docs ---------------------------------------------------
    refs = set()
    for p, t in texts.items():
        refs |= set(re.findall(r"docs/\d{2}[A-Za-z0-9_]*\.md", t))
    missing_docs = sorted(r for r in refs if not (ROOT / r).exists())
    print(f"[docs] referenced docs={len(refs)} missing={missing_docs}")

    # ---- named helpers -----------------------------------------------------
    names = py_names()
    syms = {}
    for p, t in texts.items():
        if p.startswith("docs/01") or p.startswith("docs/00F1"):
            continue  # generated references are covered by AST checks
        for m in re.findall(r"`([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\(\)?`", t):
            final = m.split(".")[-1]
            if final not in names:
                syms.setdefault(m, set()).add(p)
    print(f"[symbols] backticked names not found by AST: {len(syms)}")
    for k, v in sorted(syms.items())[:25]:
        print("   ", k, "<-", ",".join(sorted(v)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
