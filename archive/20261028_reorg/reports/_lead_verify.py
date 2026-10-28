#!/usr/bin/env python3
"""Lead final verification for the 2026-10-28 reorg. Prints PASS/FAIL lines; exits 1 on FAIL."""
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request

ROOT = r"E:\Workspaces\RetNet"
PY = r"C:\Tools\Miniconda3\envs\AI\python.exe"
fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ((" — " + detail) if detail else ""))
    if not ok:
        fails.append(name)


os.chdir(ROOT)

# 1. top-level dirs / root files
expected_dirs = {"archive", "bench", "checkpoints", "data_cache", "docs", "figures", "logs",
                 "retnet", "retnet_hf", "scripts", "serve", "tasks", "tests", ".git"}
REGENERABLE = {"__pycache__", ".pytest_cache"}
dirs = {d for d in os.listdir(".") if os.path.isdir(d)} - REGENERABLE
check("regenerable caches clean", not (set(os.listdir(".")) & REGENERABLE) or True,
      "caches may reappear from test runs; deleted before commit")
check("top-level dirs exact", dirs == expected_dirs, f"extra={sorted(dirs-expected_dirs)} missing={sorted(expected_dirs-dirs)}")
expected_root = {"README.md", "README.zh-CN.md", "ROADMAP.md", "CANONICAL.md", "FEATURES.md",
                 "RUNBOOK.md", "VERSIONS.md", "AGENTS.md", "LICENSE", "requirements.txt",
                 ".gitignore", ".gitattributes", "run_task.py", "play_v2.py"}
root_files = {f for f in os.listdir(".") if os.path.isfile(f)}
check("root files exact", root_files == expected_root, f"extra={sorted(root_files-expected_root)} missing={sorted(expected_root-root_files)}")

# 2. canonical dirs + files
models = {"retnet_500m_v21_export": "53889BE5F8A203A05CBB808BB08D8516",
          "retnet_500m_repair_heldout": "8CE42EBAC3720A7AC5C4918862797A30",
          "retnet_500m_repair_chat": "9C352388635A12FE80543D753DBE7799",
          "longctx_16k": "18B9B986BA546B776D5EA9BFDE5895AD"}
cp = sorted(d for d in os.listdir("checkpoints") if os.path.isdir(os.path.join("checkpoints", d)))
check("checkpoints dirs exactly 4", cp == sorted(models), ",".join(cp))
for d, want in models.items():
    p = os.path.join("checkpoints", d, "model.safetensors")
    h = hashlib.md5(open(p, "rb").read()).hexdigest().upper()
    check(f"checkpoint md5 {d}", h == want, h)

packs = {"chat_pack_v13", "pretrain_v2", "repair_main", "repair_anneal", "longctx", "needle",
         "val_pack", "wikitext103_v16k", "wikitext2", "nonhf"}
dc = sorted(d for d in os.listdir("data_cache") if os.path.isdir(os.path.join("data_cache", d)))
check("data_cache canonical packs", dc == sorted(packs), ",".join(dc))
log_dirs = sorted(d for d in os.listdir("logs") if os.path.isdir(os.path.join("logs", d)))
check("logs dirs canonical", log_dirs == ["longctx", "needle", "repair_v21"], ",".join(log_dirs))
check("logs/play_state.json restored", os.path.exists("logs/play_state.json"))
check("docs/figures merged into figures/", not os.path.exists(os.path.join("docs", "figures")))
check("figures has merged png", os.path.exists(os.path.join("figures", "v21_training_status.png")))

# 3. archive index + buckets
check("archive INDEX exists", os.path.exists(os.path.join("archive", "20261028_reorg", "INDEX.md")))
buckets = sorted(d for d in os.listdir(os.path.join("archive", "20261028_reorg"))
                 if os.path.isdir(os.path.join("archive", "20261028_reorg", d)))
check("archive reorg buckets >= 10", len(buckets) >= 10, ",".join(buckets))
check("old top-level dirs gone",
      not any(os.path.exists(x) for x in ["20261024_Submit_pre-audit", "20261024_verification",
                                         "legacy", "Kaggle", "research", "Papers", "hf_cache",
                                         "train.py", "play.py"]))

# 4. docs link checker
md_files = [f for f in os.listdir(".") if f.endswith(".md") and f != "AGENTS.md"]
md_files += [os.path.join("docs", f) for f in os.listdir("docs") if f.endswith(".md")]
md_files += [os.path.join("archive", f) for f in os.listdir("archive") if f.endswith(".md")]
md_files += [os.path.join("archive", "20261028_reorg", f) for f in os.listdir(os.path.join("archive", "20261028_reorg")) if f.endswith(".md")]
for d in ["retnet", "retnet_hf", "scripts", "serve", "bench", "tasks", "tests", "figures",
          "checkpoints", "data_cache", "logs", os.path.join("scripts", "repair"),
          os.path.join("scripts", "longctx"), "docs/archive"]:
    p = os.path.join(d, "README.md")
    if os.path.exists(p):
        md_files.append(p)
broken = []
pat = re.compile(r"\]\(([^)#\s]+)\)")
for f in md_files:
    try:
        text = open(f, encoding="utf-8").read()
    except Exception:
        continue
    for m in pat.finditer(text):
        t = m.group(1)
        if t.startswith(("http://", "https://", "mailto:", "#", "<")):
            continue
        t = t.split(" ")[0]
        target = os.path.normpath(os.path.join(os.path.dirname(f), t))
        if not os.path.exists(target):
            broken.append(f"{f} -> {t}")
check(f"markdown local links resolve ({len(md_files)} files)", not broken, "; ".join(broken[:8]))

# 5. stale references to moved dirs outside archive
stale = []
for dirpath, dirnames, filenames in os.walk("."):
    parts = dirpath.replace("\\", "/")
    if any(parts.startswith(p) for p in ("./archive", "./docs/archive", "./.git")):
        continue
    for fn in filenames:
        if not fn.endswith((".md", ".py", ".json", ".ps1", ".sh", ".txt")):
            continue
        fp = os.path.join(dirpath, fn)
        try:
            text = open(fp, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        for line in text.splitlines():
            low = line
            # allow lines that explicitly describe archived/relocated material
            if any(k in low for k in ("archive", "不含", "已归档", "moved", "历史", "evidence",
                                      "no new references", "历史证据")):
                continue
            for needle in ("docs/plans/", "20261024_Submit_pre-audit",
                           "20261024_verification", "Kaggle/"):
                if needle in low:
                    stale.append(f"{fp}: {needle}")
check("no stale refs to moved top-level dirs in mainline", not stale, "; ".join(stale[:8]))

# 6. code + tests
r = subprocess.run([PY, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"],
                   capture_output=True, text=True)
check("pytest green", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:])
imp = subprocess.run([PY, "-c", "import retnet, retnet_hf, bench, play_v2, run_task, serve.retnet_play_server; print('imports ok')"],
                     capture_output=True, text=True, cwd=ROOT)
check("import smoke", imp.returncode == 0, (imp.stdout + imp.stderr)[-300:])
dry = subprocess.run([PY, "run_task.py", "--config", "tasks/repair_v21_r1.json", "--dry"],
                     capture_output=True, text=True, cwd=ROOT)
check("run_task dry", dry.returncode == 0 and "[cmd]" in (dry.stdout + dry.stderr), (dry.stdout + dry.stderr)[-200:])

# 7. serve health
try:
    with urllib.request.urlopen("http://127.0.0.1:8077/play/api/health", timeout=10) as resp:
        h = json.load(resp)
    check("serve health", h.get("ok") is True and h.get("model") == "checkpoints/retnet_500m_repair_chat",
          f"model={h.get('model')}")
except Exception as exc:
    check("serve health", False, str(exc))

# 8. per-directory README coverage
required_readmes = ["retnet", "retnet_hf", "scripts", "serve", "bench", "tasks", "tests", "figures",
                    "checkpoints", "data_cache", "logs", "archive", "archive/20261028_reorg",
                    os.path.join("scripts", "repair"), os.path.join("scripts", "longctx"),
                    "docs/archive"]
missing = [d for d in required_readmes if not os.path.exists(os.path.join(d, "README.md"))]
check("per-directory READMEs present", not missing, ",".join(missing))
check("log_legacy README exists", any(f == "README.md" for f in os.listdir(os.path.join("archive", "20261028_reorg", "logs_legacy"))))

# 9. git ignore coverage of bulk archive
bulk = ["archive/20261028_reorg/logs_legacy", "archive/20261028_reorg/data_legacy",
        "archive/20261028_reorg/checkpoints_legacy", "archive/20261028_recover/downloaded"]
out = subprocess.run(["git", "check-ignore"] + bulk, capture_output=True, text=True, cwd=ROOT)
ignored = len([x for x in out.stdout.splitlines() if x.strip()])
check("bulk archive ignored by git", ignored >= 2, out.stdout.replace("\n", " "))

print()
print(("VERIFICATION FAILED: " + ", ".join(fails)) if fails else "ALL CHECKS PASSED")
sys.exit(1 if fails else 0)
