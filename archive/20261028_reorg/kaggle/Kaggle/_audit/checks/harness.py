"""Shared harness: exec the notebook's cell-4 model code with a torch_xla stub.

Read-only w.r.t. the notebooks.  Everything this helper writes stays under
Kaggle/_audit/.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

KAGGLE = Path(r"E:\Workspaces\RetNet\Kaggle")
CELL1 = KAGGLE / "_extract" / "202610011026.ipynb.cell1.py"
CELL4 = KAGGLE / "_extract" / "202610011026.ipynb.cell4.py"
MODEL_DIR = KAGGLE / "archived" / "retnet_272m_init_weights" / "retnet_272m_rp"


def stub_torch_xla(monkeypatch_checkpoint=None):
    """torch_xla is TPU-only; stub the two symbols cell 4 imports."""
    if "torch_xla" in sys.modules:
        return
    xla = types.ModuleType("torch_xla")
    utils = types.ModuleType("torch_xla.utils")
    ckpt = types.ModuleType("torch_xla.utils.checkpoint")
    if monkeypatch_checkpoint is None:
        ckpt.checkpoint = lambda fn, *a, **kw: fn(*a, **kw)
    else:
        ckpt.checkpoint = monkeypatch_checkpoint
    utils.checkpoint = ckpt
    xla.utils = utils
    xla.device = lambda *a, **kw: None
    # transformers probes torch_xla with importlib.util.find_spec
    import importlib.machinery
    xla.__spec__ = importlib.machinery.ModuleSpec("torch_xla", loader=None)
    xla.__version__ = "2.7.0"
    sys.modules["torch_xla"] = xla
    sys.modules["torch_xla.utils"] = utils
    sys.modules["torch_xla.utils.checkpoint"] = ckpt


def _run_module(name: str, src: str, path) -> dict:
    """exec source as a real module (dataclasses/PretrainedConfig need sys.modules)."""
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod.__dict__


def _run_module_with(name: str, src: str, base: dict) -> dict:
    """Like _run_module but seeds the namespace with already-executed cells."""
    mod = types.ModuleType(name)
    mod.__file__ = str(CELL4)
    mod.__dict__.update(base)
    sys.modules[name] = mod
    exec(compile(src, str(CELL4), "exec"), mod.__dict__)
    return mod.__dict__


def cell1_globals() -> dict:
    """Exec cell 1 with the three Kaggle paths redirected to local stand-ins."""
    tmp = Path(__file__).parent / "_tmp"
    (tmp / "data").mkdir(parents=True, exist_ok=True)
    (tmp / "out").mkdir(parents=True, exist_ok=True)
    for fn in ("train.ids.npy", "train.wcode.npy", "val.ids.npy", "val.wcode.npy"):
        (tmp / "data" / fn).touch()
    src = CELL1.read_text(encoding="utf-8")
    src = src.replace('"/kaggle/input/datasets/ayaka157/retnet-v11-8k-dataset/chat_pack_v11"',
                      repr(str(tmp / "data")))
    src = src.replace('"/kaggle/input/datasets/ayaka157/retnet-272m-init-weights-2026-8-25/retnet_272m_rp"',
                      repr(str(MODEL_DIR)))
    src = src.replace('"/kaggle/working/retnet_272m_v11_8k_tpu"', repr(str(tmp / "out")))
    return _run_module("cell1", src, CELL1)


def cell4_globals(upto: int | None = 585) -> dict:
    """Exec cell-4 source lines 1..`upto` (default: model + dataset only).

    Default stops before the torch_xla train_worker section and before the
    `/kaggle/working/train_config.json` write, which cannot run on Windows.
    """
    stub_torch_xla()
    src = CELL4.read_text(encoding="utf-8").splitlines()
    body = "\n".join(src[:upto]) if upto else "\n".join(src)
    g: dict = dict(cell1_globals())
    return _run_module("cell4", body, CELL4) if False else _run_module_with("cell4", body, g)


def cell4_full_globals() -> dict:
    """Exec the whole cell 4, redirecting the /kaggle/working json write."""
    stub_torch_xla()
    src = CELL4.read_text(encoding="utf-8")
    tmp = Path(__file__).parent / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    src = src.replace('"/kaggle/working/train_config.json"', repr(str(tmp / "train_config.json")))
    g: dict = dict(cell1_globals())
    return _run_module_with("cell4full", src, g)

