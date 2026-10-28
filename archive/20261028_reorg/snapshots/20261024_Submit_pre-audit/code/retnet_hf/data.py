"""Packed chat dataset + collator for the HF Trainer (retnet_hf)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PackedChatDataset(Dataset):
    """Reads the packed int16 rows written by scripts/build_chat_mix_v4.py.

    Row layout (seq_len + 1 tokens): [x_0 ... x_{seq-1} x_seq]
    - input_ids = row[:-1], labels = row[1:]
    - wcodes    = per-target weight codes (0 pad / 1 reply / 2 prompt / 3 plain)
    """

    def __init__(self, ids_path, wcode_path, seq_len: int):
        self.ids = np.load(ids_path, mmap_mode="r")
        self.codes = np.load(wcode_path, mmap_mode="r")
        assert self.ids.ndim == 2 and self.ids.shape == self.codes.shape
        assert self.ids.shape[1] == seq_len + 1, \
            f"rows are {self.ids.shape[1]} wide, expected seq_len+1={seq_len + 1}"
        self.seq_len = seq_len

    def __len__(self):
        return self.ids.shape[0]

    def __getitem__(self, idx):
        row = self.ids[idx]
        return {
            "input_ids": torch.from_numpy(row[:-1].astype(np.int64)),
            "labels": torch.from_numpy(row[1:].astype(np.int64)),
            "wcodes": torch.from_numpy(self.codes[idx][1:].astype(np.int64)),
        }


class ChatDataCollator:
    def __call__(self, batch):
        return {
            "input_ids": torch.stack([b["input_ids"] for b in batch]),
            "labels": torch.stack([b["labels"] for b in batch]),
            "wcodes": torch.stack([b["wcodes"] for b in batch]),
        }


# --------------------------------------------------------------- 多阶段数据集

class _PackedStage:
    """一段 packed 语料：二维 ``(rows, seq_len+1)`` 的 ids + wcode。"""

    def __init__(self, name, data_dir, seq_len, weight=None):
        self.name = name
        self.data_dir = Path(data_dir)
        self.seq_len = seq_len
        ids = self.data_dir / "train.ids.npy"
        wcode = self.data_dir / "train.wcode.npy"
        if not ids.exists():
            raise FileNotFoundError(f"阶段「{name}」找不到 {ids}")
        self.ids = np.load(ids, mmap_mode="r")
        self.codes = None if weight is not None else np.load(wcode, mmap_mode="r")
        assert self.ids.ndim == 2 and self.ids.shape[1] == seq_len + 1, \
            f"阶段「{name}」行宽 {self.ids.shape[1]} != seq_len+1={seq_len + 1}"
        if self.codes is not None:
            assert self.ids.shape == self.codes.shape, f"阶段「{name}」ids/wcode 形状不一致"
        self.weight = weight

    def __len__(self):
        return self.ids.shape[0]

    def files(self) -> list[Path]:
        """本阶段占用的磁盘文件（供 GC 删除）。"""
        out = [self.data_dir / "train.ids.npy"]
        if self.codes is not None:
            out.append(self.data_dir / "train.wcode.npy")
        return [p for p in out if p.exists()]

    def row(self, idx):
        row = self.ids[idx]
        if self.codes is not None:
            wc = self.codes[idx][1:].astype(np.int64)
        else:
            wc = np.full(self.seq_len, int(self.weight), dtype=np.int64)
        return row[:-1], row[1:], wc


class _FlatStage:
    """一段 flat 语料：目录下若干一维 token 流（int16/int32），不打包、不复制。

    行数 = 每个分片 ``len // (seq_len+1)`` 之和（分片末尾余数丢弃，占比 <0.05%）。
    这样 ``data_cache/pretrain_v2`` 那种「已 tokenize 但没打包」的语料可以直接用，
    不必先花几小时生成一份 5 GB 的重复文件。
    """

    def __init__(self, name, data_dir, seq_len, weight=1, exclude=None,
                 require_eos: bool = True):
        self.name = name
        self.data_dir = Path(data_dir)
        self.seq_len = seq_len
        self.weight = int(weight)
        #: 要跳过的文件名前缀，例如 ["skypile_"] 表示不用该来源（license 原因等）
        self.exclude = tuple(str(x) for x in (exclude or ()))
        self.require_eos = bool(require_eos)
        self.shards = []
        self._starts = []
        self._rows = 0
        shards, starts, total, sig = self._scan()
        if total == 0:
            raise FileNotFoundError(
                f"阶段「{name}」在 {self.data_dir} 下没有可用的 *.npy（或文件都还没写完）")
        self.shards, self._starts, self._rows = shards, starts, total
        self._signature = sig
        # docs/00 E12：flat 流按固定宽度切片，切点与文档边界无关。
        # 如果分词时没加 eos（--add-eos 曾经默认关闭），模型看到的就是
        # "上一篇代码的末行 + 下一篇的 prompt"，它会学会忽略远距离内容。
        # 这里在打开阶段时就抽查前 2M token，一个 eos 都没有就拒绝使用；
        # 想强行用无边界流，必须在计划里显式写 require_eos: false。
        if self.require_eos:
            self._check_boundaries()
        self._wc = np.full(seq_len, self.weight, dtype=np.int64)

    #: 每个分片抽查几个等距窗口（数学审计 F13：只取开头会误伤“eos 在后段”的片）。
    _BOUNDARY_WINDOWS = 8

    def _check_boundaries(self, sample: int = 2_000_000) -> None:
        """抽查约 sample 个 token 里是否出现 eos；没有就拒绝。

        eos id=2 由 tokenizer 固定（pad=0 / bos=1 / eos=2），见
        `scripts/prepare_pretrain_v2.py` 的构造与 `bpe_tokenizer.json`。
        不逐片全扫，是因为一片 2.5e8 token；抽查 2M 足够发现"整包没边界"。

        2026-10-24（数学审计 F13）：旧实现每片只取**开头** sample/片数 个 token。
        如果某个分片的 eos 只出现在后段，它会被误判成无边界而拒绝整段。
        现在每片取 ``_BOUNDARY_WINDOWS`` 个等距的**连续小窗口**，把抽查摊到
        整片；总读取量仍约为 sample，且是连续段而不是跨页 stride。
        """
        if not self.shards:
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
        raise ValueError(
            f"阶段「{self.name}」的 flat 分片里抽查 {seen:,} 个 token 没有任何 <eos>。"
            f"这条流没有文档边界，训练会让模型学会忽略远距离内容（docs/00 E12）。"
            f"用带 --add-eos 的 build_flat_corpus.py 重建；"
            f"如果你确认这是有意的，在计划里给该阶段写 require_eos: false。")

    def _scan(self):
        """扫描目录，返回 (shards, starts, rows)。

        **跳过打不开的分片**：数据可能正在从外面传进来，文件被截断时
        ``np.load(mmap_mode=...)`` 会抛 ``ValueError: mmap length is greater than
        file size``。这里选择跳过而不是崩——下一轮 ``refresh()`` 会把它收进来。
        """
        width = self.seq_len + 1
        files = sorted(p for p in self.data_dir.glob("*.npy") if "val" not in p.name.lower())
        if self.exclude:
            files = [p for p in files if not p.name.startswith(self.exclude)]
        shards, starts, total = [], [], 0
        signature = []
        for p in files:
            try:
                arr = np.load(p, mmap_mode="r")
            except Exception:                                   # noqa: BLE001
                continue          # 正在写入 / 损坏，等下次 refresh
            if arr.ndim != 1:
                continue
            st = p.stat()
            n = arr.shape[0] // width
            if n == 0:
                continue
            shards.append((p, arr, n))
            starts.append(total)
            total += n
            signature.append((p.name, st.st_mtime_ns, st.st_size))
        return shards, starts, total, tuple(signature)

    @property
    def shard_count(self) -> int:
        return len(self.shards)

    def refresh(self) -> bool:
        """重新扫描目录；分片集合或任一分片发生变化就接过，返回是否发生变化。

        2026-10-20（docs/00 E19）：旧实现只比 ``len(shards)`` 与总行数，
        一个同尺寸的分片被替换时两个值都不变，函数返回 False，
        训练继续用旧 mmap 读到已经过期的内容。

        关键细节：签名必须在**扫描时**快照下来（``self._signature``），
        不能在比较时对旧列表重新 stat——那样新旧两边读的都是文件当前状态，
        永远相等，等于没比。第一版修复就踩了这个坑，测试当场抓到。
        """
        shards, starts, total, sig = self._scan()
        if sig == self._signature:
            return False
        self.shards, self._starts, self._rows = shards, starts, total
        self._signature = sig
        return True

    def files(self) -> list[Path]:
        """本阶段占用的磁盘文件（供 GC 删除）。"""
        return [p for p, _a, _n in self.shards]

    def close(self) -> None:
        """释放 mmap 句柄。

        ⚠️ 删除文件前必须调：Windows 上 mmap 会占用文件句柄，不先关就
        ``unlink`` 会报 WinError 32（Linux 上能删，但显式关闭更干净）。
        """
        for _p, arr, _n in self.shards:
            try:
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    mm.close()
            except Exception:                                   # noqa: BLE001
                pass
        self.shards, self._starts, self._rows = [], [], 0
        self._signature = ()

    def __len__(self):
        return self._rows

    def row(self, idx):
        width = self.seq_len + 1
        # 行号 -> 分片（二分查找）
        import bisect
        si = bisect.bisect_right(self._starts, idx) - 1
        local = idx - self._starts[si]
        _p, arr, _n = self.shards[si]
        off = local * width
        chunk = arr[off:off + width]
        return chunk[:-1], chunk[1:], self._wc


def _legacy_manifest_sources(manifest) -> set[str] | None:
    """``prepare_pretrain_v2.py`` 的 ``manifest.json`` 是否构成可重建证明。

    这个产线（``scripts/prepare_pretrain_v2.py``）不写 ``meta.json``：它按来源
    往 ``manifest.json`` 里追加 ``runs``，每条记录 tokens / docs / skip_docs，
    源仓库名到 HF repo 的映射写在同一脚本的 ``SOURCES`` 表里。于是
    “来源 + 从流里第几篇继续”是可复核的，只是字段名不同。

    只接受**完整形状**：每个 key 都必须是带非空 ``runs`` 的 dict，每条 run 都有
    正的 ``tokens`` 与整数 ``skip_docs``。形状不符就返回 None（不是证明）。
    """
    if not isinstance(manifest, dict) or not manifest:
        return None
    sources = set()
    for name, entry in manifest.items():
        if not isinstance(entry, dict):
            return None
        runs = entry.get("runs")
        if not isinstance(runs, list) or not runs:
            return None
        for run in runs:
            if not isinstance(run, dict):
                return None
            try:
                if int(run["tokens"]) <= 0:
                    return None
                int(run["skip_docs"])
            except (KeyError, TypeError, ValueError):
                return None
        sources.add(str(name))
    return sources


def _manifest_shard_partition(manifest, shard_names) -> tuple[list[str], list[str]] | None:
    """Split the shards to delete into manifest-attributable and unattributable groups (P0-6).

    The ``manifest.json`` written by ``prepare_pretrain_v2.py`` proves that the
    **sources it lists** can be rebuilt (each key corresponds to a
    ``<source>_00000.npy``-style shard), not that the whole directory can. The
    real ``data_cache/pretrain_v2`` also contains ``poetry_zh.npy``, which has no
    manifest entry. The old implementation required every shard to be
    attributable and otherwise refused the whole directory, so all 45 provable
    shards (4.55 GB) stayed on disk and the plan's ``gc: true`` still freed 0.

    This helper only partitions; it does not change the proof standard:

    * returns ``(attributable, unattributable)``, as basenames;
    * returns ``None`` when the manifest shape is not a valid proof;
    * attribution uses the same ``<source>_`` prefix as ``_proves_rebuildable``.
    """
    sources = _legacy_manifest_sources(manifest)
    if sources is None:
        return None
    attributable, unattributable = [], []
    for name in shard_names:
        base = Path(str(name)).name
        if any(base.startswith(src + "_") for src in sources):
            attributable.append(base)
        else:
            unattributable.append(base)
    return attributable, unattributable


def _proves_rebuildable(meta: dict, shard_names=None) -> bool:
    """Whether ``meta.json`` / ``manifest.json`` proves the data can be rebuilt (E13).

    The new producer writes ``rebuild_cmd`` (the full argv) and ``source_ids``;
    the legacy producer wrote only ``sources`` + ``text_fields`` (the field names
    and globs are there, so the same recipe can be rerun), which must also be
    accepted - otherwise every already-built pack is judged "not rebuildable",
    GC never deletes anything, and the disk reclamation the plan relies on never
    happens.

    2026-10-24 (P0-6 residual): the real ``data_cache/pretrain_v2`` has **no
    meta.json**; it is produced by ``prepare_pretrain_v2.py``, which writes only
    ``manifest.json``. The old check looked at meta.json only, so the
    ``gc:true`` flat stage in plan_ddp2 still freed 0 bytes. The third proof now
    accepts this manifest and requires **every shard to delete to match a source
    prefix** (``<source>_00000.npy``): it proves those files are the output of
    this manifest, not unattributable data mixed into the same directory.

    This function deliberately stays **strict**: when ``shard_names`` is given,
    every shard must be attributable. Partial deletion is done by ``gc_stage``
    through ``_manifest_shard_partition``; do not relax this predicate just to
    make deletion possible, or the fact that the directory contains
    unattributable files would go unchecked.
    """
    if meta.get("rebuild_cmd") or meta.get("source_ids"):
        return True
    if meta.get("sources") and meta.get("text_fields"):
        return True
    if shard_names is None:
        return _legacy_manifest_sources(meta) is not None
    parts = _manifest_shard_partition(meta, shard_names)
    return parts is not None and not parts[1]


def _stage_open_key(sp: dict) -> tuple:
    """一次打开的 stage 对象实际依赖的全部字段（P2-2/P0-3）。

    旧实现按 ``(name, data_dir)`` 复用已打开的阶段，于是改 ``weight`` /
    ``require_eos`` / ``mode`` / ``exclude`` 不会重建对象：计划文件改了、
    训练用的还是旧参数（报告里 probe 到的正是这种情况）。
    ``seq_len`` 来自数据集构造参数，不随 spec 变；``steps`` / ``gc`` /
    ``min_shards`` 只被回调读取，不属于对象状态，因此不进这个键。
    """
    return (str(sp["name"]), str(sp["data_dir"]), str(sp["mode"]),
            sp.get("weight"), tuple(str(x) for x in (sp.get("exclude") or ())),
            bool(sp.get("require_eos", True)))


class StagePackedDataset(Dataset):
    """**可在训练中途切换语料阶段**的数据集。

    DataLoader 与优化器都不重建：``set_stage(i)`` 只改内部指针。
    阶段是惰性打开的 —— 某一段没轮到之前不会 mmap 它的文件。

    ``__getitem__`` 对行号取模，避免「切段后旧 sampler 的索引越界」：
    HF Trainer 的 RandomSampler 是按上一次的 ``__len__`` 采样的，切段那一刻
    手上可能还攥着旧范围的行号。
    """

    def __init__(self, stages: list[dict], seq_len: int, protected_dirs=None):
        self._seq_len = int(seq_len)
        self._specs: list[dict] = []
        self._cache: dict[int, object] = {}
        self._active = 0
        #: 绝不允许被 gc_stage 删除的目录（验证集）。先构造、后 protect 也可以。
        self._protected: set[str] = set()
        self.protect(*(protected_dirs or ()))
        self.update_stages(stages)

    def protect(self, *dirs) -> None:
        """登记“不许 GC”的目录（验证集等）。用规范化键比较。"""
        from retnet_hf.provenance import norm_key
        for d in dirs:
            if d:
                self._protected.add(norm_key(d))

    # -- 阶段管理 ---------------------------------------------------
    def update_stages(self, stages: list[dict]) -> None:
        """替换阶段列表（计划热更新时调用）。

        2026-10-24（P2-2/P0-3）：旧实现按 ``(name, data_dir)`` 复用缓存对象，
        完全不看对象是在什么参数下打开的。于是对**已经打开**的阶段改
        ``weight`` / ``require_eos`` / ``mode`` / ``exclude``，计划文件变了、
        数据集里的对象没变 —— 报告用 probe 复现的正是这个：open 之后把
        ``require_eos`` 从 false 改成 true，``_FlatStage.require_eos`` 还是
        False、``weight`` 还是 1。

        现在的规则：

        * 新 spec 与打开时的 spec 的 ``_stage_open_key`` 相同 -> 复用对象；
        * 不同 -> 丢弃缓存，下次访问时按新 spec 重新打开（非当前阶段）；
        * **当前阶段**不同 -> 在这里立即重新打开，让变更当场生效；
        * 重新打开失败（例如把无边界流改成 ``require_eos: true``）-> 整个
          更新**不提交**并抛错。调用方（plan 回调）捕获后保留旧计划继续训，
          而不是让训练在下一个 batch 才崩、也不是静默沿用旧参数。
        """
        new_specs = []
        for s in stages:
            new_specs.append({
                "name": str(s["name"]),
                "data_dir": str(s["data_dir"]),
                "mode": str(s.get("mode", "auto")),
                "weight": s.get("weight"),
                "gc": bool(s.get("gc", False)),
                "min_shards": s.get("min_shards"),
                "exclude": list(s.get("exclude") or []),
                # docs/00 E12：默认要求文档边界，显式 false 才放行无边界流。
                "require_eos": bool(s.get("require_eos", True)),
            })
        active = min(self._active, max(0, len(new_specs) - 1))
        # 按 (name, data_dir) 找到旧对象；是否可复用由打开键决定。
        reuse = {}
        for i, st in self._cache.items():
            if i < len(self._specs):
                old = self._specs[i]
                reuse[(old["name"], old["data_dir"])] = (old, st)
        committed = []          # 新 spec 列表（全部成功后才写回 self）
        committed_cache = {}
        active_was_open = self._active in self._cache
        for idx, sp in enumerate(new_specs):
            old = reuse.get((sp["name"], sp["data_dir"]))
            if old is None:
                committed.append(sp)
                continue
            old_sp, st = old
            if _stage_open_key(old_sp) == _stage_open_key(sp):
                committed.append(sp)
                committed_cache[idx] = st
                continue
            if idx == active and active_was_open:
                # 立即重开：生效点就在这里，失败点也在这里（事务性）。
                committed_cache[idx] = self._open_stage(idx, sp)
            committed.append(sp)

        self._specs = committed
        self._cache = committed_cache
        self._active = active

    def _open_stage(self, i: int, sp: dict):
        """按 spec 构造一个阶段对象（唯一打开入口，供缓存与热更新共用）。"""
        mode = sp["mode"]
        if mode == "auto":
            mode = "packed" if (Path(sp["data_dir"]) / "train.ids.npy").exists() else "flat"
        if mode == "packed":
            st = _PackedStage(sp["name"], sp["data_dir"], self._seq_len, sp.get("weight"))
        elif mode == "flat":
            # P2-2：weight 也必须带进来。旧实现只传 exclude/require_eos，
            # 计划里写 weight: 3 会被静默丢掉（wcode 恒为 1），
            # 而 _PackedStage 那条分支是传的 —— 同一条计划两种行为。
            wt = sp.get("weight")
            st = _FlatStage(sp["name"], sp["data_dir"], self._seq_len,
                            weight=1 if wt is None else wt,
                            exclude=sp.get("exclude"),
                            require_eos=bool(sp.get("require_eos", True)))
        else:
            raise ValueError(f"未知的 stage mode {mode!r}（阶段「{sp['name']}」）")
        print(f"[stage] 打开阶段 {i}「{sp['name']}」mode={mode} rows={len(st)}",
              flush=True)
        return st

    def _stage(self, i: int):
        st = self._cache.get(i)
        if st is None:
            st = self._open_stage(i, self._specs[i])
            self._cache[i] = st
        return st

    def set_stage(self, i: int) -> None:
        if not (0 <= i < len(self._specs)):
            raise IndexError(f"stage {i} 越界（共 {len(self._specs)} 段）")
        self._stage(i)                     # 提前打开，失败就在这里响亮报错
        self._active = int(i)

    # -- 就绪性 / 刷新 / 回收（训练中「边传边用」的基础）---------------
    def stage_ready(self, i: int) -> tuple[bool, str]:
        """该阶段现在能不能打开。不抛异常，供计划回调决定「等还是切」。

        这是「训练中上传下一轮数据」的关键：数据没传完时返回 (False, 原因)，
        回调继续用当前阶段，每 N 步重试一次，传完了自然就切过去。
        """
        if not (0 <= i < len(self._specs)):
            return False, f"stage {i} 越界"
        try:
            st = self._stage(i)
        except Exception as exc:                                # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"
        min_shards = self._specs[i].get("min_shards")
        if min_shards and hasattr(st, "shard_count") and st.shard_count < int(min_shards):
            return False, f"分片数 {st.shard_count} < 要求 {min_shards}"
        return True, f"rows={len(st)}"

    def refresh_stage(self, i: int) -> bool:
        """重新扫描该阶段目录，接过新到的分片。返回是否有变化。"""
        st = self._cache.get(i)
        if st is None:
            return False
        if not hasattr(st, "refresh"):
            return False
        if st.refresh():
            print(f"[stage] 阶段 {i}「{self._specs[i]['name']}」刷新："
                  f"{len(st)} 行 / {getattr(st, 'shard_count', '?')} 分片", flush=True)
            return True
        return False

    def gc_stage(self, i: int) -> int:
        """Delete stage i's **data files** (call only after it has been consumed). Returns bytes freed.

        Safety constraints (rather under-delete than delete the wrong thing):
        1. only delete files registered by this stage - never rm -rf the directory;
        2. skip a directory referenced by another stage;
        3. skip a validation-set directory (registered through ``protect()``);
        4. the directory must contain ``meta.json`` (new producer) or
           ``manifest.json`` (legacy producer) proving that the data can be
           rebuilt (E13). ``meta.json`` is a directory-level declaration and
           deletes every file registered by the stage; ``manifest.json`` proves
           only the sources it lists, so only shards whose name matches
           ``<source>_`` are deleted and the rest are kept and printed - one
           unattributable file must not block the reclamation of the other
           provable shards.
        """
        if not (0 <= i < len(self._specs)):
            return 0
        from retnet_hf.provenance import norm_key
        sp = self._specs[i]
        d = Path(sp["data_dir"]).resolve()
        d_key = norm_key(d)
        if d_key in self._protected:
            print(f"[gc] 跳过阶段 {i}「{sp['name']}」：{d} 是验证集目录", flush=True)
            return 0
        for j, other in enumerate(self._specs):
            if j != i and norm_key(other["data_dir"]) == d_key:
                print(f"[gc] 跳过阶段 {i}「{sp['name']}」：目录与阶段 {j} 相同", flush=True)
                return 0
        st = self._cache.get(i)
        if st is None or not hasattr(st, "files"):
            return 0
        targets = st.files()
        # 2026-10-20（docs/00 E13）：删除前必须证明"可重建"。
        # 上一轮只查了"是否与别的阶段同目录""是否验证集"，然后就删了，
        # 结果 hf_pack_* 与 pretrain_v2 的分片全部不可复核。
        # 2026-10-24（P0-6 残留）：真实 pretrain_v2 没有 meta.json，旧产线只写
        # manifest.json，所以两种证明文件都认；manifest 还要逐分片核对来源前缀。
        proof = None
        delete = list(targets)
        kept: list[Path] = []
        for cand in (d / "meta.json", d / "manifest.json"):
            if not cand.exists():
                continue
            try:
                obj = json.loads(cand.read_text(encoding="utf-8"))
            except Exception as exc:                            # noqa: BLE001
                print(f"[gc] {cand} 读不了（{exc}），继续试下一种证明", flush=True)
                continue
            if cand.name == "meta.json":
                if _proves_rebuildable(obj):
                    proof = cand
                    break
                continue
            # The legacy proof covers only the sources it lists: delete the
            # attributable shards and keep the rest.
            parts = _manifest_shard_partition(obj, [p.name for p in targets])
            if parts is None:
                continue
            attributable, unattributable = parts
            by_name = {p.name: p for p in targets}
            delete = [by_name[n] for n in attributable]
            kept = [by_name[n] for n in unattributable]
            if not delete:
                print(f"[gc] 拒绝删除阶段 {i}「{sp['name']}」：{cand} 证明的"
                      f"来源与 {len(targets)} 个待删分片一个都对不上（保留全部；"
                      f"可归属分片必须以 <source>_ 开头）", flush=True)
                return 0
            proof = cand
            break
        if proof is None:
            print(f"[gc] 拒绝删除阶段 {i}「{sp['name']}」：{d} 里没有可用的可重建"
                  f"证明（meta.json 的 rebuild_cmd/source_ids/sources+text_fields，"
                  f"或 prepare_pretrain_v2 的 manifest.json + 分片来源前缀），"
                  f"无法证明这份数据可重建", flush=True)
            return 0
        if kept:
            shown = ", ".join(p.name for p in kept[:8])
            more = f" …（共 {len(kept)} 个）" if len(kept) > 8 else ""
            print(f"[gc] 阶段 {i}「{sp['name']}」保留 {len(kept)} 个无法归属到 "
                  f"{proof.name} 任何来源的文件，不随目录回收：{shown}{more}",
                  flush=True)
        if hasattr(st, "close"):
            st.close()                 # 先松 mmap 句柄，否则 Windows 删不掉
        freed = 0
        for p in delete:
            try:
                sz = p.stat().st_size
                p.unlink()
                freed += sz
            except FileNotFoundError:
                pass
            except Exception as exc:                            # noqa: BLE001
                print(f"[gc] 删除 {p} 失败: {exc}", flush=True)
        self._cache.pop(i, None)
        print(f"[gc] 阶段 {i}「{sp['name']}」已回收 {freed / 1e9:.2f} GB 磁盘"
              f"（{d}，证明 {proof.name}，删除 {len(delete)}/{len(targets)} 个文件）",
              flush=True)
        return freed

    @property
    def active_index(self) -> int:
        return self._active

    def files(self) -> list[Path]:
        """当前阶段占用的磁盘文件（诊断用；GC 走 gc_stage）。"""
        st = self._cache.get(self._active)
        return st.files() if st is not None and hasattr(st, "files") else []

    @property
    def active_name(self) -> str:
        return self._specs[self._active]["name"]

    # -- Dataset ----------------------------------------------------
    def __len__(self):
        return len(self._stage(self._active))

    def __getitem__(self, idx):
        st = self._stage(self._active)
        n = len(st)
        if n <= 0:
            raise IndexError(f"阶段「{st.name}」为空")
        inp, lab, wc = st.row(int(idx) % n)
        return {
            "input_ids": torch.from_numpy(inp.astype(np.int64)),
            "labels": torch.from_numpy(lab.astype(np.int64)),
            "wcodes": torch.from_numpy(wc.astype(np.int64)),
        }

