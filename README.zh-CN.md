# RetNet-0.5B —— 从零手写的 RetNet，已修复、已扩展上下文、正在服务

本项目用 PyTorch **从零手写** retentive network 语言模型：不用 `torch.nn.Transformer`，也不用现成的
RetNet 模块。递推、chunkwise 闭式扫描、分词器封装、打包格式、对话编码全部在本仓库里。
依据论文 [Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621)
（PDF 见 `docs/paper/2307.08621v4.pdf`）。

当前状态（2026-10-29）：0.5B 模型已经**修复**（504M 参数全部存活，域内 held-out 判据 2.4885，基线
3.5027），产出了**可用的对话导出**，并扩展到 **16k 长上下文导出**。对话模型在本机与公网提供试玩服务。
长上下文导出显著改善长程语言建模，但**没有**带来 16k 功能性的检索能力——这个负结果如实记录，不回避。

**技术报告（2026-10-29，中英双语）：**
[中文 PDF](docs/latex/zh/RetNet-0.5B-技术报告.pdf) ·
[English PDF](docs/latex/en/RetNet-0.5B-Technical-Report.pdf) — 完整训练账本、评测协议、能力分析与服务细节；
双语共享源在 [`docs/latex/reports/0p5b_v2/`](docs/latex/reports/0p5b_v2/)。

**已发布权重：** [v21.1](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.1) ·
[v21.1-chat](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.1-chat) ·
[v21.2 长上下文](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.2) — model card 中的限制与仓库一致；主发布仓库同时存放两本报告 PDF。

```
参数量      504,179,896     （20 层，d_model 1408，22 头，ffn/value 2816）
词表        20,000 BPE      （ByteLevel，训练与推理共用）
上下文      2,048（训练）     （长上下文导出为 16,384；在线服务用 2048）
递推        multi-scale retention，逐头可学习衰减 γ，固定 fp32
三种形式    parallel（预填充）/ chunkwise（训练）/ recurrent（逐 token 解码），同一套权重
位置        无绝对位置嵌入，只有逐头相对衰减 γ^Δ
```

## 结果（当前）

| 版本 | 产物 | 是什么 | 数字 |
| --- | --- | --- | --- |
| v21.0 | `checkpoints/retnet_500m_v21_export` | v21 预训练轮结束后的基线 | 5 文件 held-out 判据 **3.5027** |
| **v21.1** | `checkpoints/retnet_500m_repair_heldout` | **修复后的 headline（C-end 导出）** | 判据 **2.4885**（−1.014 nat），**100% 参数存活**（504,179,896 非零），逐文件 2.8187 / 1.6407 / 2.6485 / 2.2485 / 2.3742 |
| v21.1-chat | `checkpoints/retnet_500m_repair_chat` | 对话产品变体（C-end 之后 +5k chat 步） | chat-val **2.2573**；加 chat 后 held-out 2.5898（+0.1013，单独标注的变体） |
| v21.2 | `checkpoints/longctx_16k` | 长上下文导出（Tier 0，13k 步 @16k） | 2k 判据 **2.5524**；16k 文内长尾 **2.5942**（对照 3.2841）；needle@16k **0.0978 ≈ 随机** |
| pilot | `archive/20261028_longctx_pull/models/needle_run` | 检索试点（1,500 步）——**不是发布版本** | 官方 needle 0.1402，null 臂 0.1343；`item_acc` 0 → 学到的不是检索 |

修复主目标（T1 ≤ 2.85）达成；长上下文的注册成功判据（T2）**部分达成**：16k 长程语言建模 −0.69 nat，
但 needle 门失败。γ 校准假设被证伪（把校准过的衰减恢复原值，结果只变化 ≈0.01 nat），真正起作用的是
长文档训练数据。完整分档表见 [`docs/RESULTS.md`](docs/RESULTS.md)。

## 快速开始

环境：Python 3.12；训练/评测需要一张 CUDA 卡，数据构建与测试 CPU 即可。直接依赖见
`requirements.txt`（`torch`、经 `retnet_hf` 使用的 `transformers`、`datasets`、`tokenizers`、`numpy`）。

```powershell
# 本仓库默认解释器
C:\Tools\Miniconda3\envs\AI\python.exe -m pip install -r requirements.txt

# 测试（不要导出 RETNET_FAST_CHUNKWISE；原因见 docs/EVAL.md）
C:\Tools\Miniconda3\envs\AI\python.exe -m pytest tests -q

# 训练启动器：一个 JSON = 一次 run
C:\Tools\Miniconda3\envs\AI\python.exe run_task.py --config tasks/repair_v21_r1.json
C:\Tools\Miniconda3\envs\AI\python.exe run_task.py --config tasks/repair_v21_r1.json --status
C:\Tools\Miniconda3\envs\AI\python.exe run_task.py --config tasks/repair_v21_r1.json --dry

# 域内判据（5 文件，4,454,400 token）+ 上下文指标
C:\Tools\Miniconda3\envs\AI\python.exe scripts/repair/plan_eval.py `
    --model checkpoints/retnet_500m_repair_heldout --tag heldout --by-position --ctx-ablation

# chat 验证
C:\Tools\Miniconda3\envs\AI\python.exe scripts/longctx/chat_val.py `
    --model checkpoints/retnet_500m_repair_chat --tag chat

# 长上下文门禁套件（2k 判据、by-position、needle）
C:\Tools\Miniconda3\envs\AI\python.exe scripts/longctx/longctx_eval.py `
    --model checkpoints/longctx_16k --tag g4 --all

# 启动试玩服务（本机 127.0.0.1:8077/play/；隧道由脚本处理）
.\serve\start_play.ps1 -Model checkpoints/retnet_500m_repair_chat
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
```

公网：<https://retnet.ayaka157.icu/play/> · 本机：<http://127.0.0.1:8077/play/> ·
健康检查 JSON：`/play/api/health`。

## 功能分区 —— 什么在哪里

仓库是一个项目的十个功能分区，每个分区只有一个版本（见 [`VERSIONS.md`](VERSIONS.md)、
[`docs/DIRECTORY_MAP.md`](docs/DIRECTORY_MAP.md)）。

| # | 功能分区 | 路径 | 版本 |
| --- | --- | --- | --- |
| 1 | 核心运行时：分词、对话编码、打包、数据、模型数学 | `retnet/` | runtime v2 |
| 2 | HF 训练栈：建模、计划运行器、回调 | `retnet_hf/` | hf v2 |
| 3 | 训练启动器 + run 配置 | `run_task.py` + `tasks/` | v2 |
| 4 | 数据与评测工具 | `scripts/`（含 `repair/`、`longctx/`） | tools v2 |
| 5 | 服务 / 部署 | `serve/` | serve v2 |
| 6 | 基准测试框架 | `bench/` | bench v1 |
| 7 | 验证 | `tests/` | v2 |
| 8 | 文档 + 图 | 根目录 md + `docs/` + `figures/` | docs v2 |
| 9 | 产物（模型、数据、日志——gitignore，仅在磁盘） | `checkpoints/`、`data_cache/`、`logs/` | 在用产物 |
| 10 | 历史（不可变证据） | `archive/` | 已归档 |
| — | 服务使用的对话 prompt 编码器 | `play_v2.py` | v2 |

根目录文件：`README.md`、`README.zh-CN.md`、`ROADMAP.md`、`CANONICAL.md`、`FEATURES.md`、`RUNBOOK.md`、
`VERSIONS.md`、`AGENTS.md`、`LICENSE`、`requirements.txt`、`.gitignore`、`.gitattributes`、`run_task.py`、
`play_v2.py`。

## 从哪里开始看

| 想知道什么 | 去哪里 |
| --- | --- |
| 当前文档总入口 | [`docs/INDEX.md`](docs/INDEX.md) |
| 模型结构、训练栈、数据格式 | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| 每个目录的职责与归属 | [`docs/DIRECTORY_MAP.md`](docs/DIRECTORY_MAP.md) |
| 哪个版本是正典 | [`VERSIONS.md`](VERSIONS.md) · [`CANONICAL.md`](CANONICAL.md) |
| 汇总结果与负结果 | [`docs/RESULTS.md`](docs/RESULTS.md) |
| 训练 / 评测 / 服务命令 | [`RUNBOOK.md`](RUNBOOK.md) · [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) |
| 训练阶段与门禁 | [`docs/TRAINING.md`](docs/TRAINING.md) |
| 评测判据与协议 | [`docs/EVAL.md`](docs/EVAL.md) |
| 数据包与形状 | [`docs/DATA.md`](docs/DATA.md) |
| 服务与公网隧道 | [`docs/DEPLOY.md`](docs/DEPLOY.md) |
| 做完了什么 / 下一步 / 明确不做 | [`ROADMAP.md`](ROADMAP.md) |
| 功能 → 目录矩阵 | [`FEATURES.md`](FEATURES.md) |

## 硬件与成本

以下是本项目实际使用过的实例价格（AutoDL，元/小时）。训练当前没有在跑；本机 3070 只用于服务对话模型。

| GPU | 价格 | 可用性 |
| --- | --- | --- |
| 2 × RTX PRO 6000 Blackwell 96 GB | ¥13.97 /h | 按 run 租用；修复 + 长上下文两轮用的就是它 |
| 1 × RTX PRO 6000 96 GB | ¥6.98 /h | 未租用 |
| 1 × RTX 3090 24 GB | ¥1.48 /h | 未租用 |
| RTX 3070 8 GB（本机） | 免费 | 本机；跑试玩服务与测试 |
| RTX 4090 Laptop（本机） | 免费 | 可经 SSH 用于本地训练 |
| 无 GPU 实例（CPU 0.5 核） | ¥0.10 /h | 用于传文件 / 中转 |

2026-10-27/28 这一轮：余额 ¥144.50；修复阶段约 ¥70（81k 步），长上下文阶段约 ¥59（13k 步 @16k），
之后是检索试点与服务验证；机器已于 2026-10-28 04:20 关机，保留了约 ¥10 的底仓。
详见 [`docs/RESULTS.md`](docs/RESULTS.md) 的预算小节。

## 归档证据

历史只搬不删：都在 `archive/` 与 `docs/archive/` 下，只作为证据——任何历史目录都不是运行路径。

- [`archive/20261028_reorg/`](archive/20261028_reorg/) —— 本次重整：审计快照（`snapshots/`）、
  旧根目录/目录树、旧代码/脚本/checkpoint/数据/日志、索引与报告。
- [`archive/20261028_recover/`](archive/20261028_recover/) —— 三台旧 AutoDL 机器的抢救
  （模型、完整日志集、数据集重建说明 `RECIPES.md`）。
- [`archive/20261028_longctx_pull/`](archive/20261028_longctx_pull/) —— 拉回的长上下文产物与模型副本
  （正典副本在 `checkpoints/`）。
- [`docs/archive/`](docs/archive/) —— 旧笔记（`notes-2026-10/`）、2026-10 计划集
  （`plans-2026-10/`）、报告源码（`report-src-2026-10/`）与 2026-10-24 恢复的笔记。

## 许可证

MIT —— 见 [LICENSE](LICENSE)。
