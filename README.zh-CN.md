# RetNet-0.5B 与 SWA-RetNet-v2（汐 / Tide）

用 PyTorch 从零实现的 RetNet 家族语言模型，基于多卡 DDP 训练，在单张 8 GB GPU（RTX 3070）上提供本地对话服务。

当前主线是 **SWA-RetNet-v2（513M，4k 上下文）** 及其双语对话权重 **汐 / Tide**，用于解决早期 **v21** 标量 RetNet 在长程信息更新与短轮次对话上的结构短板。仓库同时保留 v21 代码与对照服务，可在本地网页顶部直接切换对比。

- **Hugging Face 合集：** [RetNet-0.5B — from-scratch training line](https://huggingface.co/collections/Ayaka157/retnet-05b-from-scratch-training-line-6afc5fe4007c9acacd1cb52f)
- **当前主线权重（SWA-RetNet-v2，513M，4k）：**
  - [Ayaka157/SWA-RetNet-v2-0.5B-Tide](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Tide) — SFT v3 对话模型（`汐 / Tide`，支持 5 档 `<|think|>` 思考控制）
  - [Ayaka157/SWA-RetNet-v2-0.5B-Base](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Base) — 干净 4k 预训练基座（`5.45B` tokens，4k 验证 CE `2.6035`）
- **旧版 v21 权重（504M 标量 RetNet，保留对照）：**
  [v21.3-chat](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.3-chat) ·
  [v21.1](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.1) ·
  [v21.2 (16k)](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.2)
- **技术报告（SWA-RetNet-v2 与 汐/Tide，中英双语）：**
  [中文 PDF](docs/papers/SWA-RetNet-v2-Tide-Technical-Report-ZH-CN.pdf) ·
  [English PDF](docs/papers/SWA-RetNet-v2-Tide-Technical-Report-EN-US.pdf)
- **技术报告（旧版 v21 阶段，中英双语）：**
  [中文 PDF](docs/papers/RetNet-Long-Context-Technical-Report-ZH-CN.pdf) ·
  [English PDF](docs/papers/RetNet-Long-Context-Technical-Report-EN-US.pdf)

## 架构（SWA-RetNet-v2）

实现位于 `retnet_hf/modeling_retnet_v2.py`，训练走 chunkwise，推理走严格 O(1) 显存递推解码：

```text
参数量       513,081,852（词嵌入与输出层共享权重）
层结构       24 层 = 19 层多尺度门控 Delta-Retention + 5 层局部滑窗 SWA GQA（第 4/9/14/19/23 层，W=512）
宽度         d_model 1280，10 头（head_dim 128，kv_heads 2），SwiGLU 3200，深度可分离卷积 k=4
词表         32,768 中英双语 BPE（预留单 token 特殊符 8:<|think|>、9:<|/think|>）
上下文       4,096（2k WSD 稳态预训练 -> 4k 余弦退火）
推理显存     严格 O(1) 状态 + W=512 局部环形缓存（常驻缓存恒定 14.79 MiB，无全局 KV Cache）
```

## 实测结果

### 当前主线 — SWA-RetNet-v2（2026-11）

| 权重 | 阶段 | 关键指标 |
| --- | --- | --- |
| `v2-wsd-2k` | 2k 预训练（18k 步，4.72B tok） | 2k 验证 CE 均值 **2.7649**（`en_edu 2.986 / zh_edu 2.984 / zh_hq 3.014 / math 2.075`） |
| **SWA-RetNet-v2-0.5B-Base** | 4k 退火（+2.8k 步，5.45B tok） | 4k 验证 CE 均值 **2.6035**（`2.844 / 2.830 / 2.801 / 1.939`）；4k 跨 SWA 窗 `Δ_marginal` EN **+0.0480**，ZH **+0.0332** |
| `v2-sft-v2` | SFT v2（双阶段双语对话） | SFT 验证 `dialogue 1.9534`；4k `Δ_marginal` EN **+0.0501**，ZH **+0.0330**；本地评测 **14/14**（旧版 `v21.3-chat` 为 4/14） |
| **SWA-RetNet-v2-0.5B-Tide** | SFT v3（5,600 步，132.9k 条，97.1M 监督 tok） | 验证集 `weighted 1.6366`、**`dialogue 1.7677`**、`tide 1.7376`、`memory 0.0168`、`lm 2.6420`（仅 `+0.032` 漂移）；4k `Δ_marginal` EN **+0.0565**，ZH **+0.0254**；短轮次 6 连切 6/6 零复读；支持 `off/auto/low/medium/high` 5 档思考 |

0.5B 规模下的已知边界（如实说明）：
- 复杂多步算术、生僻专业推导的精确度仍受 0.5B 参数量限制；Tide 在遇到超出能力的问题时会优先承认不会，并可按约定附带明确标注的脑洞整活回答。
- 超过 `W=512` 的纯随机数字大海捞针准确率仍接近随机；语义级跨窗口多轮信息更新与纠错（1k–2.5k token）可稳定召回（14 项横向评测中 SFT v2 为 `14/14`，Tide SFT v3 总计 `9/14` 且 2.5k 深度更新 `2/2`、纠偏 `1/1`、未知拒答 `1/1` 全过）。

### 旧版路线 — v21 标量 RetNet（2026-10 / 2026-11，归档对照）

| 版本 | 角色 | 关键指标 |
| --- | --- | --- |
| v21.0 | 预训练基线（旧版） | 5 文件判据 3.5027；32.9% 参数存活 |
| v21.1 | 修复基座（旧版） | 5 文件判据 2.4885；100% 参数存活（504,179,896） |
| v21.3-chat | 旧版在线对话（旧版） | 简洁模式 0/18 撞上限、0 未闭合 `<think>`；本地对照评测 4/14 |
| v21.2 | 16k 长上下文导出（旧版） | 16k 语言建模下降 0.69 nat，但 16k 检索仍接近随机（0.0978）；原因分析见 [`docs/ANALYSIS.md`](docs/ANALYSIS.md) |

## 快速开始

环境要求：Python 3.12，训练与 GPU 推理需 CUDA 环境，单元测试与数据构建 CPU 即可。

```powershell
python -m pip install -r requirements.txt

# 运行核心测试（不要导出 RETNET_FAST_CHUNKWISE 或 RETNET_FUSED_CE）
python -m pytest tests/test_retnet_v2.py tests/test_sft_v3_tide.py tests/test_serve_dual_model.py -q

# 启动本地双模型试玩服务（127.0.0.1:8077/play/）
# 默认加载 SWA-RetNet-v2 汐/Tide（4k，5 档思考），可切回 v21.3-chat 对照
.\serve\start_play.ps1 -NoTunnel -V2Model <tide权重目录> -V2Tokenizer <tokenizer_32k.json路径>
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
```

训练基于 2× RTX PRO 6000（96 GB，DDP，BF16）；单张 RTX 3070（8 GB）负责开发、测试、本地评测与对话服务。SWA-RetNet-v2 预训练、SFT v3 数据构建与训练脚本见 [`scripts/retnet_v2/`](scripts/retnet_v2/)。

## 目录分工

| 路径 | 职责 |
| --- | --- |
| `retnet_hf/modeling_retnet_v2.py` | SWA-RetNet-v2（513M）模型定义：门控 Delta-Retention + 局部 SWA |
| `scripts/retnet_v2/` | v2 预训练、SFT v3 数据构建与训练、4k 上下文及行为对比评测 |
| `serve/` | FastAPI + SSE 本地/隧道试玩服务（`v2_runtime.py`、`retnet_play_server.py`、`index.html`、SQLite 账号与会话存储） |
| `retnet/`、`retnet_hf/modeling_retnet.py`、`run_task.py`、`tasks/` | 旧版 v21 标量 RetNet 运行时与训练栈（保留兼容与对照） |
| `bench/`、`tests/` | 评测框架与 pytest 测试套件 |
| `docs/` | 文档总入口：[`docs/INDEX.md`](docs/INDEX.md) |

## 文档入口

从 [`docs/INDEX.md`](docs/INDEX.md) 开始。常用文档：[`docs/RESULTS.md`](docs/RESULTS.md)、[`docs/RETNET_V2_DESIGN.md`](docs/RETNET_V2_DESIGN.md)、[`docs/TIDE_SFT_V3.md`](docs/TIDE_SFT_V3.md)、[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)、[`docs/DEPLOY.md`](docs/DEPLOY.md)、[`ROADMAP.md`](ROADMAP.md)、[`VERSIONS.md`](VERSIONS.md)、[`CANONICAL.md`](CANONICAL.md)。

## 许可证

MIT — 见 [LICENSE](LICENSE)。
