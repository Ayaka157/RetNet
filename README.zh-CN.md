# RetNet-0.5B 与 SWA-RetNet-v2（汐 / Tide）

[English](README.md)

用 PyTorch 从零实现并训练的 RetNet 家族语言模型，多卡 DDP 完成预训练与微调，日常推理和网页对话跑在单张 8 GB 显卡（RTX 3070）上。

仓库包含两代 0.5B 模型：
- **SWA-RetNet-v2（513M，4k 上下文）与双语对话模型「汐 / Tide」**：当前主线，用来解决早期标量 RetNet 在长程信息更新和短轮次对话上的结构瓶颈。
- **v21 标量 RetNet（504M，2k / 16k）**：早期基线。代码和 `v21.3-chat` 保留在本地网页里，顶部可直接切换对比。

## 权重与技术报告

所有公开权重汇总在 [Hugging Face 合集](https://huggingface.co/collections/Ayaka157/retnet-05b-from-scratch-training-line-6afc5fe4007c9acacd1cb52f)。

| 版本 | 链接 | 说明 |
| --- | --- | --- |
| **汐 / Tide（SFT v3）** | [Ayaka157/SWA-RetNet-v2-0.5B-Tide](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Tide) | 当前默认对话权重（513M，4k，5 档思考模式） |
| **v2 Base（4k）** | [Ayaka157/SWA-RetNet-v2-0.5B-Base](https://huggingface.co/Ayaka157/SWA-RetNet-v2-0.5B-Base) | 干净 4k 预训练基座（`5.45B` tokens，4k 验证 CE `2.6035`） |
| 旧版 `v21` | [v21.3-chat](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.3-chat) · [v21.1](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.1) · [v21.2 (16k)](https://huggingface.co/Ayaka157/RetNet-0.5B-v21.2) | 早期 `504M` 标量 RetNet 路线 |

技术报告（PDF）：
- SWA-RetNet-v2 与 汐/Tide：[中文版](docs/papers/SWA-RetNet-v2-Tide-Technical-Report-ZH-CN.pdf) · [English](docs/papers/SWA-RetNet-v2-Tide-Technical-Report-EN-US.pdf)
- 旧版 v21 长上下文复盘：[中文版](docs/papers/RetNet-Long-Context-Technical-Report-ZH-CN.pdf) · [English](docs/papers/RetNet-Long-Context-Technical-Report-EN-US.pdf)

## 模型结构

SWA-RetNet-v2 实现位于 `retnet_hf/modeling_retnet_v2.py`（纯 PyTorch 参考核在 `retnet_hf/delta_kernel.py`），训练走 chunkwise，推理走恒定显存递推解码：

```text
参数量       513,081,852（输入输出词嵌入共享权重）
层结构       24 层 = 19 层多尺度门控 Delta-Retention + 5 层局部滑窗 SWA GQA（第 4/9/14/19/23 层，W=512）
宽度         d_model 1280，10 头（head_dim 128，kv_heads 2），SwiGLU 3200，深度可分离卷积 k=4
词表         32,768 中英双语 BPE（预留单 token 特殊符 8:<|think|>、9:<|/think|>）
上下文       4,096（先 2k WSD 稳态预训练，再 4k 余弦退火）
推理状态     严格 O(1) 递推状态 + W=512 局部环形缓存（常驻缓存恒定 14.79 MiB，无全局 KV Cache）
```

核心思路很直接：把标量衰减换成门控 Delta-Retention，让隐藏状态能主动擦除和覆盖旧键值，而不是只往上叠加；再插 5 层局部滑窗注意力负责近距离精确拷贝和格式收尾，同时保持推理显存不随上下文增长。

## 实测结果

### SWA-RetNet-v2（513M）

| 权重 | 训练阶段 | 验证与评测 |
| --- | --- | --- |
| `v2-wsd-2k` | 2k 预训练，18k 步（`4.72B` tok） | 2k 验证 CE 均值 **2.7649**（`en 2.986 / zh 2.984 / zh_hq 3.014 / math 2.075`） |
| **v2-0.5B-Base** | 4k WSD 退火，+2.8k 步（`5.45B` tok） | 4k 验证 CE 均值 **2.6035**；跨 SWA 窗 `Δ_marginal` EN **+0.0480**，ZH **+0.0332** |
| `v2-sft-v2` | 双阶段双语 SFT（基线） | `dialogue 1.9534`；4k `Δ_marginal` EN **+0.0501**；本地 14 项对比 **14/14** |
| **v2-0.5B-Tide** | SFT v3，5,600 步（`132.9k` 条，`97.1M` 监督 tok） | `weighted 1.6366`，**`dialogue 1.7677`**，`tide 1.7376`，`memory 0.0168`，`lm 2.6420`；4k `Δ_marginal` EN **+0.0565**，ZH **+0.0254** |

相比 SFT v2，Tide 彻底修掉了中文短轮次复读问题（6 连切问题 6/6 零复读），语言建模漂移控制在 `+0.032 nat`，并支持 `off / auto / low / medium / high` 五档思考控制。本地 RTX 3070 在 4k 上下文下实测 `18–20 tok/s`，峰值显存 `2.02 GiB`。

0.5B 规模下目前做不到的地方：
- 复杂多步算术和偏门专业推导仍容易出错。Tide 遇到拿不准的题会优先直说不会，也会在明确标注的前提下整活给个脑洞版。
- 超出 `W=512` 的纯随机数字“大海捞针”在裸模板下仍然接近随机。语义级跨窗口多轮信息更新（1k–2.5k token）可以稳定召回：14 项结构化对比中 SFT v2 拿到 `14/14`，Tide 总分 `9/14`（其中 2.5k 深度更新 `2/2`、纠偏 `1/1`、未知拒答 `1/1` 全过），换来了明显更自然的日常对话和零短轮次复读。

### 旧版 v21 标量 RetNet（504M）

| 版本 | 定位 | 关键数据 |
| --- | --- | --- |
| `v21.0` | 初始预训练权重 | 5 文件判据 `3.5027`，仅 `32.9%` 参数存活 |
| `v21.1` | 复活修复基座 | 5 文件判据 `2.4885`，`100%` 参数存活（`504,179,896`） |
| `v21.3-chat` | 旧版对话权重（网页对照槽） | 简洁模式 `0/18` 撞上限、`0/18` 未闭合 `<think>`；本地对比评测 `4/14` |
| `v21.2` | 16k 长上下文实验导出 | 16k 语言建模下降 `0.69 nat`，但 16k 检索接近随机（`0.0978`），详见 [`docs/ANALYSIS.zh-CN.md`](docs/ANALYSIS.zh-CN.md) |

## 快速开始

环境要求：Python 3.12，训练和 GPU 推理需要 CUDA（单元测试和数据脚本 CPU 即可）。

```powershell
python -m pip install -r requirements.txt

# 跑测试（不要导出 RETNET_FAST_CHUNKWISE 或 RETNET_FUSED_CE）
python -m pytest tests/test_retnet_v2.py tests/test_sft_v3_tide.py tests/test_serve_dual_model.py -q

# 启动本地双模型对话服务（http://127.0.0.1:8077/play/）
.\serve\start_play.ps1 -NoTunnel -V2Model <tide权重目录> -V2Tokenizer <tokenizer_32k.json路径>
.\serve\start_play.ps1 -Status
.\serve\start_play.ps1 -Stop
```

主线预训练和 SFT v3 跑在 2× RTX PRO 6000（96 GB，DDP，BF16）；日常开发、测试、评测与本地试玩服务跑在单张 RTX 3070（8 GB）上。SWA-RetNet-v2 的全套数据、训练与评测脚本在 [`scripts/retnet_v2/`](scripts/retnet_v2/)。

## 目录速览

- `retnet_hf/modeling_retnet_v2.py`、`delta_kernel.py`：SWA-RetNet-v2 模型与纯 PyTorch 参考核
- `scripts/retnet_v2/`：架构消融、数据构建、2k/4k DDP 预训练、SFT v3 微调与本地评测
- `serve/`：FastAPI + SSE 网页对话服务（`v2_runtime.py`、`retnet_play_server.py`、`index.html`、SQLite 账号与历史记录）
- `retnet/`、`retnet_hf/modeling_retnet.py`、`run_task.py`、`tasks/`：旧版 v21 运行时与训练栈
- `bench/`、`tests/`：固定评测集与 pytest 测试套件（`462 passed, 2 skipped`）
- `docs/`：文档目录入口见 [`docs/INDEX.md`](docs/INDEX.md)

## 许可证

MIT，见 [LICENSE](LICENSE)。
