# Sparse-Loop Hybrid

**Local-layer looping from a 4B training study to a frozen-weight 2×/3× Qwen4-35B-A3B runtime**

**Yian Wang** · Independent Research · Technical report, December 2026

📄 **Paper:** [PDF](paper/paper.pdf) · [HTML](paper/paper.html) · [Markdown source](paper/paper.md) · [arXiv source](paper/arxiv/) (LaTeX, 18 pp.)
🤗 **Report repository:** [Shokou1/looped-qwen4-report](https://huggingface.co/Shokou1/looped-qwen4-report) (bilingual abstract, PDF, full evidence)
🤗 **Models:** [2x-q4](https://huggingface.co/Shokou1/Looped-Qwen4-35B-A3B-2x-q4) · [3x-q4](https://huggingface.co/Shokou1/Looped-Qwen4-35B-A3B-3x-q4) · [2x-q3](https://huggingface.co/Shokou1/Looped-Qwen4-35B-A3B-2x-q3) · [3x-q3](https://huggingface.co/Shokou1/Looped-Qwen4-35B-A3B-3x-q3)

**Collection:** [Looped Qwen4-35B-A3B](https://huggingface.co/collections/Shokou1/looped-qwen4-35b-a3b-6b14dcff7612721c640595b9) · **Project page:** [Space](https://huggingface.co/spaces/Shokou1/Looped-Qwen4)

[![Paper PDF](https://img.shields.io/badge/paper-PDF-1f4e8c.svg)](paper/paper.pdf)
[![Report on Hugging Face](https://img.shields.io/badge/Hugging%20Face-report-yellow.svg)](https://huggingface.co/Shokou1/looped-qwen4-report)
[![Collection](https://img.shields.io/badge/Hugging%20Face-collection-orange.svg)](https://huggingface.co/collections/Shokou1/looped-qwen4-35b-a3b-6b14dcff7612721c640595b9)
[![Project page](https://img.shields.io/badge/Hugging%20Face-Space-blue.svg)](https://huggingface.co/spaces/Shokou1/Looped-Qwen4)
[![2x-q4 downloads](https://img.shields.io/badge/dynamic/json?label=2x-q4%20downloads&query=%24.downloads&url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FShokou1%2FLooped-Qwen4-35B-A3B-2x-q4&color=brightgreen.svg)](https://huggingface.co/Shokou1/Looped-Qwen4-35B-A3B-2x-q4)
[![License: CC BY 4.0](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

---

## Abstract

We study **local-layer looping**: running a contiguous block of middle transformer layers more than once, with the same weights, in order to trade single-user decoding latency for reasoning and long-context quality. The report covers two connected efforts. First, **SLH (Sparse-Loop Hybrid)** retrains the middle 50% of the 32-layer Qwen3.5-4B text model — 12 Gated DeltaNet and 4 grouped-query attention layers — as a second pass, and compares six controlled variants (single pass with standard LoRA; independent versus shared second-pass KV; windowed second-pass KV; per-token FFN routing; learned idle ticks) under one fixed data, optimizer, and evaluation protocol. Under a 128-update budget the learned loop mixes only about 1.6% of the second-pass signal into the residual stream, and the paired quality differences between variants stay inside decoding noise; routing and idle ticks add cost without measurable benefit. Second, we implement the same idea at inference time on **Qwen4-35B-A3B**, a 40-layer hybrid Gated-DeltaNet / sparse-attention mixture-of-experts model with a 20B n-gram embedding, an MTP draft head, and a vision encoder. A patch to llama.cpp reruns zero-based layers 20–23 two or three times, with independent QSA key/value, indexer, and Gated DeltaNet recurrent/convolution state per pass; an optional writeback coefficient controls how the extra pass enters layer 24, and the official MTP head and vision projector remain usable. On an RTX 5090 Laptop (24 GB), the 2× build decodes at 14.11 ms/token versus 13.22 ms/token single-pass (+6.7%), and the cached state grows by 16.3 MiB per added pass at 4K context. Short-answer GPQA Diamond falls from 81/198 to 65/198 at full strength (19 gained, 35 lost; exact McNemar p = 0.040), while a half-strength writeback reaches 73/198. A code-repair example suggests a token-efficiency effect (3.7% fewer output tokens at equal test pass count), and we verify with official weights and projector that the looped runtime answers image questions, including exact transcription of rendered text. All numbers, negative results, hashes, and commands needed to repeat the measurements are released.

## 摘要

我们研究**局部层循环**：把中间一段连续的 Transformer 层用同一套权重多执行一到两遍，以单用户解码延迟换取推理与长上下文质量。本报告包含两条相互关联的工作。其一，**SLH（Sparse-Loop Hybrid）**把 32 层 Qwen3.5-4B 文本模型中间 50% 的层（12 个 Gated DeltaNet 与 4 个分组查询注意力层）作为第二遍重新训练，并在同一份数据、优化器与评测协议下比较六种受控变体（单遍加标准 LoRA；第二遍独立 KV 与共享 KV；窗口 KV；逐 token FFN 路由；可学习空转拍）。在 128 次更新预算下，学到的循环只把约 1.6% 的第二遍信号混入残差流，各变体之间的配对质量差异落在解码噪声内；路由与空转拍增加开销，却没有可测收益。其二，我们在推理期把同一想法实现在 **Qwen4-35B-A3B** 上——一个 40 层、Gated DeltaNet 与稀疏注意力混合的专家模型，带 20B n-gram 嵌入、MTP 草稿头与视觉编码器。我们给 llama.cpp 打补丁，让零起点编号第 20–23 层执行两遍或三遍，每遍独立维护 QSA 键值、索引器与 Gated DeltaNet 递推/卷积状态；可选的写回系数控制额外一遍如何进入第 24 层，官方 MTP 头与视觉投影文件仍可使用。在 RTX 5090 Laptop（24 GB）上，2× 版本解码为 14.11 ms/token，单遍为 13.22 ms/token（+6.7%）；4K 上下文下每增加一遍，缓存增加 16.3 MiB。短答 GPQA Diamond 从 81/198 降到 65/198（19 题由错变对、35 题由对变错，精确 McNemar p = 0.040），半强度写回为 73/198。一个代码修复样例提示可能存在 token 效率收益（测试通过数相同时输出 token 少 3.7%）；我们也用官方权重与投影文件验证了 looped 运行时能回答图像问题，包括逐字转录渲染文本。报告同时发布全部数字、负结果、文件哈希与复现命令。

## This repository

This repository holds **the paper only**:

| Path | Contents |
|---|---|
| `paper/paper.pdf` | The report (17 pages, preprint layout) |
| `paper/paper.html` | HTML rendering of the report |
| `paper/paper.md` | Markdown source |
| `paper/style.css`, `paper/build.py` | Stylesheet and Markdown-to-HTML build script |
| `paper/figures/` | All five figures and their generator (`make_figures.py`) |
| `assets/` | Download-count positioning snapshot (2026-12-07) and its source JSON |

## Where the rest lives

- **Measured evidence** (225 items with source file, locator, verbatim quote, and confidence labels; evidence digest; image-probe records): [Shokou1/looped-qwen4-report](https://huggingface.co/Shokou1/looped-qwen4-report)
- **Runtime, patches, launchers, probe scripts, quantised weights, and image input support**: the four model repositories listed above. Each contains `serve.py` (with `--mmproj`), `verify.py`, `verify_image.py`, `llama-qwen4-loop.patch`, the image smoke-test record, and the exact weight hashes.

## Headline results

| Result | Value |
|---|---|
| SLH trained loop, final gate | tanh γ = 0.0150–0.0166 (≈1.6% second-pass mix); no variant separates from the shared-KV control (p ≥ 0.5) |
| Per-token FFN routing (D) | +9.7% decode latency despite a 37.1% pass rate and 1.186× theoretical FFN FLOPs |
| Qwen4 2× decode cost | 13.223 → 14.105 ms/token (+6.67%), 75.63 → 70.90 tok/s |
| Qwen4 2× extra cache | 8 (QSA KV) + 2 (indexer) + 6.29 (GDN) = 16.29 MiB per pass at 4K |
| GPQA Diamond, full-strength 2× | 81/198 → 65/198 (19 gained / 35 lost, exact McNemar p = 0.040, uncorrected) |
| GPQA Diamond, half-strength 2× | 73/198 |
| GPQA Diamond, 3× (156-item subset) | 54 vs 66 for 1× on the same 156 items (p = 0.134) |
| Image input | all builds read `42` and three coloured shapes; regular-font "QWEN4 37" transcribed exactly |

The full results, the negative ones, and the statistical caveats are in the paper.

## Where the builds sit

![Looped-transformer derivatives with ≥25 B parameters](assets/looped-25b-position.png)

Snapshot of Hugging Face looped-transformer derivatives with **≥25 B parameters** (2026-12-07
23:12 Asia/Shanghai, source data in `assets/looped-25b-2026-12-07.json`). The four Looped Qwen4
builds carry the highest cumulative download counts in this set (6,725 / 3,474 / 2,214 / 1,574),
followed by other Qwen4-35B loop derivatives and the Qwen3.8-27B loop derivatives. Likes remain
low, and several listed repositories have zero query-counted downloads, so likes and downloads
are not directly comparable. Download counts are batch-updated and include traffic from the
Qwen4 release. This is a positioning snapshot, not a quality claim.

## Data sources and provenance

- Base weights: `Qwen/Qwen4-35B-A3B` @ `849378c8db0d4537b7c6731738147378729d8920` (Apache-2.0).
- Text GGUF Q4_K_M and MTP sidecar: `ggml-org/Qwen4-35B-A3B-GGUF` @ `139730111990ae9f6dee8c4660d15a3b7a127c95`; UD-Q3_K_XL: `unsloth/Qwen4-35B-A3B-GGUF` @ `3ef64303abd0e81681d257437fc35d1ab0d49519`.
- Vision projector: `mmproj-Qwen4-35B-A3B-BF16.gguf`, 902,822,368 B, SHA-256 `1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab`.
- Runtime: llama.cpp commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`; CUDA 12.8, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=120`.
- SLH base: `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
- Evaluation data: GPQA Diamond (archive SHA-256 recorded in the run protocol), GSM8K, filtered MBPP, held-out natural text from NLTK corpora.

## License

- Paper text and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The two build scripts in `paper/`: MIT.
- Model weights and the vision projector are distributed under Apache-2.0 by their original publishers.

## Citation

```bibtex
@techreport{wang2026sparseloop,
  title  = {Sparse-Loop Hybrid: Local-Layer Looping from a 4B Training Study to a Frozen-Weight 2x/3x Qwen4-35B-A3B Runtime},
  author = {Wang, Yian},
  institution = {Independent Research},
  year   = {2026},
  month  = {December},
  url    = {https://github.com/ShokouP/looped-qwen4}
}
```
