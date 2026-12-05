# Sparse-Loop Hybrid: Local-Layer Looping from a 4B Training Study to a Frozen-Weight 2×/3× Qwen4-35B-A3B Runtime

**Yian Wang** · Independent Research · Technical report, December 2026

📄 **Paper:** [PDF](paper/paper.pdf) · [HTML](paper/paper.html) · [Markdown source](paper/paper.md)
🤗 **Models:** [2× Q4](https://huggingface.co/Shokou1/looped-qwen4-35b) · [3× Q4](https://huggingface.co/Shokou1/looped-qwen4-35b-3x-q4) · [2× Q3](https://huggingface.co/Shokou1/looped-qwen4-35b-2x-q3) · [3× Q3](https://huggingface.co/Shokou1/looped-qwen4-35b-3x-q3)

---

## Abstract

We study **local-layer looping**: running a contiguous block of middle transformer layers more than once, with the same weights, in order to trade single-user decoding latency for reasoning and long-context quality. The report covers two connected efforts. First, **SLH (Sparse-Loop Hybrid)** retrains the middle 50% of the 32-layer Qwen3.5-4B text model — 12 Gated DeltaNet and 4 grouped-query attention layers — as a second pass, and compares six controlled variants (single pass with standard LoRA; independent versus shared second-pass KV; windowed second-pass KV; per-token FFN routing; learned idle ticks) under one fixed data, optimizer, and evaluation protocol. Under a 128-update budget the learned loop mixes only about 1.6% of the second-pass signal into the residual stream, and the paired quality differences between variants stay inside decoding noise; routing and idle ticks add cost without measurable benefit. Second, we implement the same idea at inference time on **Qwen4-35B-A3B**, a 40-layer hybrid Gated-DeltaNet / sparse-attention mixture-of-experts model with a 20B n-gram embedding, an MTP draft head, and a vision encoder. A patch to llama.cpp reruns zero-based layers 20–23 two or three times, with independent QSA key/value, indexer, and Gated DeltaNet recurrent/convolution state per pass; an optional writeback coefficient controls how the extra pass enters layer 24, and the official MTP head and vision projector remain usable. On an RTX 5090 Laptop (24 GB), the 2× build decodes at 14.11 ms/token versus 13.22 ms/token single-pass (+6.7%), and the cached state grows by 16.3 MiB per added pass at 4K context. Short-answer GPQA Diamond falls from 81/198 to 65/198 at full strength (19 gained, 35 lost; exact McNemar p = 0.040), while a half-strength writeback reaches 73/198. A code-repair example suggests a token-efficiency effect (3.7% fewer output tokens at equal test pass count), and we verify with official weights and projector that the looped runtime answers image questions, including exact transcription of rendered text. All numbers, negative results, hashes, and commands needed to repeat the measurements are released.

## 摘要

我们研究**局部层循环**：把中间一段连续的 Transformer 层用同一套权重多执行一到两遍，以单用户解码延迟换取推理与长上下文质量。本报告包含两条相互关联的工作。其一，**SLH（Sparse-Loop Hybrid）**把 32 层 Qwen3.5-4B 文本模型中间 50% 的层（12 个 Gated DeltaNet 与 4 个分组查询注意力层）作为第二遍重新训练，并在同一份数据、优化器与评测协议下比较六种受控变体（单遍加标准 LoRA；第二遍独立 KV 与共享 KV；窗口 KV；逐 token FFN 路由；可学习空转拍）。在 128 次更新预算下，学到的循环只把约 1.6% 的第二遍信号混入残差流，各变体之间的配对质量差异落在解码噪声内；路由与空转拍增加开销，却没有可测收益。其二，我们在推理期把同一想法实现在 **Qwen4-35B-A3B** 上——一个 40 层、Gated DeltaNet 与稀疏注意力混合的专家模型，带 20B n-gram 嵌入、MTP 草稿头与视觉编码器。我们给 llama.cpp 打补丁，让零起点编号第 20–23 层执行两遍或三遍，每遍独立维护 QSA 键值、索引器与 Gated DeltaNet 递推/卷积状态；可选的写回系数控制额外一遍如何进入第 24 层，官方 MTP 头与视觉投影文件仍可使用。在 RTX 5090 Laptop（24 GB）上，2× 版本解码为 14.11 ms/token，单遍为 13.22 ms/token（+6.7%）；4K 上下文下每增加一遍，缓存增加 16.3 MiB。短答 GPQA Diamond 从 81/198 降到 65/198（19 题由错变对、35 题由对变错，精确 McNemar p = 0.040），半强度写回为 73/198。一个代码修复样例提示可能存在 token 效率收益（测试通过数相同时输出 token 少 3.7%）；我们也用官方权重与投影文件验证了 looped 运行时能回答图像问题，包括逐字转录渲染文本。报告同时发布全部数字、负结果、文件哈希与复现命令。

---

## Repository contents

| Path | Contents |
|---|---|
| `paper/` | LaTeX-style report as PDF, HTML, and Markdown, with the stylesheet, the build script, and all figures (`paper/figures/`) |
| `evidence/numbers.json` | 225 measured/derived/stated items, each with value, source file, locator, verbatim quote, and confidence label |
| `evidence/inventory.md` | Human-readable digest of the same evidence, plus a "Gaps and cautions" section |
| `evidence/image-input-smoke.json` | Exact image-probe answers for the 1×/2×/3× builds, image SHA-256 values, runtime log lines, and the vision-projector hash |
| `repro/serve.py` | llama.cpp launcher with `--mmproj` image support (release copy) |
| `repro/verify_image.py` | Self-contained image probe: generates the test images, sends `image_url` requests, checks keywords, writes the record |
| `repro/verify.py`, `repro/verify_matrix.py` | Text smoke test and the full 1×/2×/3× comparison helper |
| `repro/llama-qwen4-loop.patch` | Runtime patch: repeats zero-based layers 20–23, per-pass attention/recurrent caches |
| `repro/qwen4-loop-mtp-writeback.patch` | Optional second-pass writeback coefficient |
| `repro/README.md` | Step-by-step reproduction instructions |

## Reproduction (short version)

```bash
# 1. runtime
git init llama.cpp
git -C llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp.git 59b716523f1ba73be12a9f0f51eb4c072b7fa523
git -C llama.cpp checkout --detach FETCH_HEAD
git -C llama.cpp apply "$PWD/repro/llama-qwen4-loop.patch"
docker build -f repro/Dockerfile -t qwen4-loop-local:59b7165 llama.cpp

# 2. weights and vision projector (see repro/README.md for hashes)
hf download Shokou1/looped-qwen4-35b --local-dir ./looped-qwen4-35b
hf download ggml-org/Qwen4-35B-A3B-GGUF-old --include mmproj-Qwen4-35B-A3B-BF16.gguf --local-dir ./models

# 3. serve the 2x build with image input
python repro/serve.py 2x-q4 --models ./looped-qwen4-35b --context 4096 \
  --mmproj ./models/mmproj-Qwen4-35B-A3B-BF16.gguf

# 4. probes
python repro/verify.py 2x-q4 --out smoke.json
python repro/verify_image.py 2x-q4 --port 8019 --out image-smoke.json
```

## Headline results

| Result | Value |
|---|---|
| SLH trained loop, final gate | tanh γ = 0.0150–0.0166 (≈1.6% second-pass mix); no variant separates from shared-KV control (p ≥ 0.5) |
| Per-token FFN routing (D) | +9.7% decode latency despite 37.1% pass rate and 1.186× theoretical FFN FLOPs |
| Qwen4 2× decode cost | 13.223 → 14.105 ms/token (+6.67%), 75.63 → 70.90 tok/s |
| Qwen4 2× extra cache | 8 (QSA KV) + 2 (indexer) + 6.29 (GDN) = 16.29 MiB per pass at 4K |
| GPQA Diamond, full-strength 2× | 81/198 → 65/198 (19 gained / 35 lost, exact McNemar p = 0.040, uncorrected) |
| GPQA Diamond, half-strength 2× | 73/198 |
| GPQA Diamond, 3× (156-item subset) | 54 vs 66 for 1× on the same 156 items (p = 0.134) |
| MSW code repair (stated in release card) | 6/6 tests in both; 8,557 vs 8,888 output tokens (−3.7%) |
| Image input | all builds read `42` and three coloured shapes; regular-font "QWEN4 37" transcribed exactly; seven-segment `37` misread as `31` in every build |

The full results, including the negative ones and the statistical caveats, are in the paper.

## Data sources and provenance

- Base weights: `Qwen/Qwen4-35B-A3B` @ `849378c8db0d4537b7c6731738147378729d8920` (Apache-2.0).
- Text GGUF Q4_K_M and MTP sidecar: `ggml-org/Qwen4-35B-A3B-GGUF` @ `139730111990ae9f6dee8c4660d15a3b7a127c95`; UD-Q3_K_XL: `unsloth/Qwen4-35B-A3B-GGUF` @ `3ef64303abd0e81681d257437fc35d1ab0d49519`.
- Vision projector: `mmproj-Qwen4-35B-A3B-BF16.gguf`, 902,822,368 B, SHA-256 `1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab`.
- Runtime: llama.cpp commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`; CUDA 12.8, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=120`.
- SLH base: `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
- Evaluation data: GPQA Diamond (archive SHA-256 recorded in the run protocol), GSM8K, filtered MBPP, held-out natural text from NLTK corpora.

## License

- Paper text and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Code and patches (`repro/`, `paper/build.py`, `paper/figures/make_figures.py`): MIT.
- Model weights and the vision projector are redistributed by their original publishers under Apache-2.0; see the Hugging Face model repositories.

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
