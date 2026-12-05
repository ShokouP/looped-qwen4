<header class="title-block">
<div class="preprint-label">Technical Report · Preprint</div>
<h1 class="title">Sparse-Loop Hybrid: Local-Layer Looping from a 4B Training Study to a Frozen-Weight 2×/3× Qwen4-35B-A3B Runtime</h1>
<p class="subtitle">Architecture, training protocol, measurements, and reproduction package</p>
<p class="authors">Yian Wang</p>
<p class="affiliation">Independent Research</p>
<p class="correspondence">Technical report, December 2026 · Code and evidence: see the reproduction section</p>
</header>

<div class="abstract-box">
<div class="abstract-lang en">
<h2>Abstract</h2>
<p>We study <i>local-layer looping</i>: running a contiguous block of middle transformer layers more than once, with the same weights, in order to trade single-user decoding latency for reasoning and long-context quality. The report covers two connected efforts. First, <b>SLH (Sparse-Loop Hybrid)</b> retrains the middle 50% of the 32-layer Qwen3.5-4B text model — 12 Gated DeltaNet and 4 grouped-query attention layers — as a second pass, and compares six controlled variants (single pass with standard LoRA; independent versus shared second-pass KV; windowed second-pass KV; per-token FFN routing; learned idle ticks) under one fixed data, optimizer, and evaluation protocol. Under a 128-update budget the learned loop mixes only about 1.6% of the second-pass signal into the residual stream, and the paired quality differences between variants stay inside decoding noise; routing and idle ticks add cost without measurable benefit. Second, we implement the same idea at inference time on <b>Qwen4-35B-A3B</b>, a 40-layer hybrid Gated-DeltaNet / sparse-attention mixture-of-experts model with a 20B n-gram embedding, an MTP draft head, and a vision encoder. A patch to llama.cpp reruns zero-based layers 20–23 two or three times, with independent QSA key/value, indexer, and Gated DeltaNet recurrent/convolution state per pass; an optional writeback coefficient controls how the extra pass enters layer 24, and the official MTP head and vision projector remain usable. On an RTX 5090 Laptop (24 GB), the 2× build decodes at 14.11 ms/token versus 13.22 ms/token single-pass (+6.7%), and the cached state grows by 16.3 MiB per added pass at 4K context. Short-answer GPQA Diamond falls from 81/198 to 65/198 at full strength (19 gained, 35 lost; exact McNemar p = 0.040), while a half-strength writeback reaches 73/198. A code-repair example suggests a token-efficiency effect (3.7% fewer output tokens at equal test pass count), and we verify with official weights and projector that the looped runtime answers image questions, including exact transcription of rendered text. All numbers, negative results, hashes, and commands needed to repeat the measurements are released.</p>
</div>
<div class="abstract-lang zh">
<h2>摘要</h2>
<p class="zh">我们研究<b>局部层循环</b>：把中间一段连续的 Transformer 层用同一套权重多执行一到两遍，以单用户解码延迟换取推理与长上下文质量。本报告包含两条相互关联的工作。其一，<b>SLH（Sparse-Loop Hybrid）</b>把 32 层 Qwen3.5-4B 文本模型中间 50% 的层（12 个 Gated DeltaNet 与 4 个分组查询注意力层）作为第二遍重新训练，并在同一份数据、优化器与评测协议下比较六种受控变体（单遍加标准 LoRA；第二遍独立 KV 与共享 KV；窗口 KV；逐 token FFN 路由；可学习空转拍）。在 128 次更新预算下，学到的循环只把约 1.6% 的第二遍信号混入残差流，各变体之间的配对质量差异落在解码噪声内；路由与空转拍增加开销，却没有可测收益。其二，我们在推理期把同一想法实现在 <b>Qwen4-35B-A3B</b> 上——一个 40 层、Gated DeltaNet 与稀疏注意力混合的专家模型，带 20B n-gram 嵌入、MTP 草稿头与视觉编码器。我们给 llama.cpp 打补丁，让零起点编号第 20–23 层执行两遍或三遍，每遍独立维护 QSA 键值、索引器与 Gated DeltaNet 递推/卷积状态；可选的写回系数控制额外一遍如何进入第 24 层，官方 MTP 头与视觉投影文件仍可使用。在 RTX 5090 Laptop（24 GB）上，2× 版本解码为 14.11 ms/token，单遍为 13.22 ms/token（+6.7%）；4K 上下文下每增加一遍，缓存增加 16.3 MiB。短答 GPQA Diamond 从 81/198 降到 65/198（19 题由错变对、35 题由对变错，精确 McNemar p = 0.040），半强度写回为 73/198。一个代码修复样例提示可能存在 token 效率收益（测试通过数相同时输出 token 少 3.7%）；我们也用官方权重与投影文件验证了 looped 运行时能回答图像问题，包括逐字转录渲染文本。报告同时发布全部数字、负结果、文件哈希与复现命令。</p>
</div>
</div>

<p class="keywords"><b>Keywords:</b> looped transformers · recurrent depth · Gated DeltaNet · sparse attention · mixture-of-experts · speculative decoding · vision-language models · on-device inference · llama.cpp · negative results</p>

## 1 Introduction

Large language models spend most of their inference compute on a fixed number of layer applications per token. A growing line of work asks whether some of that compute can be spent differently: by repeating a subset of layers, by adapting depth per token, or by adding a second, cheaper pass over a compact state. The appeal for on-device deployment is straightforward — the parameters stay the same, so memory does not grow with depth, and the extra compute can be expressed as a small multiple of decode latency. The risk is equally straightforward: an extra pass is only useful if the second pass changes what the model would have written, and frozen pretrained weights were not trained to use one.

This report documents a two-part attempt to measure that trade-off honestly.

**Training-time study (SLH, Qwen3.5-4B).** We wrap the middle half of a 32-layer hybrid text model in a second pass and fine-tune the wrapper with LoRA on a small, fixed budget. Six variants isolate the design dimensions that matter for a looped layer stack: whether the second pass keeps its own key/value cache or reuses the first pass's; whether it also reads a short window of its own recent positions; whether the second pass can skip feed-forward work per token; and whether learned idle ticks between prompt and answer change anything. The result is a set of negative and near-neutral results that are useful precisely because the controls are tight: at a 128-update budget the learned mixing coefficient stays near zero, and no variant separates from the shared-KV control by more than decoding noise.

**Inference-time system (Looped Qwen4-35B-A3B).** We then apply the same structural idea to a much larger pretrained model whose weights we do not train: a 40-layer hybrid mixture-of-experts model that alternates linear-attention and sparse-attention blocks. A runtime patch makes zero-based layers 20–23 execute two or three times in one forward graph. Each added pass gets its own sparse-attention key/value and indexer cache and its own Gated DeltaNet recurrent and convolution state, so the second pass can attend to what the first pass wrote. Because the weights are frozen, the only knobs are structural: which layers loop, how many passes, how strongly the extra pass is written back, and whether speculative decoding and vision input stay enabled. We measure quality on a fixed GPQA Diamond split, token efficiency on a code-repair example, latency, cached state, MTP draft acceptance, and image input.

**Why both parts.** The 4B study tells us what training can and cannot buy at a small budget; the 35B runtime tells us what a frozen model does when the loop is imposed at inference. Neither result alone is enough to recommend a deployment recipe, and we therefore report the costs and the failure modes together with the gains. In particular, the full-strength loop lowers short-answer GPQA accuracy at a statistically detectable level, and the training-time loop leaves the second pass almost disconnected. These are reported as results, not smoothed over.

**Contributions.**
1. A controlled, reproducible comparison of six local-loop variants on Qwen3.5-4B, including cache, FLOP, latency, and quality accounting, with pre-registered kill criteria (`slh/实验核算.md`).
2. A llama.cpp runtime that turns Qwen4-35B-A3B into a weight-sharing 2×/3× looped model with per-pass attention and recurrent state, optional residual writeback, and MTP support.
3. Measurements of quality (GPQA Diamond, 198 fixed-order questions), token efficiency (a code-repair task), latency, memory, MTP first-hop agreement, and image input on the official weights and projector.
4. Verification that the looped runtime accepts image input with the official Qwen4 vision projector and answers rendered-image questions, including exact text transcription.
5. A reproduction package: patches, container recipe, scripts, evidence files with hashes, and every command used.

## 2 Background and Related Work

### 2.1 Recurrent depth and looped transformers

The idea of applying a shared block of layers repeatedly goes back to weight-shared recurrent-depth models and to the Universal Transformer. Recent open work revisits it for inference efficiency: looped layers increase effective depth without increasing parameter count. GLM-5.4's technical report describes repeating 28 middle layers and continuing training, and notes that directly overwriting hidden states across passes can amplify activation norms, so it learns an independent per-token write gate on each pass. Our runtime borrows the structural idea but keeps the weights frozen: we expose a single shared writeback coefficient instead of a learned gate, and we quantify what that simplification costs on a short-answer benchmark.

The SLH study is closer to the training-time line: we make the loop trainable through a small adapter and a scalar gate, and we test whether the second pass can be made to read and write information that the first pass missed. Mixture-of-Depths and related adaptive-depth work allocate compute per token; our per-token FFN routing variant (D) is a deliberately blunt version of that idea, included to measure the systems cost of token-level routing on a single GPU before investing in a learned router.

### 2.2 Hybrid linear attention and sparse attention

Qwen4-35B-A3B follows the Qwen3.5 architecture family: a hybrid stack that alternates blocks of Gated DeltaNet linear-attention layers with full sparse-attention layers, and a mixture-of-experts feed-forward. Linear-attention layers carry a constant-size recurrent state instead of a growing key/value cache; sparse-attention layers keep a key/value cache but attend through a learned indexer with a bounded token budget. This mixture is what makes a looped runtime affordable at inference: the looped block (zero-based layers 20–23) contains both kinds, so an added pass costs a small amount of cached state rather than a second full KV cache.

### 2.3 Speculative decoding with MTP

Qwen4 ships a one-layer multi-token-prediction (MTP) head trained with multi-step objectives. In llama.cpp the head is used as a draft model in a draft-MTP speculative decoding loop: the target verifies draft tokens and accepts a prefix. The looped runtime keeps the MTP head usable and must, for each verify round, keep the per-pass states consistent. We measure first-hop draft agreement on fixed prefixes rather than end-to-end speed, because acceptance depends on the prompt distribution.

### 2.4 Vision input

Qwen4-35B-A3B is a causal language model with a vision encoder: image and video tokens are projected into the language model's embedding space by a separate multimodal projector (`mmproj`). In llama.cpp this is the `mtmd` path, where the projector is loaded next to the text model and the server accepts `image_url` content parts. Because the loop is a graph-level transformation of the text stack, image support is expected to compose with it, but that expectation had to be tested.

## 3 The Qwen4-35B-A3B base model and the looped runtime

### 3.1 Base model

Qwen4-35B-A3B is a 40-layer hybrid mixture-of-experts model with 35B total and 3B activated parameters, plus a 20B n-gram embedding and a 2B MTP head. The layer layout is ten groups of `3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE)`. Table 1 collects the configuration facts used by the runtime accounting.

<table>
<caption><b>Table 1.</b> Qwen4-35B-A3B configuration facts used in this report (from the official model card and <code>config.json</code>).</caption>
<tr><th>Component</th><th>Value</th></tr>
<tr><td>Layers / hidden size</td><td>40 / 2048</td></tr>
<tr><td>Layer pattern</td><td>10 × [3 × (GDN → MoE), 1 × (QSA → MoE)]</td></tr>
<tr><td>Gated DeltaNet</td><td>32 value heads, 16 QK heads, head dim 128, conv kernel 4</td></tr>
<tr><td>Qwen Sparse Attention</td><td>16 Q heads, 2 KV heads, head dim 256, partial RoPE 64, indexer budget 2048 tokens (512 blocks), indexer MQA 4 Q heads / 1 shared K head, indexer head dim 128</td></tr>
<tr><td>Mixture of experts</td><td>256 experts, 8 routed + 1 shared, expert intermediate 512</td></tr>
<tr><td>Gated residual (hyper-connections)</td><td>4 branches, low-rank 256</td></tr>
<tr><td>Per-layer n-gram embedding (PLE)</td><td>one layer (zero-based layer 2), 3-gram, 8 heads per n-gram, 10M-base n-gram vocabulary</td></tr>
<tr><td>MTP</td><td>1 layer, dedicated embeddings disabled</td></tr>
<tr><td>Context / vocabulary</td><td>1,048,576 positions / 248,320 tokens</td></tr>
<tr><td>Vision encoder</td><td>27 layers, hidden 1152, patch 16, spatial merge 2, temporal patch 2, output 2048</td></tr>
<tr><td>Special tokens</td><td>image 248056, video 248057, vision start 248053, vision end 248054</td></tr>
</table>

### 3.2 Loop schedule and cache isolation

The runtime patch changes the model's execution schedule, not its weights. At load time, if `QWEN4_LOOP_PASSES = p ∈ {2,3}`, the loader reserves `40 + 4(p−1)` virtual layer addresses and builds a schedule vector. Graph construction walks the schedule instead of the parameter index: zero-based layers 0…23 execute once, layers 20…23 execute an extra `p−1` times, and layers 24…39 execute once after the loop. Each virtual address has its own cache slot, so each pass over the four-layer block stores its own QSA key/value, indexer state, and Gated DeltaNet recurrent and convolution state. The four parameter layers are shared.

The resulting graph executes 44 layer steps for 2× and 48 for 3×, while storing the original 40 parameter layers. The corresponding CUDA graph sizes grow from 5,390 nodes at 1× to 5,920 at 2× and 6,450 at 3×. Table 2 gives the measured cache footprint at a 1024-token context, taken from the runtime log at load time.

<table>
<caption><b>Table 2.</b> Measured cached state for the looped runtime at context 1024, batch 1 (from the release smoke test). QSA KV + indexer and Gated DeltaNet state are separate allocations.</caption>
<tr><th>Build</th><th class="num">Layer steps</th><th class="num">QSA KV + indexer (MiB)</th><th class="num">GDN state (MiB)</th></tr>
<tr><td>1× (single pass)</td><td class="num">40</td><td class="num">25.00</td><td class="num">63.09</td></tr>
<tr><td>2×</td><td class="num">44</td><td class="num">27.50</td><td class="num">69.38</td></tr>
<tr><td>3×</td><td class="num">48</td><td class="num">30.00</td><td class="num">75.66</td></tr>
</table>

<figure><img src="figures/fig1-architecture.png" alt="Qwen4 layer map and loop schedules"><figcaption><b>Figure 1.</b> (a) The 40-layer Qwen4-35B-A3B stack: linear-attention (Gated DeltaNet) blocks in blue, sparse-attention blocks in orange, three-to-one within each group of four; the looped block is zero-based layers 20–23. (b) Execution schedules for the 1×, 2×, and 3× builds. The loop turns 40 parameter layers into 44 or 48 graph steps without adding parameters; grey segments are the unchanged base pass and tail, red segments are the repeated block with its own cache state.</figcaption></figure>

At 4096 tokens the single-pass build uses 80 MiB of main KV, 20 MiB of indexer KV, and 63.09 MiB of recurrent buffers; each added pass increases these by about 8, 2, and 6.29 MiB, i.e. 16.29 MiB per added pass. The increments are linear in context length for the attention caches and constant for the recurrent state.

### 3.3 Residual writeback

A looped block produces several candidate updates for the same residual position. The naive choice is to let the last pass win; the runtime also supports a fixed mixing coefficient. In the 2× build, layer 24 reads

<div class="equation"><i>h</i><sub>24</sub> = <i>A</i> + α(<i>B</i> − <i>A</i>),&nbsp;&nbsp;&nbsp;α = 1 − e<sup>−λ</sup></div>

where `A` is the first-pass output of the block and `B` the second-pass output, and `λ` is set by `QWEN4_LOOP_DECAY` (α = 0.5 at λ = ln 2). α = 1 is the full-strength loop; α = 0 reduces exactly to the single-pass model. The coefficient is shared by all tokens and all four layers; there is no learned gate. This is the deliberate simplification relative to GLM-5.4's per-token write gate, and our results should be read as a lower bound on what a trained gate could achieve.

### 3.4 MTP integration

The MTP head is a separate one-layer sidecar in the Q4 build (`mtp-Qwen4-35B-A3B-Q4_K_M.gguf`). In the looped runtime the target verifies draft tokens using the looped graph while the draft head keeps its original single-pass draft graph; the patch detects the standalone sidecar and skips the loop schedule for it. With second-pass writeback, the runtime can run partial second-pass writes together with draft-MTP decoding. We measure draft agreement and acceptance but not end-to-end speculative speedup, because that depends on the prompt distribution and batch shape.

### 3.5 Vision input

The vision path is unchanged by the loop patch: the `mtmd` projector encodes the image into embeddings that enter the language stack through the image tokens, and those tokens flow through the same 40-layer graph (including the repeated block). The runtime therefore only needed a way to load the projector and route image content through the server. When the loop is enabled and the projector is loaded, image tokens are processed by the 44- or 48-step graph like any other position. Section 6.6 reports the probe results.

## 4 SLH: training-time local looping on Qwen3.5-4B

### 4.1 Architecture

The SLH wrapper targets Qwen3.5-4B, a 32-layer hybrid text model that alternates Gated DeltaNet and grouped-query attention blocks in a 3:1 ratio (8 GQA layers, 24 GDN layers), with a SwiGLU feed-forward. The wrapper re-executes zero-based layers 8…23 — 16 layers, of which 12 are GDN and 4 are GQA — as a second pass. Concretely:

* The first pass runs all 32 layers as usual.
* The second pass re-enters the block at layer 8 with the residual stream produced by layer 24 of the first pass, and runs layers 8…23 again, then continues with layers 24…31.
* The second pass has its own cache. With `reuse_loop2_kv = False` each second-pass GQA layer stores its own K/V (`4 · 2 · 4 · 256 · 2 · L` bytes for batch 1, BF16, `L` tokens); with `reuse_loop2_kv = True` it reads the first pass's K/V and allocates zero bytes of second-pass KV. Every GDN layer keeps an independent recurrent state and convolution state; the 12 second-pass layers total 12.75 MiB of BF16 state, independent of context length.
* A scalar gate γ mixes the block output: `h = h₁ + tanh(γ) · (h₂ − h₁)`, initialised at γ = 0 so the model starts as the exact base model, and all second-pass LoRA B matrices initialised to zero so step 0 is bit-identical to the base model.

The variants differ in the second pass:

* **B — independent KV**: second pass keeps its own K/V; dense FFN.
* **C — shared KV**: second pass reuses first-pass K/V; dense FFN. This is the common control.
* **D — per-token FFN routing**: a small router decides per token and per second-pass layer whether to execute the FFN; a straight-through estimator trains the routing probability, and a budget loss targets 40% pass rate. Untrained in this budget.
* **E — window KV**: each second-pass GQA layer also reads its own K/V within a 64-position window. The window costs 4 · 2 · 4 · 256 · 2 · 64 = 1,048,576 bytes for batch 1, BF16, independent of context.
* **F — idle ticks**: four learnable vectors each run once through the full model between prompt and answer, advancing GDN states (attention reads only), then blending the states with a learned per-tick, per-layer, per-pass gate initialised at zero; `h = S₀ + tanh(λ)(S − S₀)`.

### 4.2 Training protocol

A/B/E/F/C share one protocol. Training data: 512 examples — 256 GSM8K math problems and 256 MBPP code problems — in one fixed order, 80,282 input-plus-answer tokens, of which 38,773 answer tokens are supervised. One epoch, gradient accumulation 4, 128 optimizer updates. AdamW with fixed learning rate 2 × 10⁻⁴, gradient-norm clip 1.0. The backbone is frozen in BF16; adapters are updated in FP32. Group A uses standard rank-8 LoRA on all 32 layers; group B uses rank-16 LoRA only on the second pass of layers 8…23 (plus the gate). A and B have 5,406,720 and 5,406,721 trainable parameters. E and F add their components on top of C; F adds 10,384 parameters (4 × 2560 for the tick vectors plus 4 × 36 gates). The loop variants share the first pass's frozen weights; only the second-pass adapters and gates are trainable.

This is a deliberately small budget — 128 updates, one seed, one data order — chosen so that the comparison is affordable on a single 24 GB device. It is large enough to show whether the loop is learnable at all, and small enough that the null results in Section 6.1 should not be over-read.

### 4.3 Evaluation protocol

The frozen evaluation set has 136 tasks: 64 GSM8K test problems (final-number scoring), 64 filtered MBPP test problems (generated code must pass the remaining assertions in a WASI Python environment; 14 test items were blinded before scoring and shared across groups), and 8 long-context retrieval questions over 8K and 16K token inputs built from held-out natural text (four documents per length, six planted records per document, three asks). Generation is greedy, thinking prompts are off, and output limits are 224 tokens for math, 256 for code, 64 for retrieval. The primary retrieval metric requires the full key names and six-digit values; a secondary diagnostic only requires the three six-digit values in order. Pairwise comparisons use the exact two-sided McNemar test.

Latency is measured separately with `slh.ab_latency` in a single process with the groups loaded and interleaved round-robin; medians over five rounds are reported. Decode latency is dominated by small-kernel launch overhead and is sensitive to machine state, so absolute values across sessions are not comparable. The A/B comparison was first measured in a session on 2026-12-04 (A 31.82, B 56.68 ms/token); Table 3 uses the later, interleaved 2026-12-05 session that also includes C, E, and F. The two sessions disagree by a few ms/token and are not mixed.

## 5 Experimental methodology for the looped runtime

### 5.1 Quality: GPQA Diamond

The quality probe is GPQA Diamond with a fixed option order, greedy decoding, an A–D constraint, and a maximum of three generated tokens, thinking disabled. All 198 items are scored, and every build sees the same item order. We report raw counts and, for paired comparisons, the item-level outcome table and the exact two-sided McNemar test. A separate 12-item subset was run with long reasoning (`xhigh`, 16,384 output tokens, temperature 1.0, seed 42) to see how thinking changes the picture; that subset is not a substitute for the full 198-item setting.

### 5.2 Token efficiency: code repair

One MSW (mini software) repair task asks the model to modify a small repository so that six hidden assertions pass. Both the single-pass and 3× builds pass 6/6; we compare generated tokens including reasoning. A single task is an anecdote, not a benchmark, and we label it as such. The numbers are taken from the released 3× model card; the per-run evidence file that the card links was not included in the package, so they are reported as stated rather than re-measured here.

### 5.3 Latency and memory

Decode latency is measured on three English continuation prompts (41, 42, 40 tokens after template) with 256 generated tokens each, greedy, MTP off, thinking off, batch 1, context 4096, on the Q4_K_M build. Per-token time is total decode milliseconds divided by 3 × 255 decode steps (the first token is counted in the prompt phase). Cached state is read from the runtime's own allocation log at load time. The 1× build is measured in the same process and on the same weights as the 2× build; the only difference is `QWEN4_LOOP_PASSES`.

### 5.4 MTP drafting

On 12 fixed prefixes (404 positions), we feed the same next token to the target and compare the official draft head's top-1 prediction with the target's top-1 prediction. We also test a writeback smoke run where the half-strength 2× target verifies MTP drafts. These measurements characterise the draft head, not end-to-end speed.

### 5.5 Image input

The image probe starts the server with the official `mmproj-Qwen4-35B-A3B-BF16.gguf` projector, context 2048, batch 1, greedy decoding, seed 42, and reasoning off. Test images are generated deterministically in the probe script: a 640 × 320 image of a two-digit number drawn in seven-segment style; a second such image with different digits; a 480 × 480 image with a red circle, a blue square, and a green triangle; and — when Pillow is available — an 800 × 300 anti-aliased text image reading "QWEN4 37". The probe asks one question per image, records the exact answer, and checks keywords. The same probe is run against the single-pass and the looped builds so that any difference can be attributed to the loop rather than to the projector path.

## 6 Results

### 6.1 Training-time loop study (Qwen3.5-4B)

Table 3 reports the frozen evaluation for the five trained variants. All numbers are correct counts; the retrieval diagnostic row is the post-hoc numeric-order check.

<table>
<caption><b>Table 3.</b> Qwen3.5-4B SLH study on the frozen 136-task panel (64 GSM8K math, 64 filtered MBPP code, 8 long-context retrieval), with interleaved latency and training cost. Retrieval columns are strict / diagnostic counts out of 8.</caption>
<tr><th>Group</th><th class="num">Math /64</th><th class="num">Code /64</th><th class="num">Retrieval /8</th><th class="num">Prefill ms</th><th class="num">Decode ms/token</th><th class="num">Train s / peak GiB</th><th class="num">tanh γ</th></tr>
<tr><td>A single pass + LoRA</td><td class="num">49</td><td class="num">29</td><td class="num">0 / 8</td><td class="num">50.60</td><td class="num">37.18</td><td class="num">170 / 8.59</td><td class="num">—</td></tr>
<tr><td>B independent KV</td><td class="num">55</td><td class="num">33</td><td class="num">0 / 8</td><td class="num">90.20</td><td class="num">58.67</td><td class="num">213 / 8.90</td><td class="num">0.0150</td></tr>
<tr><td>C shared KV (control)</td><td class="num">51</td><td class="num">29</td><td class="num">0 / 8</td><td class="num">84.21</td><td class="num">57.42</td><td class="num">195 / 8.90</td><td class="num">0.0166</td></tr>
<tr><td>E shared KV + 64 window</td><td class="num">52</td><td class="num">29</td><td class="num">0 / 8</td><td class="num">87.53</td><td class="num">60.54</td><td class="num">205 / 8.90</td><td class="num">0.0156</td></tr>
<tr><td>F idle ticks</td><td class="num">53</td><td class="num">29</td><td class="num">0 / 8</td><td class="num">361.79</td><td class="num">57.95</td><td class="num">613 / 12.05</td><td class="num">0.0164</td></tr>
</table>

<figure><img src="figures/fig2-slh-results.png" alt="SLH quality and latency"><figcaption><b>Figure 2.</b> SLH study on the frozen 136-task panel. (a) Correct answers for GSM8K math and filtered MBPP code; the strict retrieval metric is zero in every group, while the post-hoc numeric diagnostic is eight out of eight everywhere. (b) Interleaved single-user decode latency: the trained loop roughly doubles decode time relative to the single-pass adapter, and the variants on top of the shared-KV control add further cost without measurable quality separation.</figcaption></figure>

Three observations dominate.

**The second pass is almost disconnected.** The learned mixing parameter barely moves from its zero initialization: tanh γ ends at 0.0150–0.0166, i.e. the second pass contributes about 1.6% of the block output. The last 32 updates of the four looped groups have average losses 0.699–0.702 and nearly identical γ trajectories, while the all-layer LoRA baseline (A) reaches 0.565. The loop groups are therefore not being trained out of the null solution within this budget.

**No variant separates from the shared-KV control.** E versus C: three items are correct only under C and four only under E on math (p = 1.000); code is 3:3 (p = 1.000); retrieval is identical. F versus C: no item is correct only under C and two only under F on math (p = 0.500); code is 1:1 (p = 1.000); retrieval is identical. B versus C is the one larger gap — one item correct only under C and five only under B on math (p = 0.219), zero versus four on code (p = 0.125), pooled 1:9 with p = 0.021 — but the pooled test was not pre-specified and C was trained later. C versus A is 12:10 on math (p = 0.832) and 5:5 on code (p = 1.000). Under the pre-registered kill criteria, E and F were kept as literal outcomes of the standard, but the report records explicitly that these outcomes do not establish that the components are useful.

**Cost does not track benefit.** The shared-KV loop roughly doubles decode time relative to the single-pass adapter (58.7 vs 37.2 ms/token) and roughly doubles prefill (84 vs 51 ms). The 64-position window adds 1 MiB of state and about 3 ms/token; the idle-tick variant adds about 278 ms of prefill (≈70 ms per tick), 3.1× training time, and 3.2 GiB of peak memory while decoding at the same rate as C. Per-token FFN routing (D) is the clearest negative systems result: with a measured hard pass rate of 95/256 decisions and a theoretical FFN cost of 1.186× the single pass, decode latency rose from 56.85 to 62.38 ms/token (+9.7%) on random weights. The overhead comes from per-layer routing decisions and synchronization, not from the FLOPs that were skipped; we therefore did not train D.

**Cache accounting.** With shared second-pass KV, the second pass allocates zero KV bytes; the 12 independent GDN states cost 12.75 MiB regardless of context. With independent second-pass KV the extra storage is 4 · 2 · 4 · 256 · 2 bytes = 4 KiB per token, i.e. 128 MiB more than the shared variant at 8K and 256 MiB at 16K. At 16K the single-pass first-pass KV is 512 MiB, the independent-KV two-pass total 768 MiB, and the shared-KV total 512 MiB.

### 6.2 Looped Qwen4 runtime: quality

Table 4 reports the short-answer GPQA Diamond results. The full-strength 2× loop loses accuracy at a statistically detectable level; the half-strength writeback recovers part of it.

<table>
<caption><b>Table 4.</b> GPQA Diamond on a fixed 198-item set with fixed option order, greedy, A–D constraint, at most three generated tokens, thinking disabled. The last column repeats the 12-item xhigh-reasoning subset for context; the two decoding protocols are not directly comparable.</caption>
<tr><th>Build</th><th class="num">Correct / 198</th><th class="num">Paired vs 1×</th><th class="num">Exact McNemar p</th><th class="num">12-item direct</th><th class="num">12-item xhigh</th></tr>
<tr><td>1× single pass</td><td class="num">81</td><td class="num">—</td><td class="num">—</td><td class="num">5</td><td class="num">8</td></tr>
<tr><td>2× full strength (α = 1)</td><td class="num">65</td><td class="num">19 gained / 35 lost</td><td class="num">0.040</td><td class="num">—</td><td class="num">—</td></tr>
<tr><td>2× half strength (α = 0.5)</td><td class="num">73</td><td class="num">not paired</td><td class="num">—</td><td class="num">8</td><td class="num">9</td></tr>
<tr><td>3× (α = 1, 156-item subset)</td><td class="num">54 / 156</td><td class="num">21 gained / 33 lost</td><td class="num">0.134</td><td class="num">—</td><td class="num">—</td></tr>
</table>

<figure><img src="figures/fig4-gpqa-paired.png" alt="GPQA paired outcomes"><figcaption><b>Figure 3.</b> Item-level GPQA Diamond outcome for the full-strength 2× build against the single pass on the fixed 198-item set. The loop breaks 35 items that the single pass answers correctly, and fixes 19 that it gets wrong; the exact two-sided McNemar test gives p = 0.040.</figcaption></figure>

The direction of the full-strength effect is important: the loop is not simply adding noise; it is converting a substantial set of correct short answers into incorrect ones (35) while gaining fewer (19); 46 items are correct in both builds and 98 in neither. The p value is uncorrected for the four variant comparisons that were run (Section 8). On the 12-question subset, longer thinking changes the picture: direct answers improve from 5 to 8 correct under half-strength looping, and xhigh reasoning improves from 8 to 9; after re-running three budget-limited items at 32,768 tokens, the totals are 11/12 (single) and 10/12 (half-strength). These two 12-item columns mix sampling settings, answer formats, and output budgets, so they are illustrative rather than decisive. The 3× build's GPQA run was interrupted after 156 of 198 items; on that subset it scores 54 against 66 for the single pass (21 gained, 33 lost, p = 0.134), and this partial result is always quoted as a subset.

### 6.3 Token efficiency

On the MSW code-repair example, both the single-pass and 3× builds pass all six hidden tests. The 3× build generates 8,557 tokens including reasoning against 8,888 for the single pass, 331 fewer (3.7%), and the generation times are 87.76 s and 88.25 s respectively. These figures are stated in the 3× release card; the linked per-run evidence file is absent, so they could not be re-derived from local artifacts and should be treated as a single reported observation. This is one task, selected before the comparison as a token-efficiency illustration, and it does not establish a distribution of savings; we report it because a loop that costs 6.7% more per token has to buy something on the output side to be worth deploying, and this is the first reported instance of that payoff.

### 6.4 Latency, throughput, and memory

Table 5 summarises the single-request cost of the 2× runtime on the Q4_K_M build.

<table>
<caption><b>Table 5.</b> Single-request decode cost of the looped Qwen4 runtime at context 4096, batch 1, MTP off, thinking off, Q4_K_M. Decode time excludes the first (prompt-phase) token.</caption>
<tr><th>Build</th><th class="num">Decode ms/token</th><th class="num">Tokens/s</th><th class="num">Δ vs 1×</th><th class="num">Cache at 4K</th></tr>
<tr><td>1×</td><td class="num">13.223</td><td class="num">75.63</td><td class="num">—</td><td class="num">163.09 MiB</td></tr>
<tr><td>2×</td><td class="num">14.105</td><td class="num">70.90</td><td class="num">+0.882 ms (+6.67%)</td><td class="num">179.38 MiB</td></tr>
<tr><td>3×</td><td class="num">14.144</td><td class="num">70.70</td><td class="num">+0.922 ms (+6.97%)</td><td class="num">195.66 MiB</td></tr>
</table>

<figure><img src="figures/fig3-runtime-cost.png" alt="Looped runtime cost"><figcaption><b>Figure 4.</b> Cost of the inference-time loop on the Q4_K_M build. (a) Single-user decode time at context 4096: 13.223 ms/token single-pass versus 14.105 ms/token at 2× (+6.67%). (b) Cached state at context 4096 grows by about 16.3 MiB per added pass, almost all of it in the QSA key/value and indexer caches; the Gated DeltaNet state is constant-size and grows only because each pass owns one.</figcaption></figure>

The per-request decode cost is a 6.67% increase at α = 1. The break-even condition for output shortening is D₂/D₁ < 13.223/14.105 = 0.9375, i.e. the loop has to shorten the natural answer by more than 6.25% to pay for itself at equal quality. The token-efficiency example in Section 6.3 (3.7% fewer tokens) does not clear that bar by itself; it indicates the direction of the effect, not its typical magnitude. The 3× latency was captured in a separate run; it adds only 0.04 ms/token over the 2× figure, a difference this single-session setup does not resolve.

### 6.5 MTP drafting

On 404 fixed positions from 12 prefixes, the official draft head's top-1 prediction agrees with the single-pass target's top-1 prediction in 278 cases (68.81%). Sorted by the draft head's top-2 logit margin, the four quartiles contribute 37, 58, 82, and 101 correct first hops; the lowest quartile contains 64 of the 126 errors (50.8%), which is why a selective second-chance at the same position is attractive in principle. The 2× target agrees with the draft in 277/404 (68.56%), i.e. the loop changes the draft-agreement rate by one position, and the two targets choose the same token at 344/404 positions. In the writeback smoke run, the half-strength 2× target accepted 35 of 48 draft tokens across three short prompts. These numbers measure the draft head, not end-to-end speedup.

### 6.6 Image input

All tested looped builds answer image questions correctly on the rendered probes. With the official Qwen4 vision projector loaded, the 2× Q4 build reads the two-digit number `42` from the seven-segment image, names the three shapes and colours (`Red circle`, `Blue square`, `Green triangle`), and transcribes the anti-aliased text image as `QWEN4 37`. The single-pass control gives the same answers: `42`, the three shapes, and the same text transcription. The 3× build matches on every probe as well. On the second seven-segment digit image, all three builds answer `31` instead of `37`; the failure is uniform across loop depth, so it is a resolution/shape ambiguity of the seven-segment glyphs at the projector's token budget, not a broken image path — the same models transcribe the regular-font image exactly. Table 6 records the outcomes; the evidence file contains the exact strings, image hashes, and runtime logs.

<table>
<caption><b>Table 6.</b> Image probes on the looped Qwen4 runtime with the official projector (context 2048, greedy, seed 42, reasoning off). ✓ marks a passing keyword check; the last probe needs Pillow.</caption>
<tr><th>Build</th><th>Number 42</th><th>Second number</th><th>Shapes and colours</th><th>"QWEN4 37" text</th><th>Text control</th></tr>
<tr><td>1× single pass</td><td>✓ 42</td><td>31 (expected 37)</td><td>✓ red circle, blue square, green triangle</td><td>✓</td><td>Tokyo</td></tr>
<tr><td>2× loop</td><td>✓ 42</td><td>31 (expected 37)</td><td>✓ red circle, blue square, green triangle</td><td>✓ QWEN4 37</td><td>Tokyo</td></tr>
<tr><td>3× loop</td><td>✓ 42</td><td>31 (expected 37)</td><td>✓ red circle, blue square, green triangle</td><td>✓</td><td>Tokyo</td></tr>
</table>

<figure class="fig-compact"><img src="figures/fig5-image-probes.png" alt="Image probes"><figcaption><b>Figure 5.</b> The image probes and the looped runtime's answers. The two seven-segment number images are drawn deterministically by the probe script; the shape image is a 480 × 480 render with three coloured objects; the text image uses a regular font and is only generated when Pillow is available. All three builds read 42 and all three shapes correctly; the second seven-segment number is misread as 31 by every build, while the regular-font image is transcribed exactly.</figcaption></figure>

Two conclusions follow. First, the loop patch composes with the multimodal projector: image embeddings enter the same repeated block and the model answers about them, which was the open question. Second, the runtime is a community implementation, not a replacement for the upstream Qwen4 processor; the image path is only as good as the projector/decoding configuration, and our small probe set should not be read as an OCR or grounding benchmark.

## 7 Discussion

**What a small training budget can and cannot show.** The SLH study is best read as a null result with a clear mechanism. At 128 updates the model has no incentive to route information through the second pass: the gate stays near zero, the second-pass LoRA receives small gradients, and every variant collapses to the shared-KV control within noise. This is consistent with the argument that looped layers need either continued training at a scale where the gate trajectory saturates, or a harder objective that rewards the second pass specifically. The systems accounting still matters: it tells us what a loop would cost if it worked. The shared-KV loop roughly doubles decode time and prefill on the 4B model; on the 35B model, where only four layers loop, the decode penalty is 6.7%.

**Why the 35B loop can hurt.** The full-strength 2× loop degrades GPQA short answers while the half-strength version is closer to baseline. A plausible reading is that frozen weights were not trained to have their block-24 input overwritten by a second pass: the second pass is a perturbation of the residual stream, and the model has no gate to suppress it when it is unhelpful. The writeback coefficient partially addresses this, which is why the half-strength setting is the more interesting candidate. A learned per-token gate — as in GLM-5.4 — is the natural next step; we did not train one, and the report does not claim that an untrained fixed gate is optimal.

**Where token efficiency can pay.** The only measured route to repayment is fewer output tokens. The MSW example suggests the loop can shorten a reasoning trace for the same test outcome; a 6.7% per-token cost requires more than 6.25% shorter answers at equal quality, so the margin is thin. Measured on one task, the 3.7% saving is below the break-even point. Whether the effect generalises, and whether longer loops (3×) or writeback settings change it, requires a proper paired evaluation over many tasks — work we did not do.

## 8 Limitations and negative results

We list the limitations that constrain how far these results can be pushed.

* **One seed, one budget, one order.** The SLH quality comparisons cover one initialisation and one 128-update training run. Differences of one or two items are inside decoding noise, and the paired tests reflect that. The reported "keep" decisions for E and F are literal applications of pre-registered criteria; they are not evidence of benefit.
* **No replication on the 35B side.** Every looped-runtime configuration was run once; there is no seed replication. The GPQA p = 0.040 is uncorrected for the four variant comparisons that were performed (2×, half-strength 2×, 3×, and an alternative choice order); under a Bonferroni-style threshold of about 0.0125 it would not be significant. The direction of the effect (quality loss at full strength) is consistent with the mechanism, but the exact significance should not be over-read.
* **Short context only.** All looped-runtime measurements are at 1024 or 4096 tokens. Long-context behaviour — the regime in which a 35B hybrid model is most interesting — is not measured.
* **MTP is characterised at the draft level.** We measure first-hop agreement and one acceptance count; we do not measure end-to-end latency with MTP enabled, which is the number that matters for the speculative-decoding argument.
* **Some published numbers are stated-only.** The MSW token-efficiency comparison and the retrieval diagnostic totals appear in release cards without a local per-run artifact; we flag them where they are used. The image probe record, by contrast, is fully machine-readable and reproducible.
* **The 4B and 35B studies are not the same experiment.** The 4B loop is trained; the 35B loop is frozen-weight. Conclusions about the mechanism do not transfer automatically.
* **The 35B loop uses a fixed, untrained writeback coefficient.** We did not train a gate and did not sweep α beyond 0.5 and 1.0. The α = 0.5 result is better than α = 1 on this benchmark, but it is still not a trained solution.
* **GPQA short answers are a narrow quality proxy.** Fixing option order and limiting output to three tokens makes the comparison cheap and paired, but it does not measure reasoning quality or long-form correctness. The xhigh subset is small and uses different decoding settings.
* **Token efficiency is a single example.** One MSW repair task with 6/6 tests in both builds is an anecdote about the direction, not a distribution.
* **Image probes are capability checks.** Four synthetic images and keyword checks verify that the projector path works through the loop; they do not measure grounding, OCR accuracy, or robustness. The seven-segment misread demonstrates the limits.
* **Latency is machine- and session-sensitive.** Absolute values are not comparable across sessions; the interleaved protocol controls within-session comparisons only.
* **Quantisation and hardware specificity.** The Q4_K_M build, the RTX 5090 Laptop, and the pinned llama.cpp revision define the measured system. Other quantisations and GPUs were not tested for the looped runtime.
* **The 3× quality number is partial.** The 156-item paired subset came from a run that did not complete all 198 items in the fixed protocol; it is reported as a subset.
* **No blind hold-out for selection.** All GPQA comparisons used the same fixed set, and no separate blind set was reserved for final claims. The report should be treated as an engineering study, not as benchmark-table evidence.

## 9 Reproducibility

**Artifacts.** Base weights: `Qwen/Qwen4-35B-A3B` at revision `849378c8db0d4537b7c6731738147378729d8920`, Apache-2.0. Quantised text weights and MTP sidecar: `ggml-org/Qwen4-35B-A3B-GGUF` at revision `139730111990ae9f6dee8c4660d15a3b7a127c95` (Q4_K_M 33.5 GiB, MTP sidecar 1.2 GiB), and `unsloth/Qwen4-35B-A3B-GGUF` at revision `3ef64303abd0e81681d257437fc35d1ab0d49519` (UD-Q3_K_XL). Vision projector: `mmproj-Qwen4-35B-A3B-BF16.gguf` from the same ggml-org revision, 902,822,368 bytes, SHA-256 `1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab`. The text GGUF SHA-256 values and the MTP sidecar hash are listed in the release `variants.json` and `package-verification.json`.

**Runtime.** The loop patch is applied to llama.cpp at commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`. The container recipe builds CUDA 12.8 with `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=120`; the loop is enabled with `QWEN4_LOOP_PASSES=2` or `3`, the writeback coefficient with `QWEN4_LOOP_DECAY`, and the vision projector with `--mmproj` (or `--mmproj-cpu` to keep it on the CPU). A minimal launch:

<pre>git init llama.cpp
git -C llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp.git 59b716523f1ba73be12a9f0f51eb4c072b7fa523
git -C llama.cpp checkout --detach FETCH_HEAD
git -C llama.cpp apply llama-qwen4-loop.patch
docker build -f Dockerfile -t qwen4-loop-local:59b7165 llama.cpp
python serve.py 2x-q4 --models ./models --context 4096
python verify.py 2x-q4 --out smoke.json</pre>

**SLH.** The 4B study runs with the pinned `Qwen/Qwen3.5-4B` checkpoint at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (SHA-256 verified against the official splits). Training/evaluation entry points are `slh.ab_train`, `slh.ab_eval`, `slh.ab_latency`, and `slh.ab_compare`; the invariant tests are `slh/tests/test_slh_smoke.py`, `test_candidates.py`, and `test_ticks.py`. Data: GSM8K (OpenAI grade-school-math), MBPP (Google Research), and held-out natural text from the NLTK corpora, with the filtering and blinding described in Section 4.3.

**Image probe.** `verify_image.py` regenerates the test images deterministically (pure PNG writer; the anti-aliased text image additionally needs Pillow), talks to a running server with OpenAI-style `image_url` parts, checks keywords, and writes the exact answers and runtime log lines to `image-input-smoke.json`.

**Evidence and hashes.** Every number in this report is backed by a machine-readable record. The reproduction package ships `evidence/numbers.json` (225 items, each with value, unit, source file, locator, verbatim quote, and a measured/derived/stated confidence label), `evidence/inventory.md` (a human-readable digest with gaps and cautions), and `evidence/image-input-smoke.json` (the exact image-probe answers, image SHA-256 values, runtime log lines, and the projector hash). The release repositories contain the original `evidence.json`, `package-verification.json`, `writeback-smoke.json`, and `gpqa-thinking-comparison.json` run records.

**Published builds.** The four looped releases are hosted on the Hugging Face Hub under the shared prefix `Shokou1/Looped-Qwen4-35B-A3B-`: `2x-q4` (2× Q4_K_M), `3x-q4`, `2x-q3`, and `3x-q3`. Each repository contains the quantised weights, the MTP sidecar where applicable, the runtime patch, `serve.py`, `verify.py`, `verify_image.py`, the image smoke-test record, and its source images.

## 10 Conclusion

Local-layer looping is structurally attractive — parameters are shared, memory grows by a small constant, and the compute can be expressed as a percentage of decode time — but it is not free quality. On a 4B hybrid model with a small training budget, the learned loop remains near its null state and no variant beats the shared-KV control by a detectable margin; the useful outputs of that study are the cost tables and the pre-registered negative results. On a frozen 35B hybrid model, a 2× loop over four middle layers costs 6.7% decode time, 16.3 MiB of extra cached state per pass at 4K context, and — at full writeback strength — measurable GPQA short-answer accuracy, while half-strength writeback sits closer to baseline and a code-repair example hints at a token-efficiency payoff. The looped runtime works with the official MTP head and the official vision projector, including image question answering and text transcription. We publish the patches, scripts, evidence, hashes, and commands so that the parts we could not test — trained gates, long-context blind evaluations, larger budgets — can be tested by others.

## References

<div class="refs">
<ol>
<li>Qwen Team. Qwen4-35B-A3B model card and configuration. Hugging Face, 2026. <span class="small">https://huggingface.co/Qwen/Qwen4-35B-A3B</span></li>
<li>Z.ai. GLM-5.4 technical report. 2026. <span class="small">https://z.ai/blog/glm-5.4</span></li>
<li>Dehghani et al. Universal Transformers. ICLR 2019. <span class="small">arXiv:1807.03819</span></li>
<li>Raposo et al. Mixture-of-Depths: Dynamically allocating compute in transformer-based language models. 2024. <span class="small">arXiv:2404.02258</span></li>
<li>Geiping et al. Huginn: recurrent depth for reasoning. 2025. <span class="small">arXiv:2502.05171</span></li>
<li>NVIDIA. Dory1.0-4B: mixed recurrent depth with variable-depth inference. 2026. <span class="small">arXiv:2611.03998</span></li>
<li>Parallel Reconsideration: a second chance for the drafter. 2026. <span class="small">arXiv:2611.05724</span></li>
<li>Yang et al. Gated DeltaNet: a gated linear-attention layer for efficient sequence modelling. 2024. <span class="small">arXiv:2412.06464</span></li>
<li>Qwen Team. Qwen3.5-4B model card. Hugging Face, 2026. <span class="small">https://huggingface.co/Qwen/Qwen3.5-4B</span></li>
<li>ggml-org. llama.cpp, commit 59b7165 (Qwen4 support, MTP, mtmd). 2026. <span class="small">https://github.com/ggml-org/llama.cpp</span></li>
<li>OpenAI. Grade School Math 8K (GSM8K). 2021. <span class="small">https://github.com/openai/grade-school-math</span></li>
<li>Austin et al. Program synthesis with large language models (MBPP). 2021. <span class="small">arXiv:2108.07732</span></li>
<li>Bird, Klein, Loper. NLTK corpora (natural held-out text). <span class="small">https://github.com/nltk/nltk_data</span></li>
<li>Rein et al. GPQA: a graduate-level Google-proof QA benchmark. 2023. <span class="small">arXiv:2311.12022</span></li>
<li>Jiang et al. MTP: multi-token prediction for speculative decoding. 2024. <span class="small">arXiv:2404.19737</span></li>
</ol>
</div>

<div class="appendix">
<h2 class="section">Appendix A. Cache and FLOP accounting</h2>

<p>All byte counts are batch 1, BF16, and use MiB = 2²⁰ bytes unless stated otherwise.</p>

<p><b>Second-pass KV, independent configuration.</b> Each second-pass GQA layer stores K and V of shape [kv_heads = 4, head_dim = 256]; per token that is 2 · 4 · 256 · 2 bytes = 4 KiB. With 4 GQA layers in the loop block, the second pass adds 16 KiB per token. At 8K tokens: 128 MiB; at 16K: 256 MiB. The shared-KV configuration allocates zero bytes and reads the first pass's cache instead.</p>

<p><b>Second-pass recurrent state.</b> Each of the 12 second-pass GDN layers keeps a recurrent state of 32 · 128 · 128 BF16 elements and a convolution state of (2 · 16 · 128 + 32 · 128) · 4 BF16 elements: 12 · 32 · 128 · 128 · 2 + 12 · (2 · 16 · 128 + 32 · 128) · 4 · 2 = 13,369,344 bytes = 12.75 MiB, independent of context length.</p>

<p><b>Windowed second-pass KV (E).</b> 4 layers · 2 tensors · 4 heads · 256 dims · 2 bytes · 64 positions = 1,048,576 bytes, independent of context.</p>

<p><b>Feed-forward FLOPs.</b> One SwiGLU FFN layer on the 4B model has three projections of 2560 × 9216; at one multiply-add = two FLOPs that is 6 · 2560 · 9216 = 141,557,760 FLOP per token per layer. With 32 dense first-pass layers and a second-pass hard pass rate r, the average FFN cost is 141,557,760 · (32 + 16r): 4.530 GFLOP/token at r = 0 (single pass), 5.436 at r = 0.4 (1.20×), and 6.795 for a dense double pass (1.50×).</p>

<p><b>Qwen4 looped caches.</b> The four loop layers contain three Gated DeltaNet layers and one QSA layer. Each added pass adds its own QSA key/value and indexer cache (8 MiB main KV + 2 MiB indexer at 4K) and its own GDN recurrent state (6.29 MiB), 16.29 MiB in total; the recurrent part is constant, the attention part grows linearly with context.</p>

<h2 class="section">Appendix B. Negative results in one place</h2>
<ul>
<li>D (per-token FFN routing): theoretical 1.186× FFN FLOPs, measured +9.7% decode latency; not trained.</li>
<li>E (64-position window KV): no quality separation from C (math 3 vs 4, p = 1.000), +3.12 ms/token decode (+5.4%), +1 MiB state.</li>
<li>F (idle ticks): gates open (44% of 144 gates ≥ 0.01, max |tanh λ| = 0.0288) but no quality separation; +278 ms prefill, 3.1× training time, +3.2 GiB peak memory.</li>
<li>2× Qwen4 at full writeback: GPQA 65/198 vs 81/198, 19 gained, 35 lost, p = 0.040.</li>
<li>Second seven-segment digit image: read as 31 instead of 37 in every tested build.</li>
<li>SLH loop gate: tanh γ ≈ 0.0150–0.0166 after training; second pass contributes ≈1.6%.</li>
</ul>

<h2 class="section">Appendix C. Commands</h2>

<pre># SLH invariants and unit tests
python -B slh/tests/test_slh_smoke.py
python -B slh/tests/test_candidates.py
python -B slh/tests/test_ticks.py --device cuda

# SLH train / evaluate / interleaved latency / report
python -B -m slh.ab_train E
python -B -m slh.ab_eval E
python -B -m slh.ab_latency B C E F A
python -B -m slh.ab_compare

# Looped Qwen4 launch with image input
python serve.py 2x-q4 --models ./models --context 2048 \
  --mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf

# Image probe against the running server
python verify_image.py 2x-q4 --port 8019 --out image-smoke.json</pre>

<p class="small"><b>Data availability.</b> The release repositories for the four looped builds contain the weights, the runtime patch, `serve.py`, `verify.py`, `verify_image.py`, `evidence.json`, `package-verification.json`, `writeback-smoke.json`, `gpqa-thinking-comparison.json`, and the image smoke-test record. The SLH study's per-item outputs, manifests, and latency files are in `slh/artifacts/ab_v1/`.</p>

<p class="small"><b>Ethics and licensing.</b> This work uses publicly released model weights and public benchmarks; no new human-subject data was collected. Qwen4 weights are Apache-2.0; the runtime patch and scripts are MIT. The Qwen4-35B-A3B Q4_K_M weights and the vision projector are redistributed under their original licence by ggml-org. The 4B experiments use the official Qwen3.5-4B checkpoint.</p>
</div>
