# Evidence inventory — looped Qwen4-35B-A3B and SLH on Qwen3.5-4B

Companion to [numbers.json](report/evidence/numbers.json) (225 items, 48 distinct source files).
Links below are relative to the repository root `D:\0startLLMtrain`, except those starting with `D:/`,
which are absolute (run outputs, model directory, release assets).
Every figure below is one of:

- **measured** — read from a machine-readable local artifact or run log (or recounted from per-item records);
- **derived** — arithmetic done here on measured values;
- **stated** — appears only in prose (model card, report, release card) with no machine-readable backing;
- **unverified** — no local support found.

Cross-session wall-clock numbers are **not** comparable; the 5090 Laptop is shared and
round-to-round decode noise is several ms/token.

---

## 1. Qwen4-35B-A3B architecture

Source of record: [config.json](D:/train/models/Qwen4-35B-A3B/config.json) (measured) and
[README.md](D:/train/models/Qwen4-35B-A3B/README.md) (stated).

| Fact | Value | Conf | Locator |
|---|---|---|---|
| Layers | 40 | measured | `config.text_config.num_hidden_layers` |
| Hidden size | 2048 | measured | `hidden_size` |
| Layout | 10 × (3×(GDN→MoE) → 1×(QSA→MoE)); 30 GDN + 10 QSA layers | measured + stated | `layer_types` + `full_attention_interval: 4`; card line 47 |
| GDN heads | 16 QK, 32 V; head dim 128 (K and V); conv kernel 4 | measured | `linear_num_key_heads`, `linear_num_value_heads`, `linear_*_head_dim` |
| GDN state dtype | float32 | measured | `mamba_ssm_dtype` |
| QSA | 16 Q heads, 2 KV heads, head dim 256, RoPE on 64 dims | measured | `num_attention_heads`, `num_key_value_heads`, `head_dim`, `partial_rotary_factor` |
| QSA indexer | MQA, 4 Q heads + 1 KV head, head dim 128 | measured | `indexer_n_heads/kv_heads/head_dim` |
| Indexer budget | 2048 tokens = 512 blocks, compress ratio 4 | measured | `indexer_budget`, `indexer_compress_ratio` |
| MoE | 256 routed experts, 8 + 1 shared per token, expert dim 512 (shared 512) | measured | `num_experts`, `num_experts_per_tok`, `moe_intermediate_size` |
| Router | aux loss coef 0.001, output gate sigmoid | measured | `router_aux_loss_coef`, `output_gate_type` |
| Hyper-connection / gated residual | 4 branches, bottleneck rank 256 | measured | `hc_count`, `hc_lowrank` |
| Residual width | 4 streams × 2048; flattened to 8192 for MTP (`h_nextn`) | stated | [MTP架构设计.md](research/qwen4_loop/MTP架构设计.md) line 40 |
| PLE n-gram | base table 10,000,000; ngram_size 3; embed dim 2048; layer id 2; 8 heads; 128 split parts; 16 rows/token | measured | `ngram_vocab_size_base`, `ngram_size`, `ple_*`, `heads_per_ngram`, `split_ngram_parts` |
| PLE tensor size | 160,003,584 rows × 128 elems; Q5_0 88 B/row → 14,080,315,392 B; 1,408 B/token | stated | [Qwen4循环与MTP工程核算.md](research/qwen4_loop/Qwen4循环与MTP工程核算.md) line 24 |
| MTP | exactly 1 full-attention layer, rope_theta 1e7, no dedicated embeddings | measured | `mtp_num_hidden_layers`, `mtp` block |
| Context | 1,048,576 (both card and `max_position_embeddings`) | stated/measured | card line 67; config line 76 |
| Vocab / LM output | 248,320 | measured | `vocab_size` |
| Special ids | image 248056, video 248057, vision start 248053, end 248054, eos/bos 248044 | measured | top level + `text_config` |
| Vision encoder | depth 27, hidden 1152, intermediate 4304, 16 heads, out 2048 | measured | `vision_config.*` |
| Vision geometry | patch 16, temporal patch 2, spatial merge 2, 2304 position embeddings (= 48×48 patches at 768×768 px) | measured | `vision_config.*` |
| Params | 35B total / 3B active + 20B n-gram + 2B MTP | stated | card line 42 |

Notes: `full_attention_interval: 4` and the 40-layer count imply **exactly one** QSA layer in the loop
block (layer 23), which is why the looped runtime carries 3 GDN states + 1 QSA KV per extra pass.

---

## 2. Looped runtime mechanics

Patch: [llama-qwen4-loop.patch](research/qwen4_loop/llama-qwen4-loop.patch),
writeback: [qwen4-loop-mtp-writeback.patch](research/qwen4_loop/qwen4-loop-mtp-writeback.patch).

| Fact | Value | Conf | Source |
|---|---|---|---|
| Repeated block | zero-based layers **20–23** (`first = 20; end = 24`) | measured | patch `configure_qwen4_loop` |
| Graph steps | 40 / 44 / 48 for 1× / 2× / 3× (`40 + (passes-1)*4`) | derived | patch; logs confirm 44 and 48 |
| Cache addresses | one per graph step (44 / 48 independent addresses) | measured | `2x-q4.log`, `3x-q4.log` |
| Enable switch | `QWEN4_LOOP_PASSES` ∈ {1,2,3}; requires a 40-layer trunk, no PLE in loop layers | measured | patch |
| Writeback | `res = A + exp(-decay)·(B − A)`, applied at block output before layer 24 | measured | writeback patch, [WRITEBACK.md](research/qwen4_loop/WRITEBACK.md) |
| Half strength | decay = ln 2 = 0.693147180559945 → weight 0.5 | derived | writeback patch |
| Writeback restriction | only exactly 2 passes; otherwise throws | measured | writeback patch |

### Cache footprint (MiB, batch 1, BF16 Q4_K_M)

| Context | Path | QSA KV (main) | Indexer KV | GDN recurrent | Total | Conf |
|---|---:|---:|---:|---:|---:|---|
| 4096 | 1× | 80.00 | 20.00 | 63.09 | 163.09 | measured |
| 4096 | 2× | 88.00 | 22.00 | 69.38 | 179.38 | measured |
| 4096 | 3× | 96.00 | 24.00 | 75.66 | 195.66 | measured |
| 1024 | 1× | 20.00 | 5.00 | 63.09 | 88.09 | measured |
| 1024 | 2× | 22.00 | 5.50 | 69.38 | 96.88 | measured |
| 1024 | 3× | 24.00 | 6.00 | 75.66 | 105.66 | measured |

Sources: 4096 from [2x-q4-baseline.log](D:/train/runs/qwen4-loop-gpqa-v2/2x-q4-baseline.log),
[2x-q4.log](D:/train/runs/qwen4-loop-gpqa-v2/2x-q4.log),
[3x-q4.log](D:/train/runs/qwen4-loop-gpqa-v2/3x-q4.log); 1024 from
[evidence.json](D:/train/runs/qwen4-loop-q4-v1/evidence.json) `runs[*].kv_buffers_mib` /
`recurrent_buffers_mib`.

**Extra cost of one additional pass at 4096: 8 + 2 + 6.29 = 16.29 MiB** (derived; matches 2×→3× deltas
exactly). 8K/16K figures of 26.29 / 46.29 MiB are **stated extrapolations**, not measured.
CUDA graph nodes: 5390 / 5920 / 6450 (measured, same logs).
Weight buffers: 20,628.48 MiB CUDA0 + 13,428.04 MiB CPU-mapped PLE + 272.81 MiB (measured).

---

## 3. Decode latency, 1× vs 2× vs 3×

Conditions (stated, from [Qwen4循环与MTP工程核算.md](research/qwen4_loop/Qwen4循环与MTP工程核算.md) line 14 and
[protocol.json](D:/train/runs/qwen4-loop-gpqa-v2/protocol.json)): three English continuation prompts of
41 / 42 / 40 templated tokens, 256 generated tokens each with `ignore_eos`, MTP **off**, greedy,
reasoning off, 4096 context. Metric = total decode ms / (3 × 255) so the first token is billed to prompt.

| Path | ms/token | tok/s | Δ vs 1× | Conf |
|---|---:|---:|---:|---|
| 1× | 13.2228 | 75.63 | — | derived from `predicted_ms` |
| 2× | 14.1050 | 70.90 | +0.882 ms, **+6.67%** | derived |
| 3× | 14.1444 | 70.70 | +0.922 ms, +6.97% | derived |

Per-prompt 2×−1× deltas: **0.40, 1.78, 0.47** ms/token (doc line 14; reproduced). Raw records:
[1x-q4.json](D:/train/runs/qwen4-loop-gpqa-v2/1x-q4.json),
[2x-q4.json](D:/train/runs/qwen4-loop-gpqa-v2/2x-q4.json),
[3x-q4.json](D:/train/runs/qwen4-loop-gpqa-v2/3x-q4.json).

Break-even (derived): 2× needs natural output **>6.25% shorter** (D₂/D₁ < 0.9375) if prefill is equal.
Routing-budget example (stated): ≤63.6% of positions may loop under a +5% latency allowance with h=0.10 ms.

---

## 4. GPQA Diamond

Protocol (measured, [protocol.json](D:/train/runs/qwen4-loop-gpqa-v2/protocol.json)): Diamond subset,
198 items, GPQA archive sha256 `461ae732…08dc`, **4096 context**, seed 42, temperature 0,
reasoning off, max 3 answer tokens, grammar `root ::= [A-D]`, **fixed choice order**.

| Setting | Correct | % | Paired vs 1× | McNemar p | Conf |
|---|---:|---:|---|---:|---|
| 1× (single pass) | **81/198** | 40.91 | — | — | measured |
| 2× full strength | **65/198** | 32.83 | 19 gained / 35 lost | **0.040224** (uncorrected) | measured |
| 2× half strength (decay ln2, w=0.5) | **73/198** | 36.87 | not paired here | — | measured |
| 2× half strength, other choice order | 69/198 | 34.85 | — | — | measured |
| 3× (156-item subset) | **54/156** | 34.62 | 21 gained / 33 lost | 0.133674 | measured |

Sources: [1x-q4.json](D:/train/runs/qwen4-loop-gpqa-v2/1x-q4.json),
[2x-q4.json](D:/train/runs/qwen4-loop-gpqa-v2/2x-q4.json),
[3x-q4.json](D:/train/runs/qwen4-loop-gpqa-v2/3x-q4.json),
[gpqa-half/…decay-0.693147180559945.json](D:/train/runs/qwen4-2x-q4-mtp-writeback/gpqa-half/2x-q4-decay-0.693147180559945.json),
[package-verification.json (2×)](D:/train/release-assets/looped-qwen4-full-upload/2x-q4/package-verification.json),
[package-verification.json (3×)](D:/train/release-assets/looped-qwen4-full-upload/3x-q4/package-verification.json).

Pairing detail for 1× vs 2×: both correct 46, both wrong 98, 1×-only 35, 2×-only 19 (recomputed by
aligning `cases[].id`). The 3× subset: 1× answers 66 of the same 156 items, so the honest phrasing is
"3× 54 vs 1× 66 on 156 paired items", **not** "3× 54/198".

An oracle depth router could reach at most 100/198; a gate must satisfy r₋ < 0.543·r₊ to beat 1×.

---

## 5. Token efficiency — MSW code repair

Source: [3x-q4 README](D:/train/release-assets/looped-qwen4-full-upload/3x-q4/README.md) lines 34, 57-66
(**all stated**; the linked `evidence.json` is absent from the package).

| Measure | 1× | fixed 3× |
|---|---:|---:|
| Vitest tests passed | 6/6 | 6/6 |
| Generated tokens (incl. reasoning) | 8,888 | **8,557** (−331, −3.72%) |
| Generation time | 88.25 s | 87.76 s |
| Decode rate | 100.7 tok/s | 97.5 tok/s |

Conditions: one run per model, same 5090 Laptop, same Q4_K_M weights, 1,056-token input, 128K context,
greedy, 8,192-token reasoning budget, MTP drafting depth 2, generation time excludes prompt processing.
The 3× fix was a single added line: `this.resolverIterator.return?.()`.

---

## 6. MTP speculative decoding

Fixed-prefix probe, 12 passages, 404 scored positions (first 8 per passage skipped), context 256,
batch 64, verify width 4, rollback window 3 — [1x.jsonl](D:/train/runs/qwen4-mtp-fixed-prefix-v1/1x.jsonl),
[2x.jsonl](D:/train/runs/qwen4-mtp-fixed-prefix-v1/2x.jsonl),
[summary.json](D:/train/runs/qwen4-mtp-fixed-prefix-v1/summary.json),
[固定前缀诊断.md](D:/train/runs/qwen4-mtp-fixed-prefix-v1/固定前缀诊断.md).

| Metric | 1× | 2× | Conf |
|---|---:|---:|---|
| First-hop draft==target | **278/404 (68.81%)** | **277/404 (68.56%)** | measured (recounted) |
| Quartile hits by draft top-2 margin (4×101) | **37 / 58 / 82 / 101** | **43 / 53 / 81 / 100** | derived (resorted here) |
| Lowest-quartile error share | 64/126 = **50.79%** | — | derived |
| Common target top-1 subset | 344 positions; draft 261 | draft 260 | measured |
| Batch vs per-position top-1 agreement | 44/48 | 47/48 | measured |
| Batch vs per-position rel-L2 median | 5.56% | 6.03% | measured |
| Rollback: target top-1 matches replay | 9/10 | 12/12 | measured |
| Rollback: next draft top-1 matches replay | 10/10 | 10/12 | measured |

Only-1× 27 positions, only-2× 26; Δ = −0.25 pp; exploratory 95% bootstrap CI (12 passages,
20,000 resamples) **−3.14 to +2.49 pp** (measured).
Residual streams: 2× amplifies the middle two streams 2.135× / 1.923× through the block (layer 19 → first
pass exit at 23); by layer 39 the scale gap is ~7% but cosines are 0.959–0.983 (measured). The layer-23
first pass exit is bit-identical between 1× and 2× (derived from `median_rms_ratio` = 1.0).

**Writeback + MTP smoke** ([writeback-smoke.json](research/qwen4_loop/writeback-smoke.json), measured):
half-strength target, MTP depth 3 → **35 of 48** drafts accepted; MTP off gives identical token ids on
all three prompts (3 / 3 / 48 tokens); answers `42`, `Tokyo`, and a counting sequence truncated at the
48-token cap. Settings: greedy, seed 42, cold prompt, 1024 context, 48 new tokens.

Economics (derived): if only the lowest quartile triggers, Δm ≈ 0.1584·u tokens/round; at
R/m = 13.223 ms/token and c = 0.50 ms/round, break-even needs >23.9% of those 64 errors recovered (≥16).

---

## 7. Image input

Protocol (measured, [verify_image.py](research/qwen4_loop/verify_image.py)): 2048 context, greedy
(temperature 0), seed 42, reasoning off, single request, official vision projector.

| Probe | Rendered | 1× | 2× | 3× |
|---|---|---|---|---|
| digits | 42 | `42` ✅ | `42` ✅ | `42` ✅ |
| digits_alt | 37 | `31` ❌ | `31` ❌ | `31` ❌ |
| shapes | red circle / blue square / green triangle | ✅ | ✅ | ✅ (with periods) |
| text (2× only) | `QWEN4 37` | — | `QWEN4 37` ✅ | — |
| text control (no image) | — | `Tokyo` | `Tokyo` | `Tokyo` |

Records: [1x.json](D:/train/runs/qwen4-image-smoke/1x.json),
[2x.json](D:/train/runs/qwen4-image-smoke/2x.json),
[3x.json](D:/train/runs/qwen4-image-smoke/3x.json). Prompt tokens 238 / 238 / 268 / 259;
fixture sha256 recorded per asset. `loop_schedule_verified` and `projector_loaded` are true in all runs
(the container log shows "2 passes / 3 passes over layers 20..23").

**mmproj**: `mmproj-Qwen4-35B-A3B-BF16.gguf`, 902,822,368 B,
sha256 **`1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab`** — recomputed here with
`Get-FileHash`; no artifact on disk records it (see Gaps).

The **digits_alt failure is uniform across 1×, 2× and 3×**, so it is a projector/readout limitation, not a
looping effect. Image-run timing fields are unusable as latency evidence (cold `cache_n = 0` on the first
probe, 13 cached tokens on later ones).

---

## 8. SLH — sparse-loop hybrid on Qwen3.5-4B

Source of record: [实验核算.md](slh/实验核算.md),
[对照结果.md](slh/artifacts/ab_v1/对照结果.md), [扩展对照.md](slh/artifacts/ab_v1/扩展对照.md),
[扩展对照.json](slh/artifacts/ab_v1/扩展对照.json), [scores.json](slh/artifacts/ab_v1/scores.json),
[manifest.json](slh/artifacts/ab_v1/manifest.json).

**Structure (stated).** 32 layers; layers 9–24 (1-based) = 0-based 8..23 repeated → 48 layer steps per
token. The block holds 12 GDN + 4 of the model's 8 GQA layers.

**Cost model.** 4,096 B/token per new GQA layer (2 × 4 KV heads × 256 dims × 2 B); sharing saves
16 KiB/token. 8K: 256 / 384 / 256 MiB (1× / independent / shared); 16K: 512 / 768 / 512 MiB.
Second-pass GDN state = 12 recursive + conv = **12.75 MiB**, context-independent.
Measured at 16 tokens, γ=0.7: independent second-pass KV **262,144 B**, shared **0 B** (measured).
FFN FLOPs: 141,557,760/token/layer → 4.530 GFLOP/token (1×), 6.795 (dense 2×, 1.50×), 5.436 (r=0.4, 1.20×).

**Protocol.** Same 512 examples (256 math + 256 code), 80,282 tokens, 38,773 supervised, 128 updates,
AdamW lr 2e-4, no weight decay, clip 1.0, accumulation 4, one epoch, seed 2601204; base checkpoint
`851bf6e8…`; 136 frozen eval items (64 math / 64 code / 8 retrieval); greedy with caps 224 / 256 / 64.

### Group results

| Group | Setting | Math /64 | Code /64 | Retrieval main | Numeric diagnostic /8 |
|---|---|---:|---:|---:|---:|
| A | single pass, rank-8 LoRA on all 32 layers | 49 | 29 | 0 | 8 |
| B | loop, independent KV, dense FFN | 55 | 33 | 0 | 8 |
| C | loop, shared KV (the common control) | 51 | 29 | 0 | 8 |
| E | C + 64-position window KV | 52 | 29 | 0 | 8 |
| F | C + 4 idle ticks | 53 | 29 | 0 | 8 |

Retrieval main criterion is 0/8 everywhere because models emit the literal token `KEY`; the post-hoc
numeric-order diagnostic returns 24/24 six-digit values per group. All counts were **recounted here**
from the 136 per-item prediction JSONs under `ab_v1/<group>/predictions`.

### Paired tests (McNemar)

| Comparison | Math (control-only : candidate-only, p) | Code (…, p) |
|---|---|---|
| A vs B | 6 : 12, 0.238 | 5 : 9, 0.424 |
| B vs C | 1 : 5, 0.219 | 0 : 4, 0.125 |
| A vs C | 12 : 10, 0.832 | 5 : 5, 1.000 |
| E vs C | 3 : 4, 1.000 | 3 : 3, 1.000 |
| F vs C | 0 : 2, 0.500 | 1 : 1, 1.000 |

B vs C pooled is 1 : 9 (p = 0.021) but **was not pre-specified**.

### Training and latency cost

| Group | Trainable params | Train s | Peak GiB | Prefill ms | Decode ms/tok | Final tanh(γ) |
|---|---:|---:|---:|---:|---:|---:|
| A | 5,406,720 | 170.36 | 8.594 | 50.60 | 37.18 | — |
| B | 5,406,721 | 212.58 | 8.896 | 90.20 | 58.67 | 0.015014 |
| C | 5,406,721 | 195.17 | 8.902 | 84.21 | 57.42 | 0.016562 |
| E | 5,406,721 | 205.04 | 8.902 | 87.53 | 60.54 | 0.015569 |
| F | 5,417,105 | 613.49 | 12.055 | 361.79 | 57.95 | 0.016361 |

Derived: A is 35.25% faster than C; B is +1.25 ms vs C; E is +3.12 ms (+5.43%); F's training time is 3.14×
C's, peak +3.15 GiB, prefill +277.58 ms (≈69.4 ms per tick). Tail-32-update mean loss:
0.565 / 0.702 / 0.699 / 0.702 / 0.697.

**Second-pass mixing ≈1.6%.** tanh(γ) ends at 0.0150–0.0166 in every double-loop group, so the second pass
enters at ~1.6% weight. This is the single most important caveat for the SLH half of the report.

### D-group routing overhead (random-weight engineering timing)

36.48 / 57.74 / 56.85 / **62.38** ms/token for native single / independent KV / shared KV / shared KV with
synthetic routing → **+9.7%** for hard routing, **despite** 95/256 = 37.1% pass rate giving 1.186× FFN FLOPs.
Prefill 55.64 / 85.83 / 86.45 / 96.17 ms. D has **never been trained**.

### E / F mechanics

- **E** window KV = 4 × 2 × 4 × 256 × 2 B × 64 = **1,048,576 B**, context-independent; `cache.second` still 0 B
  (measured at 80 tokens). Window mask: position p reads shared j ≤ p plus own p−64 < j ≤ p.
- **F** adds 4 tick vectors (4 × 2560 + 4 × 36 = **10,384** params); 144 gates end at |tanh λ| mean
  **0.008913**, max **0.028804**, 44% ≥ 0.01, 38–52% positive, smallest in the 6 GDN layers after the core
  (mean 0.0035).

### Logits fidelity (stated, 实验核算 §E/F 复核)

Real weights, γ forced to 0.7, 16 random tokens: cached-decode relative logit error 0.00947 (base),
0.01377 (B), 0.00997 (C); E 0.0121 vs base 0.0130 at 1100 tokens. Trained adapters, 6 real prompts:
greedy top-1 agreement 0.972 / 0.986 / 1.000 / 0.997 (base / C / E / F). **No artifact on disk** — these
come from `python -m slh.ab_logits_check` output quoted in the doc.

---

## 9. Negative results the report must carry

1. **The Qwen4 loop loses accuracy.** GPQA 1× 81/198 → 2× 65/198 (p = 0.040 uncorrected, direction negative);
   half strength recovers only to 73/198; 3× 54 vs 1× 66 on the 156 paired items. The loop buys **no** quality
   at these settings while costing +6.7% decode and +16.29 MiB cache per extra pass.
2. **The 2× result is slower *and* worse**, so no "efficiency trade" claim is available from these runs.
3. **The `digits_alt` image probe fails in every variant** — rendered 37 read as 31 — while the text-image
   `QWEN4 37` is transcribed correctly. Uniform across depths.
4. **E and F are retained only by the literal pre-registered rule** (math +1 / +2 items). Paired p values are
   1.000 and 0.500; the docs themselves say the differences are not supported.
5. **All four SLH double-loop groups mix the second pass at ~1.6%** (tanh γ ≈ 0.015–0.017), so B/C/E/F are
   not distinguishable at this budget — loss curves and γ trajectories "almost coincide".
6. **D group never trained**; every D number is a random-weight timing.
7. **C vs B pooled 1:9 (p = 0.021)** is a post-hoc aggregation, not the pre-registered test.
8. **MTP acceptance 35/48** comes from three short prompts capped at 48 tokens, not a serving workload.
9. **MSW token efficiency** is one run per model on one task; −3.7% tokens is not a distribution.
10. Documented engineering defects fixed during E/F development (worth a methods footnote): the prefill path
    dropped own KV outside the window, and the decode fast path read one stale position.

---

## 10. Gaps and cautions

### Asserted but NOT measured locally

| Assertion | Where | Why it is unsupported |
|---|---|---|
| PLE 160,003,584 rows, 88 B/row, 14.08 GB | 工程核算 line 24 | No local tensor dump or GGUF metadata scan; arithmetic only, quoted. |
| Shallow-prefill 1.49× / 1.54× (8K / 16K) and 1.36× / 1.39× e2e | 工程核算 lines 28-31 | Explicitly a hypothetical scenario (W, f, ρ, α assumed). |
| Routing budget "q ≤ 63.6%" | 工程核算 line 20 | Linear interpolation example, not a measurement. |
| Twinkling trigger audit: 141,035/1,151,661, 0/1,601 direct hits, 671/1,601, 197.9 vs 20.3 | 工程核算 §4 | The script exists but **no output artifact** is on disk. |
| `ab_logits_check` top-1 agreement 0.972 / 0.986 / 1.000 / 0.997 | 实验核算 line 92 | No saved output file anywhere under `slh/artifacts`. |
| Retrieval "12/12 values matched" / "全部 24 个六位数" | 对照结果.md lines 38-41 | Prediction records store only `correct: false` per key — **no gold value** — so the post-hoc check cannot be re-derived. |
| MSW 6/6 and 8,557 vs 8,888 tokens | 3× release card | Prose only; the card's `./evidence.json` is not in the package. |
| mmproj sha256 in a protocol record | image_matrix.py would write it | Never written — recomputed here by hashing the file. |
| Parameter counts 35B / 3B / 20B n-gram / 2B MTP | model card | Never verified against a weight inventory. |
| Anything about context > 4096 for the loop | — | Every Qwen4 measurement is at 1024 or 4096 context. Long-context behaviour is **not** measured. |
| MTP speed benefit at k > 0 | MTP架构设计.md | Only first-hop agreement and one acceptance count; no end-to-end ms/token with MTP on. |

### Inconsistencies found between documents

1. **A/B latency and prefill disagree between the two SLH reports.**
   2026-12-04: A 31.82, B 56.68 ms/token; prefill 48.89 / 83.03. 2026-12-05 interleaved: A 37.18, B 58.67;
   prefill 50.60 / 90.20. Cross-session, so both can be true — but the report must pick one table and say which.
2. **Image-run file names do not match the tooling.** `image_matrix.py` expects
   `2x-q4.json` / `3x-q4.json` / `2x-q4-baseline.json`; the directory holds `1x.json` / `2x.json` / `3x.json`.
   Consequently **no merged `image-input-smoke.json` exists**, and the mmproj hash was never persisted.
3. **`1x.json` carries the label `qwen4-loop-2x-q4-baseline`** — a 1-pass run named after the 2× variant.
4. **Half-strength GPQA is `null` in `writeback-smoke.json`** while the release card and the
   `gpqa-half/` run both report 73/198. The smoke record predates that run.
5. **The 3× release card contradicts itself on MTP**: the download section says this configuration has MTP
   off (for GPQA), the MSW section says drafting ran at depth 2.
6. **Both release cards link `./evidence.json`, which is absent** from the package directory.
7. **`扩展对照.json` has `"groups": {}`** — per-group counts live only in the Markdown table; only paired
   tests are machine-readable.
8. **Orientation flip on B-vs-C**: [Looped研究计划.md](slh/Looped研究计划.md) line 64 says "9:1", 实验核算
   line 107 says "1:9" — candidate:control vs control:candidate.
9. **Two different contexts are easy to conflate** in the release-card cache table (1024) versus the
   accounting doc (4096). The release card reports KV+indexer combined (25.00 / 27.50 / 30.00 MiB), the doc
   reports them separately (80 + 20 etc.). Both are correct at their own context.
10. **A stray aborted run is on disk**: `qwen4-loop-gpqa-v2/2x-q4-decay-0.693147180559945.log` has no
    matching JSON (docker run interrupted); the usable half-strength data is under
    `qwen4-2x-q4-mtp-writeback/gpqa-half/`.
11. **The 3× GPQA run was killed mid-item** ("Received second interrupt"). 156/198 is a truncation, not a
    design choice; treat as a partial result with a declared subset.
12. **"约 1.6%" is tanh(γ) = 0.0150–0.0166**, i.e. 1.50–1.66%. Fine as "≈1.6%" but the report should quote
    the per-group values rather than a single rounded figure.

### Statistical cautions

- No seed replication anywhere on the Qwen4 side: one run per variant. The 2× GPQA p = 0.040 is uncorrected
  for the four variant comparisons actually performed (2×, half-2×, 3×, choice-order) and would not survive
  a Bonferroni-style adjustment.
- The SLH eval set is 64 + 64 + 8 items; a 1–2 item difference is inside binomial noise, and the docs say so.
- Decode-latency differences of 1–3 ms/token are the same order as inter-round noise; only same-process
  interleaved medians are comparable, and none of the Qwen4 numbers were collected that way.

### Provenance strengths worth citing

Base-weights sha256, dataset sha256 (GSM8K/MBPP/Gutenberg/python.wasm), config sha256, adapter sha256 per
group, GPQA archive sha256, GGUF target + draft sha256, engine image ids, and llama.cpp commit
`59b716523f1ba73be12a9f0f51eb4c072b7fa523` are all recorded in machine-readable files — these are the
strongest traceability links in the project.
