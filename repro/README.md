# Reproduction package

Everything needed to rebuild the looped Qwen4 runtime and repeat the measurements in
[`../paper/paper.pdf`](../paper/paper.pdf). The 4B training study is reproducible from
`slh/` in the research repository; this directory covers the inference-time system and the
image probe.

## Hardware and software

- 1 × NVIDIA RTX 5090 Laptop GPU (24 GB) or equivalent; the runtime image is built for SM 120.
  On another architecture pass `--build-arg CUDA_ARCHITECTURES=<sm>` to `docker build`.
- Docker with NVIDIA GPU support, Python 3.11+, `huggingface_hub`.
- llama.cpp at commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`.

## 1. Runtime image

```bash
git init llama.cpp
git -C llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp.git 59b716523f1ba73be12a9f0f51eb4c072b7fa523
git -C llama.cpp checkout --detach FETCH_HEAD
git -C llama.cpp apply "$PWD/llama-qwen4-loop.patch"
git -C llama.cpp apply "$PWD/qwen4-loop-mtp-writeback.patch"   # optional writeback support
docker build -f Dockerfile -t qwen4-loop-local:59b7165 llama.cpp
```

`build.ps1 -Source <llama.cpp checkout>` does the same on Windows if the checkout is already in place.

## 2. Weights

| Artifact | Source | Revision | Size | SHA-256 |
|---|---|---|---|---|
| Q4_K_M text GGUF | `ggml-org/Qwen4-35B-A3B-GGUF` | `139730111990ae9f6dee8c4660d15a3b7a127c95` | 36,007,915,136 B | `064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea` |
| MTP sidecar (Q4) | same | same | 1,288,913,120 B | `f77f351497d0f9143b8164a20170468715b77265370f75b5bc06e08c78e54330` |
| Vision projector | same | same | 902,822,368 B | `1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab` |
| UD-Q3_K_XL (2 shards) | `unsloth/Qwen4-35B-A3B-GGUF` | `3ef64303abd0e81681d257437fc35d1ab0d49519` | 19,360,743,520 + 11,520,258,240 B | `3ecae346…` / `419b9385…` |

The four published releases (`Shokou1/looped-qwen4-35b`, `-3x-q4`, `-2x-q3`, `-3x-q3`)
bundle the weights together with this package's scripts and patches; `variants.json`
records the pinned revisions and hashes.

## 3. Serve and probe

```bash
# text only, 2x loop
python serve.py 2x-q4 --models ./models --context 4096

# loop + MTP sidecar
python serve.py 2x-q4 --models ./models --context 4096 --mtp-depth 2

# 2x loop with image input (official projector)
python serve.py 2x-q4 --models ./models --context 2048 \
  --mmproj ./models/mmproj-Qwen4-35B-A3B-BF16.gguf

# single-pass control on the same weights
python serve.py 2x-q4 --models ./models --context 2048 --baseline --mmproj ./models/mmproj-....gguf
```

With the server running, in another terminal:

```bash
python verify.py 2x-q4 --out smoke.json
python verify_image.py 2x-q4 --port 8019 --out image-smoke.json
```

`serve.py` prints the container command it runs. The loop schedule is verified from the
runtime log: `Qwen4 loop: 2 passes over layers 20..23, 44 graph steps, ...`.

## 4. Expected probe output

- `verify.py`: answers Tokyo and Beijing; cold-repeat and warm outputs match token for token.
- `verify_image.py`: `42` for the first digit image, the three shape/colour pairs, and
  `QWEN4 37` for the text image (the text image needs Pillow). The second seven-segment
  image comes back as `31` in all builds — a documented limitation of the projector/readout
  at this resolution, not a loop effect.

## 5. Latency protocol

Decode latency uses three English continuation prompts of 41/42/40 templated tokens,
256 generated tokens each with `ignore_eos`, greedy, MTP off, context 4096, and reports
total decode milliseconds divided by 3 × 255 (the first token is billed to prompt).
Single-session comparisons only; absolute values are machine- and state-dependent.

## 6. GPQA protocol

GPQA Diamond, all 198 items in a fixed order, seed 42, temperature 0, reasoning off,
answer grammar `root ::= [A-D]`, at most 3 generated tokens, context 4096. The archive
hash is recorded in each run's `protocol.json`. Paired comparisons use the exact
two-sided McNemar test.

The 3× GPQA run was interrupted after 156 items; quote it only as a 156-item subset.
