# Looped Qwen4 2× Q4 with the official MTP head

The target runs layers 20–23 twice, using the same weights and separate cache addresses. Before original layer 24 it mixes the two outputs across all four residual streams. For first-pass output `A` and second-pass output `B`, the next layer reads `A + exp(-decay) * (B - A)`. Zero decay gives the full second pass. The standalone MTP head retains its original weights and layer indices. Its guesses are checked by the modified target.

主干共执行 44 个层步骤。第 20–23 层算两遍，第二遍有独立的注意力缓存和递推状态。下面的命令让第 24 层接收两遍四路残差的中点，并让官方草稿头每轮最多猜三个词。写入比例对所有位置相同。降低写入比例仍要执行第二遍。

## Run on Windows

From this release directory, use a local checkout of llama.cpp at commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`. The commands use PowerShell, Python with `huggingface_hub`, Git and Docker with CUDA support. The image targets SM 120.

```powershell
git init llama.cpp
git -C llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp.git 59b716523f1ba73be12a9f0f51eb4c072b7fa523
git -C llama.cpp checkout --detach FETCH_HEAD
./build.ps1 -Source ./llama.cpp -WithWriteback
python download_weights.py q4 --models ./models
python download_weights.py q4 --models ./models --mtp-only
python serve.py 2x-q4 --models ./models --context 1024 --loop-decay 0.6931471805599453 --mtp-depth 3
```

For Linux, apply `llama-qwen4-loop.patch` followed by `qwen4-loop-mtp-writeback.patch` from this release to the same checkout. Build with `docker build -f Dockerfile -t qwen4-loop-local:q4-writeback-mtp-59b7165 llama.cpp`. The Python commands are the same.

## Evidence / 实测

On one RTX 5090 Laptop (24 GB), the half-strength target answered `42` and `Tokyo`. Across three greedy requests with a 48-token cap, it accepted 35 of 48 draft tokens. The third request generated a counting sequence and reached the cap. Turning MTP off produced identical output token IDs on all three requests (3, 3 and 48 tokens respectively). [Prompts, output tokens and server counters](writeback-smoke.json).

半强度双遍开启和关闭 MTP 的 54 个输出 token 逐个一致。此前在固定选项顺序的 198 道 GPQA Diamond 上，关闭 MTP 的单遍答对 81 道，全强度双遍答对 65 道。半强度的新运行记录覆盖三个短提示，尚无这个设置的 GPQA 分数。
