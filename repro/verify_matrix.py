"""Start, verify, and unload one quantization at a time."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

from verify import http


HERE = Path(__file__).resolve().parent


@contextmanager
def running_model(variant, baseline, port, context, outdir, models, image, cold_eval=False, mtp_depth=0, loop_decay=None,
                  reasoning_effort="off", trace_reread=False, kv_cache_type="f16"):
    label = variant + ("-baseline" if baseline else "")
    if mtp_depth:
        label += f"-mtp{mtp_depth}"
    if loop_decay is not None:
        label += f"-decay-{loop_decay!r}"
    if reasoning_effort != "off":
        label += f"-{reasoning_effort}"
    if kv_cache_type != "f16":
        label += f"-ctx{context}-kv{kv_cache_type}"
    name = f"qwen4-verify-{label}-{uuid4().hex[:9]}"
    args = [variant, "--port", str(port), "--container", name]
    if baseline:
        args.append("--baseline")
    serve_options = ["--context", str(context)]
    if kv_cache_type != "f16":
        serve_options.extend(["--kv-cache-type", kv_cache_type])
    if reasoning_effort != "off":
        serve_options.extend(["--reasoning-effort", reasoning_effort])
    serve_options.extend(["--mtp-depth", str(mtp_depth)])
    if trace_reread:
        serve_options.append("--trace-reread")
    if cold_eval:
        serve_options.append("--cold-eval")
    if loop_decay is not None:
        serve_options.extend(["--loop-decay", repr(loop_decay)])
    if models is not None:
        serve_options.extend(["--models", str(models)])
    if image is not None:
        serve_options.extend(["--image", image])
    print(f"Starting {label}: {name}", flush=True)
    with (outdir / f"{label}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-B", str(HERE / "serve.py"), *args,
                                    *serve_options], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 600
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"{label} stopped while loading; see {log.name}")
                try:
                    if http(port, "/health").get("status") == "ok":
                        break
                except OSError:
                    pass
                sleep(2)
            else:
                raise TimeoutError(f"{label} did not report ready; see {log.name}")
            yield args
        finally:
            if process.poll() is None:
                subprocess.run(["docker", "stop", "--time", "5", name], check=False, stdout=subprocess.DEVNULL)
                try:
                    process.wait(15)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait()


def run(variant, baseline, port, context, outdir, models, image):
    label = variant + ("-baseline" if baseline else "")
    with running_model(variant, baseline, port, context, outdir, models, image) as args:
        subprocess.run([sys.executable, "-B", str(HERE / "verify.py"), *args,
                        "--out", str(outdir / f"{label}.json")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quant", choices=("q3", "q4"))
    parser.add_argument("--port", type=int, default=8017)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--passes", type=int, choices=(1, 2, 3), nargs="+", default=(1, 2, 3))
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--image")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    for passes in args.passes:
        run(f"{max(passes, 2)}x-{args.quant}", passes == 1, args.port, args.context,
            args.outdir.resolve(), args.models, args.image)


if __name__ == "__main__":
    main()
