"""Serve one of the four pinned text-inference variants on the local machine."""

import argparse
import json
import math
from pathlib import Path, PurePosixPath
import subprocess


CATALOG = json.loads(Path(__file__).with_name("variants.json").read_bytes())
WRITEBACK_IMAGE = "qwen4-loop-local:q4-writeback-mtp-59b7165"


def runtime_image(mtp_depth, loop_decay):
    if not mtp_depth and loop_decay is None:
        return "qwen4-loop-local:59b7165"
    if mtp_depth and loop_decay is not None:
        return WRITEBACK_IMAGE
    installed = subprocess.run(["docker", "image", "inspect", WRITEBACK_IMAGE],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if installed.returncode == 0:
        return WRITEBACK_IMAGE
    return "qwen4-loop-local:59b7165-mtp-sidecar" if mtp_depth else "qwen4-loop-local:q4-decay-59b7165"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=CATALOG["variants"])
    parser.add_argument("--models", type=Path, default=Path("D:/train/models/Qwen4-35B-A3B"))
    parser.add_argument("--mmproj", type=Path, help="Matching Qwen4 vision projector GGUF; enables image input.")
    parser.add_argument("--mmproj-cpu", action="store_true", help="Run the vision projector on the CPU.")
    parser.add_argument("--image")
    parser.add_argument("--mtp-depth", type=int, default=0, help="Q4 sidecar draft depth for single-pass or 2x, 0 disables MTP.")
    parser.add_argument("--port", type=int, default=8017)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--container", help="Docker name for local log and cache verification.")
    parser.add_argument("--baseline", action="store_true", help="Run the same quantization once for comparison.")
    parser.add_argument("--cold-eval", action="store_true", help="Turn off the host prompt cache and context checkpoints.")
    parser.add_argument("--loop-decay", type=float, help="Mix the second Q4 block update with weight exp(-decay). Build with -WithWriteback.")
    args = parser.parse_args()
    variant = CATALOG["variants"][args.variant]
    weights = CATALOG["quantization_sources"][variant["quantization_source"]]
    model_root = (args.models / weights["directory"]).resolve()
    passes = 1 if args.baseline else variant["passes"]
    if args.mtp_depth < 0 or (args.mtp_depth and (passes > 2 or "mtp_sidecar" not in weights)):
        parser.error("Use a nonnegative draft depth. MTP is enabled for single-pass and 2x Q4.")
    if args.loop_decay is not None and (args.variant != "2x-q4" or passes != 2
                                        or not math.isfinite(args.loop_decay) or args.loop_decay < 0):
        parser.error("--loop-decay requires 2x-q4 and a finite nonnegative decay.")
    image = args.image or runtime_image(args.mtp_depth, args.loop_decay)
    decay_env = []
    if args.loop_decay is not None:
        decay_env = ["--env", f"QWEN4_LOOP_DECAY={args.loop_decay!r}"]
    paths = [(model_root / f["name"], f["bytes"]) for f in weights["files"]]
    if args.mtp_depth:
        head = weights["mtp_sidecar"]
        paths.append((model_root / head["name"], head["bytes"]))
    missing = [str(p) for p, size in paths if not p.is_file() or p.stat().st_size != size]
    if missing:
        parser.error(f"Missing checkpoint files: {', '.join(missing)}")
    mounts = [f"type=bind,source={model_root},target=/models,readonly"]
    projector = None
    if args.mmproj:
        path = args.mmproj.resolve()
        if not path.is_file():
            parser.error(f"Missing vision projector: {path}")
        try:
            projector = PurePosixPath("/models") / path.relative_to(model_root)
        except ValueError:
            mounts.append(f"type=bind,source={path.parent},target=/mmproj,readonly")
            projector = PurePosixPath("/mmproj") / path.name
    if args.mmproj_cpu and projector is None:
        parser.error("--mmproj-cpu requires --mmproj")
    alias = f"qwen4-loop-{args.variant}" + ("-baseline" if args.baseline else "")
    container = args.container or alias
    model = PurePosixPath("/models") / weights["files"][0]["name"]
    command = [
        "docker", "run", "--rm", "--name", container, "--gpus", "all",
        "--publish", f"127.0.0.1:{args.port}:8080",
        *[item for mount in mounts for item in ("--mount", mount)],
        "--env", f"QWEN4_LOOP_PASSES={passes}", *decay_env, image,
        "--model", str(model), "--alias", alias, "--host", "0.0.0.0", "--port", "8080",
        "--ctx-size", str(args.context), "--parallel", "1", "--n-gpu-layers", "all", "--fit", "off",
        "--lazy-mode", "on", "--reasoning", "off", "--verbosity", "4",
    ]
    if projector is not None:
        command.extend(("--mmproj", str(projector)))
        if args.mmproj_cpu:
            command.append("--no-mmproj-offload")
    if args.mtp_depth:
        command.extend(("--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp_depth),
                        "-md", str(PurePosixPath("/models") / head["name"])))
    else:
        command.extend(("--spec-type", "none"))
    if args.cold_eval:
        command.extend(("--cache-ram", "0", "--ctx-checkpoints", "0"))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
