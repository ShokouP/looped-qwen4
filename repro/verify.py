"""Measure execution, text generation, and cache reuse for one running variant."""

import argparse
import json
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen

from serve import CATALOG


EN = "The following conversation is in English. Give a short, direct response to the question: What is the capital of Japan?"
ZH = "请用一句完整的中文回答以下常识问题，只给主要答案。问：中国的首都在哪里？答："


def http(port, path, data=None):
    body = None if data is None else json.dumps(data).encode("utf-8")
    request = Request(f"http://127.0.0.1:{port}{path}", data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def response(port, prompt, n_predict, cache_prompt):
    result = http(port, "/completion", {"prompt": prompt, "return_tokens": True, "seed": 42,
                                       "temperature": 0, "cache_prompt": cache_prompt, "n_predict": n_predict})
    assert result["tokens"] and result["content"].strip(), "Model produced no text"
    return {key: result.get(key) for key in ("content", "tokens", "timings", "tokens_cached")}


def format_chat(port, question):
    text = http(port, "/apply-template", {"messages": [{"role": "user", "content": question}],
                                         "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}})
    return text["prompt"]


def logs(container):
    observed = subprocess.run(["docker", "logs", container], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, check=True, encoding="utf-8", errors="replace").stdout
    return [line for line in observed.splitlines() if any(s in line.lower() for s in (
        "qwen4 loop:", "model buffer size", "kv buffer", "rs buffer", "recurrent buffer", "indexer cache",
        "vram", "compute buffer", "offloaded", "lazy",
    ))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=CATALOG["variants"])
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--port", type=int, default=8017)
    parser.add_argument("--container")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    alias = f"qwen4-loop-{args.variant}" + ("-baseline" if args.baseline else "")
    assert alias in {item["id"] for item in http(args.port, "/v1/models")["data"]}, "Unexpected running model"
    variant = CATALOG["variants"][args.variant]
    expected = "" if args.baseline else (
        f"{variant['passes']} passes over layers 20..23, {variant['graph_layers']} graph steps, "
        f"{variant['graph_layers']} independent cache addresses, 40 parameter layers")
    evidence = logs(args.container or alias)
    assert not expected or any(expected in line for line in evidence), "Could not verify loop schedule in the runtime log"
    if not args.baseline and variant["quantization_source"] == "q3":
        assert any("embedded MTP block skipped" in line for line in evidence), "Could not verify that embedded MTP is skipped"

    english = format_chat(args.port, EN)
    chinese = format_chat(args.port, ZH)
    first = response(args.port, english, 20, cache_prompt=False)
    warm = response(args.port, english, 20, cache_prompt=True)
    foreign = response(args.port, chinese, 20, cache_prompt=False)
    replay = response(args.port, english, 20, cache_prompt=False)
    record = {"variant": alias, "execution": evidence, "english_cold": first, "english_warm": warm,
              "chinese": foreign, "english_after_reset": replay,
              "cold_repeat_match": first["tokens"] == replay["tokens"],
              "warm_match": first["tokens"] == warm["tokens"],
              "reused_prompt_tokens": (warm["timings"] or {}).get("cache_n", warm["tokens_cached"]),
              "answers": {"mentions_tokyo": bool(re.search(r"\btokyo\b", first["content"], re.I)),
                          "mentions_beijing": "北京" in foreign["content"]}}
    args.out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in ("variant", "cold_repeat_match", "warm_match",
                                                  "reused_prompt_tokens", "answers")}, ensure_ascii=True))


if __name__ == "__main__":
    main()
