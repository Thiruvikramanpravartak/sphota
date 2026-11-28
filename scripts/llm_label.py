#!/usr/bin/env python3
# Copyright 2026 The Sphota Authors
# SPDX-License-Identifier: Apache-2.0
"""Label the public comparison sample with an LLM, the way an analyst would (D-058).

Standard library only: runs on any machine with Python 3.9+ that can reach an OpenAI-compatible
chat endpoint (vLLM, Ollama, llama.cpp server, LM Studio, TGI and most gateways expose one).

    python scripts/llm_label.py --base-url http://HOST:PORT/v1 --model MODEL_NAME
    # optional: --api-key-env NAME_OF_ENV_VAR_HOLDING_THE_KEY   (the key is never written anywhere)

What is sent: only the 1,200 public MASSIVE test commands in bench/llm-compare/sample.jsonl
(CC BY 4.0) and fixed instructions. No other data, no answers. What is written:
bench/llm-compare/llm-labels.jsonl and llm-run.json (model name, timings, token counts; not the
endpoint address, not the key). The run resumes where it stopped if interrupted.

Two workflows, each run twice:
* taxonomy: the LLM reads 150 English commands and proposes at most 40 topic names, then assigns
  every message (all 6 languages) to one of them, 20 messages per request. Run 2 regenerates the
  taxonomy (as a monthly report would); "fixed" re-assigns with run 1's taxonomy.
* open: the LLM gives each message a short free-text topic, 20 per request.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "bench" / "llm-compare"
BATCH = 20
N_TAXONOMY_EXAMPLES = 150
MAX_TOPICS = 40

TAXONOMY_PROMPT = (
    "You are helping an analyst organise messages that users sent to a voice assistant.\n"
    "Here are {n} example messages, one per line.\n\n{examples}\n\n"
    "Propose a taxonomy of at most {k} topics that covers what users ask for. Topic names must be "
    "short (2 to 5 words), in English, distinct, and at the level of detail an analyst would use "
    'to count requests. Answer with JSON only: {{"topics": ["...", "..."]}}'
)
ASSIGN_PROMPT = (
    "Assign each message to exactly one topic from this list (copy the topic name exactly; use "
    '"other" only if nothing fits). Messages may be in any language.\n\nTopics:\n{topics}\n\n'
    "Messages (id: text):\n{messages}\n\n"
    'Answer with JSON only: {{"labels": {{"<id>": "<topic>", ...}}}} with one entry per id.'
)
OPEN_PROMPT = (
    "For each message a user sent to a voice assistant, write a short topic label in English "
    "(2 to 5 words) describing what the user wants, at the level of detail an analyst would use "
    "to count requests. Messages may be in any language.\n\nMessages (id: text):\n{messages}\n\n"
    'Answer with JSON only: {{"labels": {{"<id>": "<label>", ...}}}} with one entry per id.'
)


def chat(args, prompt: str, stats: dict) -> str:
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if args.api_key_env:
        key = os.environ.get(args.api_key_env)
        if not key:
            sys.exit(
                f"environment variable {args.api_key_env} is empty; set it or drop --api-key-env"
            )
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    for attempt in range(4):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as r:
                out = json.loads(r.read().decode("utf-8"))
            stats["seconds"] += time.time() - t0
            stats["calls"] += 1
            u = out.get("usage") or {}
            stats["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            stats["completion_tokens"] += int(u.get("completion_tokens") or 0)
            return str(out["choices"][0]["message"]["content"])
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
            stats["errors"] += 1
            if attempt == 3:
                raise SystemExit(f"endpoint failed 4 times ({type(e).__name__}: {e})") from e
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def parse_json(text: str) -> dict:
    """The first JSON object in a reply (tolerates code fences and thinking text)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except ValueError:
                    break
        start = text.find("{", start + 1)
    return {}


def taxonomy(args, rows: list[dict], stats: dict) -> list[str]:
    en = [r["text"] for r in rows if r["lang"] == "en"][:N_TAXONOMY_EXAMPLES]
    prompt = TAXONOMY_PROMPT.format(n=len(en), examples="\n".join(en), k=MAX_TOPICS)
    for _ in range(3):
        topics = parse_json(chat(args, prompt, stats)).get("topics")
        if isinstance(topics, list) and topics:
            return [str(t).strip() for t in topics][:MAX_TOPICS]
    raise SystemExit("the model did not return a topic list in 3 tries; try --max-tokens 4096")


def label_batches(args, rows, template, fmt_kwargs, key, done, out, stats):
    todo = [r for r in rows if (key, r["id"]) not in done]
    for s in range(0, len(todo), BATCH):
        batch = todo[s : s + BATCH]
        msgs = "\n".join(f"{r['id']}: {r['text']}" for r in batch)
        got: dict = {}
        for _ in range(3):  # retry until every id is labelled
            reply = parse_json(chat(args, template.format(messages=msgs, **fmt_kwargs), stats))
            labels = reply.get("labels") if isinstance(reply.get("labels"), dict) else {}
            got.update({k: v for k, v in labels.items() if isinstance(v, str)})
            if all(r["id"] in got for r in batch):
                break
        with out.open("a", encoding="utf-8") as f:
            for r in batch:
                f.write(
                    json.dumps(
                        {"run": key, "id": r["id"], "label": got.get(r["id"])}, ensure_ascii=False
                    )
                    + "\n"
                )
                done.add((key, r["id"]))
        print(f"  {key}: {min(s + BATCH, len(todo))}/{len(todo)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible base URL, ending in /v1")
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--api-key-env", default=None, help="name of an environment variable holding the key"
    )
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--limit", type=int, default=None, help="first N messages only (a quick check)")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args()

    rows = [json.loads(line) for line in (DIR / "sample.jsonl").open(encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    host = urllib.request.urlparse(args.base_url).hostname
    print(
        f"Will send {len(rows)} public MASSIVE commands (bench/llm-compare/sample.jsonl) to {host}, model {args.model}."
    )
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        sys.exit("stopped")

    suffix = "-check" if args.limit else ""
    out = DIR / f"llm-labels{suffix}.jsonl"
    meta_p = DIR / f"llm-run{suffix}.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    done = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            r = json.loads(line)
            done.add((r["run"], r["id"]))
    stats = meta.get("stats") or {
        "calls": 0,
        "seconds": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "errors": 0,
    }
    meta.update(
        {
            "model": args.model,
            "temperature": args.temperature,
            "n_messages": len(rows),
            "batch": BATCH,
        }
    )
    meta.setdefault("taxonomies", {})

    def save():
        meta["stats"] = stats
        meta_p.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

    t_start = time.time()
    for run in ("1", "2"):
        if run not in meta["taxonomies"]:
            meta["taxonomies"][run] = taxonomy(args, rows, stats)
            save()
        topics = "\n".join(meta["taxonomies"][run])
        print(f"taxonomy run {run}: {len(meta['taxonomies'][run])} topics")
        label_batches(
            args, rows, ASSIGN_PROMPT, {"topics": topics}, f"taxonomy{run}", done, out, stats
        )
        save()
    # run 1's taxonomy again: assignment noise alone, without taxonomy drift
    topics = "\n".join(meta["taxonomies"]["1"])
    label_batches(
        args, rows, ASSIGN_PROMPT, {"topics": topics}, "taxonomy1-fixed", done, out, stats
    )
    save()
    for run in ("1", "2"):
        label_batches(args, rows, OPEN_PROMPT, {}, f"open{run}", done, out, stats)
        save()
    meta["wall_seconds_this_session"] = round(time.time() - t_start, 1)
    save()
    print(
        f"done: {out} and {meta_p}. Upload both files (they contain no endpoint address and no key)."
    )


if __name__ == "__main__":
    main()
