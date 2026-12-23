#!/usr/bin/env python3
"""Mandatory BF16 vs FP8 KV Quantization Gate (public pingdotgg/t3code corpus):
  1. Tail perplexity delta at 100K / 200K tokens (< 0.5% delta target)
  2. Multi-turn memory integrity at 100K+ tokens (4-turn stateful revision check)
(Paired with eval_t3code_public.py for 6/6 agentic padded 100K/200K and 8/8 multi-needle + 2-hop at 100K/200K/512K/900K.)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import sys
import time
import urllib.request


def load_t3code_text(corpus_dir: str, target_tokens: int, offset_files: int = 0) -> str:
    root = pathlib.Path(corpus_dir)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".ts", ".tsx"))
    target_chars = int(target_tokens * 3.6)
    out, total = [], 0
    for i in range(len(files)):
        p = files[(offset_files + i) % len(files)]
        txt = p.read_text(encoding="utf-8", errors="ignore")
        block = f"\n// FILE: {p.relative_to(root)}\n{txt}\n"
        out.append(block)
        total += len(block)
        if total >= target_chars:
            break
    return "".join(out)[:target_chars]


def chat(url: str, model: str, messages: list[dict], *, max_tokens=256,
         temperature=0.0, effort="none", logprobs=False, timeout=600) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if effort:
        payload["reasoning_effort"] = effort
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 1
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    data["_wall_s"] = round(time.perf_counter() - t0, 3)
    return data


def run_tail_ppl(url: str, model: str, corpus_dir: str, ctx_tokens: int) -> dict:
    """Measure tail perplexity (and exact greedy token text) after ctx_tokens of real t3code files."""
    prefix = load_t3code_text(corpus_dir, ctx_tokens, offset_files=5)
    prompt = (
        f"{prefix}\n\n"
        "Based strictly on the TypeScript codebase above, write a concise 200-word technical "
        "specification of the RPC streaming, lease management, and worktree lifecycle invariants."
    )
    resp = chat(url, model, [{"role": "user", "content": prompt}],
                max_tokens=256, temperature=0.0, effort="none", logprobs=True, timeout=600)
    choice = resp["choices"][0]
    content = choice["message"].get("content") or ""
    lp_obj = choice.get("logprobs") or {}
    lp_items = lp_obj.get("content") or []
    lps = [item["logprob"] for item in lp_items if isinstance(item, dict) and "logprob" in item and item["logprob"] is not None]
    ppl = math.exp(-sum(lps) / len(lps)) if lps else None
    pt = resp.get("usage", {}).get("prompt_tokens", 0)
    ct = resp.get("usage", {}).get("completion_tokens", 0)
    return {
        "ctx_target": ctx_tokens,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "n_logprobs": len(lps),
        "tail_ppl": round(ppl, 6) if ppl is not None else None,
        "wall_s": resp["_wall_s"],
        "text_sha256_prefix": content[:160],
        "content": content,
    }


def run_multiturn_memory(url: str, model: str, corpus_dir: str, ctx_tokens: int = 105000) -> tuple[bool, str]:
    """4-turn stateful memory integrity check at 100K+ tokens."""
    codebase = load_t3code_text(corpus_dir, ctx_tokens, offset_files=120)
    msgs = [
        {
            "role": "user",
            "content": (
                f"{codebase}\n\n"
                "We are planning a refactor of this codebase under four binding constraints:\n"
                "C1: LEASE_TTL_MS = 45000\n"
                "C2: MAX_WORKTREE_RETRIES = 3\n"
                "C3: RPC_HEARTBEAT_CODE = 'HB-7741'\n"
                "C4: OWNER_SUBSYSTEM = 't3-session-store'\n"
                "Acknowledge these 4 constraints in one sentence."
            ),
        }
    ]
    r1 = chat(url, model, msgs, max_tokens=128, temperature=0.0, effort="none")
    msgs.append({"role": "assistant", "content": r1["choices"][0]["message"].get("content") or ""})

    msgs.append({
        "role": "user",
        "content": "Turn 2: Name two TypeScript files or modules from the codebase that relate to threads or RPC, in 2 short bullet points.",
    })
    r2 = chat(url, model, msgs, max_tokens=160, temperature=0.0, effort="none")
    msgs.append({"role": "assistant", "content": r2["choices"][0]["message"].get("content") or ""})

    msgs.append({
        "role": "user",
        "content": "Turn 3 (REVISION): Update constraint C2 so MAX_WORKTREE_RETRIES = 7 (replacing 3). Keep C1, C3, C4 unchanged. Acknowledge in one short sentence.",
    })
    r3 = chat(url, model, msgs, max_tokens=128, temperature=0.0, effort="none")
    msgs.append({"role": "assistant", "content": r3["choices"][0]["message"].get("content") or ""})

    msgs.append({
        "role": "user",
        "content": (
            "Turn 4: Return ONLY a valid JSON object with the current binding values for keys: "
            "'LEASE_TTL_MS' (int), 'MAX_WORKTREE_RETRIES' (int), 'RPC_HEARTBEAT_CODE' (string), 'OWNER_SUBSYSTEM' (string)."
        ),
    })
    r4 = chat(url, model, msgs, max_tokens=256, temperature=0.0, effort="none")
    txt = (r4["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"\{.*\}", txt, re.S)
    ok = False
    parsed = {}
    if m:
        try:
            parsed = json.loads(m.group(0))
            ok = (
                int(parsed.get("LEASE_TTL_MS", -1)) == 45000
                and int(parsed.get("MAX_WORKTREE_RETRIES", -1)) == 7
                and str(parsed.get("RPC_HEARTBEAT_CODE", "")).strip() == "HB-7741"
                and str(parsed.get("OWNER_SUBSYSTEM", "")).strip() == "t3-session-store"
            )
        except Exception:
            pass
    pt = r4.get("usage", {}).get("prompt_tokens", 0)
    return ok, f"pt={pt} parsed={parsed} wall_t4={r4['_wall_s']}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1/chat/completions")
    ap.add_argument("--model", default="Mistral-5-Nano")
    ap.add_argument("--corpus", default="./t3code")
    ap.add_argument("--ppl-contexts", default="100000,200000")
    ap.add_argument("--multiturn-ctx", type=int, default=105000)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    out = {"ppl": {}, "multiturn": {}}
    for c_str in [x.strip() for x in args.ppl_contexts.split(",") if x.strip()]:
        c = int(c_str)
        res = run_tail_ppl(args.url, args.model, args.corpus, c)
        out["ppl"][str(c)] = res
        print(f"TAIL_PPL (ctx={c}): pt={res['prompt_tokens']} ct={res['completion_tokens']} n_lp={res['n_logprobs']} ppl={res['tail_ppl']} wall={res['wall_s']}s", flush=True)

    if args.multiturn_ctx > 0:
        ok, info = run_multiturn_memory(args.url, args.model, args.corpus, args.multiturn_ctx)
        out["multiturn"] = {"ok": ok, "info": info}
        print(f"MULTITURN_MEMORY (ctx={args.multiturn_ctx}): {'PASS' if ok else 'FAIL'} {info}", flush=True)

    if args.out_json:
        pathlib.Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
