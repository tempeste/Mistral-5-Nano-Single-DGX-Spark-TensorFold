#!/usr/bin/env python3
"""Public-safe benchmark suite for Mistral 5 Nano on DGX Spark (TensorFold).

Grounded exclusively in the public pingdotgg/t3code corpus (clone https://github.com/pingdotgg/t3code).
Measures:
  1. Uncached real-code prefill (~6K and ~32K tokens, cached=0)
  2. C=1 decode (no-think and low-think, warmed ~24K prefix, 256 tokens)
  3. C=8 aggregate decode (low-think, 8x warmed ~24K prefixes, 256 tokens each)
  4. Mixed workload: 7x concurrent decode + 1x cold ~20K prefill
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import time
import urllib.request


def load_t3code_text(corpus_dir: str, target_chars: int, offset_files: int = 0) -> str:
    root = pathlib.Path(corpus_dir)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".ts", ".tsx"))
    if not files:
        raise FileNotFoundError(f"No .ts/.tsx files in {corpus_dir}")
    out = []
    total = 0
    for i in range(len(files)):
        p = files[(offset_files + i) % len(files)]
        txt = p.read_text(encoding="utf-8", errors="ignore")
        block = f"\n// FILE: {p.relative_to(root)}\n{txt}\n"
        out.append(block)
        total += len(block)
        if total >= target_chars:
            break
    return "".join(out)[:target_chars]


def chat_stream(url: str, model: str, messages: list[dict], *, max_tokens=256,
                temp=0.0, effort=None, thinking_budget=None, timeout=600) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if effort is not None:
        payload["reasoning_effort"] = effort
    if thinking_budget is not None:
        payload["thinking_token_budget"] = thinking_budget
    t0 = time.monotonic()
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_first = None
    pt = ct = cached = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("choices"):
                delta = ev["choices"][0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt and t_first is None:
                    t_first = time.monotonic()
            if ev.get("usage"):
                u = ev["usage"]
                pt = u.get("prompt_tokens", pt)
                ct = u.get("completion_tokens", ct)
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", cached)
    t_end = time.monotonic()
    dt = t_end - t0
    ttft = (t_first - t0) if t_first else dt
    dec_dt = (t_end - t_first) if t_first and t_end > t_first else dt
    return {"dt": dt, "ttft": ttft, "dec_dt": dec_dt, "pt": pt, "ct": ct, "cached": cached}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1/chat/completions")
    ap.add_argument("--model", default="Mistral-5-Nano")
    ap.add_argument("--corpus", default="./t3code")
    ap.add_argument("--salt", default=str(int(time.time())))
    args = ap.parse_args()

    print(f"=== Mistral 5 Nano Benchmark (salt={args.salt}) ===", flush=True)

    # 1. Cold prefill ~6K
    p6k = f"// SALT={args.salt}-pf6k\n" + load_t3code_text(args.corpus, 22000, offset_files=10)
    r6 = chat_stream(args.url, args.model, [{"role": "user", "content": p6k + "\nSummarize the architecture in one word."}], max_tokens=8, effort="none")
    print(f"1. Cold prefill ~6K:  pt={r6['pt']} cached={r6['cached']} ttft={r6['ttft']:.2f}s -> {r6['pt']/max(r6['ttft'],1e-6):.1f} tok/s", flush=True)

    # 2. Cold prefill ~32K
    p32k = f"// SALT={args.salt}-pf32k\n" + load_t3code_text(args.corpus, 118000, offset_files=40)
    r32 = chat_stream(args.url, args.model, [{"role": "user", "content": p32k + "\nSummarize the architecture in one word."}], max_tokens=8, effort="none")
    print(f"2. Cold prefill ~32K: pt={r32['pt']} cached={r32['cached']} ttft={r32['ttft']:.2f}s -> {r32['pt']/max(r32['ttft'],1e-6):.1f} tok/s", flush=True)

    # 3. C=1 decode (no-think) on warmed ~24K prefix
    p24k_base = f"// SALT={args.salt}-c1\n" + load_t3code_text(args.corpus, 86000, offset_files=80)
    _ = chat_stream(args.url, args.model, [{"role": "user", "content": p24k_base + "\nSay OK."}], max_tokens=4, effort="none")
    r_c1_nt = chat_stream(args.url, args.model, [{"role": "user", "content": p24k_base + "\nWrite a detailed TypeScript design review of the concurrency and error handling patterns above."}], max_tokens=256, effort="none")
    print(f"3a. C=1 decode (no-think):  pt={r_c1_nt['pt']} cached={r_c1_nt['cached']} ct={r_c1_nt['ct']} dec_dt={r_c1_nt['dec_dt']:.2f}s -> {r_c1_nt['ct']/max(r_c1_nt['dec_dt'],1e-6):.1f} tok/s", flush=True)

    r_c1_lt = chat_stream(args.url, args.model, [{"role": "user", "content": p24k_base + "\nWrite a detailed TypeScript design review of the state management and RPC patterns above."}], max_tokens=256, effort="low", thinking_budget=64)
    print(f"3b. C=1 decode (low-think): pt={r_c1_lt['pt']} cached={r_c1_lt['cached']} ct={r_c1_lt['ct']} dec_dt={r_c1_lt['dec_dt']:.2f}s -> {r_c1_lt['ct']/max(r_c1_lt['dec_dt'],1e-6):.1f} tok/s", flush=True)

    # 4. C=8 aggregate decode (low-think) on 8 warmed ~24K prefixes
    prefixes = [f"// SALT={args.salt}-c8-slot{i}\n" + load_t3code_text(args.corpus, 86000, offset_files=100 + i * 25) for i in range(8)]
    for i, pref in enumerate(prefixes):
        chat_stream(args.url, args.model, [{"role": "user", "content": pref + "\nSay OK."}], max_tokens=4, effort="none")

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [
            ex.submit(chat_stream, args.url, args.model,
                      [{"role": "user", "content": pref + f"\nStream {i}: write a thorough TypeScript code review of the modules above."}],
                      max_tokens=256, effort="low", thinking_budget=64)
            for i, pref in enumerate(prefixes)
        ]
        res8 = [f.result() for f in futs]
    wall8 = time.monotonic() - t0
    tot_ct8 = sum(r["ct"] for r in res8)
    min_cached8 = min(r["cached"] for r in res8)
    print(f"4. C=8 decode (low-think):  tot_ct={tot_ct8} min_cached={min_cached8} wall={wall8:.2f}s -> {tot_ct8/max(wall8,1e-6):.1f} agg tok/s ({tot_ct8/max(wall8,1e-6)/8:.1f}/stream)", flush=True)

    # 5. Mixed: 7x decode + 1x cold ~20K prefill
    p20k_cold = f"// SALT={args.salt}-mixed-cold20k\n" + load_t3code_text(args.corpus, 72000, offset_files=350)
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        dec_futs = [
            ex.submit(chat_stream, args.url, args.model,
                      [{"role": "user", "content": prefixes[i] + f"\nMixed {i}: write a thorough TypeScript refactoring plan for the modules above."}],
                      max_tokens=256, effort="low", thinking_budget=64)
            for i in range(7)
        ]
        pf_fut = ex.submit(chat_stream, args.url, args.model,
                           [{"role": "user", "content": p20k_cold + "\nSummarize in one word."}],
                           max_tokens=8, effort="none")
        pf_res = pf_fut.result()
        dec_res = [f.result() for f in dec_futs]
    wall_mix = time.monotonic() - t0
    tot_dec_mix = sum(r["ct"] for r in dec_res)
    print(f"5. Mixed (7x dec + 20K pf): dec_agg={tot_dec_mix/max(wall_mix,1e-6):.1f} tok/s (wall={wall_mix:.2f}s) | cold_pf pt={pf_res['pt']} cached={pf_res['cached']} ttft={pf_res['ttft']:.2f}s -> {pf_res['pt']/max(pf_res['ttft'],1e-6):.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
