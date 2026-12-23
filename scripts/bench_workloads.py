#!/usr/bin/env python3
"""Prose, Code, and Structured-JSON decode benchmark (C=1 no-think, C=1 low-think, C=8)."""
import argparse
import concurrent.futures
import json
import time
import urllib.request

CASES = {
    "prose": (
        "Write a clear, detailed technical essay explaining how unified memory architectures "
        "on modern AI workstations differ from discrete PCIe GPUs, covering bandwidth limits, "
        "KV cache sizing, and speculative decoding tradeoffs. Write continuous prose paragraphs "
        "without bullet lists."
    ),
    "code": (
        "Implement a complete, production-grade TypeScript LRU cache with TTL expiration, "
        "size-based eviction, event hooks, and full TypeScript generics. Include JSDoc comments "
        "and unit test helpers."
    ),
    "json": (
        'Return ONLY a valid JSON object (no markdown fences) containing an array named "services" '
        "with 12 realistic microservice deployment definitions. Each item must have fields: id, "
        "name, region, replicas, cpu_millicores, memory_mib, health_path, env (object with 3 keys), "
        "and tags (array of 3 strings)."
    ),
}


def run_req(url, model, prompt, max_tokens=512, enable_thinking=False, effort=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not enable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif effort:
        body["reasoning_effort"] = effort
    r = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    t_first = None
    usage = None
    with urllib.request.urlopen(r, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            obj = json.loads(d)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch and t_first is None:
                delta = ch[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    t_first = time.perf_counter()
    t1 = time.perf_counter()
    ct = (usage or {}).get("completion_tokens", 0)
    ttft = (t_first - t0) if t_first else (t1 - t0)
    dec_dt = (t1 - t_first) if t_first else (t1 - t0)
    return ct, ttft, dec_dt, t1 - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1/chat/completions")
    ap.add_argument("--model", default="Mistral-5-Nano")
    ap.add_argument("--c1-tokens", type=int, default=512)
    ap.add_argument("--c8-tokens", type=int, default=384)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    run_req(args.url, args.model, "Reply with OK.", 16, False)

    results = {}
    for name, prompt in CASES.items():
        c1_off = []
        for _ in range(args.repeats):
            ct, _, dec_dt, _ = run_req(args.url, args.model, prompt, args.c1_tokens, False)
            c1_off.append((ct - 1) / dec_dt)

        c1_low = []
        for _ in range(args.repeats):
            ct, _, dec_dt, _ = run_req(args.url, args.model, prompt, args.c1_tokens, True, "low")
            c1_low.append((ct - 1) / dec_dt)

        prompts8 = [f"[Batch {i}] {prompt}" for i in range(8)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            res8_off = [
                f.result()
                for f in [
                    ex.submit(run_req, args.url, args.model, p, args.c8_tokens, False)
                    for p in prompts8
                ]
            ]
        wall8_off = time.perf_counter() - t0
        tot_ct_off = sum(x[0] for x in res8_off)
        dec8_off = (tot_ct_off - 8) / max(x[2] for x in res8_off)

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            res8_low = [
                f.result()
                for f in [
                    ex.submit(run_req, args.url, args.model, p, args.c8_tokens, True, "low")
                    for p in prompts8
                ]
            ]
        wall8_low = time.perf_counter() - t0
        tot_ct_low = sum(x[0] for x in res8_low)
        dec8_low = (tot_ct_low - 8) / max(x[2] for x in res8_low)

        r = {
            "c1_off_med": round(sorted(c1_off)[len(c1_off) // 2], 1),
            "c1_off_runs": [round(x, 1) for x in c1_off],
            "c1_low_med": round(sorted(c1_low)[len(c1_low) // 2], 1),
            "c1_low_runs": [round(x, 1) for x in c1_low],
            "c8_off_dec": round(dec8_off, 1),
            "c8_off_wall": round(tot_ct_off / wall8_off, 1),
            "c8_low_dec": round(dec8_low, 1),
            "c8_low_wall": round(tot_ct_low / wall8_low, 1),
        }
        results[name] = r
        print(
            f"{name:6s} | C=1 off: {r['c1_off_med']:5.1f} {r['c1_off_runs']} "
            f"| C=1 low: {r['c1_low_med']:5.1f} {r['c1_low_runs']} "
            f"| C=8 off: {r['c8_off_dec']:5.1f} (wall {r['c8_off_wall']:5.1f}) "
            f"| C=8 low: {r['c8_low_dec']:5.1f} (wall {r['c8_low_wall']:5.1f})",
            flush=True,
        )

    print("JSON_RESULTS=" + json.dumps(results))


if __name__ == "__main__":
    main()
