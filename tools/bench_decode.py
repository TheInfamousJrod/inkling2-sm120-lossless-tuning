#!/usr/bin/env python3
"""Deterministic greedy decode speed, acceptance, step-time, and SHA256 probe for Inkling-2-Mini."""
import argparse, hashlib, json, re, time, urllib.request

PROMPTS = {
    "reason": "Solve step by step and verify: A robotics club has 17 sensors across 4 autonomous rovers. Rover A has twice as many sensors as Rover B minus 1, Rover C has 3 more than Rover B, and Rover D has the average of A and C rounded down. Find all valid integer assignments and explain every case clearly.",
    "code": "Write a complete, production-ready Python CLI tool `logtally` using only the standard library that parses nginx combined log files from stdin or file paths, aggregates status code buckets, top 10 endpoints by p95 latency, error rate per minute, and outputs either a formatted ASCII table or JSON via --format. Include unit tests using unittest.",
}


def call_chat(base_url, model, prompt, max_tokens=1024, temperature=0.0):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            if d.get("usage"):
                usage = d["usage"]
            choices = d.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)
    t1 = time.perf_counter()
    text = "".join(chunks)
    comp_toks = (usage or {}).get("completion_tokens", 0)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    ttft_ms = ((t_first or t1) - t0) * 1000.0
    gen_s = max(t1 - (t_first or t0), 1e-6)
    tps = (comp_toks - 1) / gen_s if comp_toks > 1 else comp_toks / gen_s
    sha = hashlib.sha256(text.encode()).hexdigest()[:16]
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_ms, 2),
        "gen_s": round(gen_s, 3),
        "tps": round(tps, 2),
        "sha": sha,
    }


def get_spec_metrics(base_url):
    try:
        txt = urllib.request.urlopen(f"{base_url}/metrics", timeout=10).read().decode()
        out = {}
        for k in (
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
        ):
            m = re.search(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", txt, re.M)
            if not m:
                m = re.search(rf"^{re.escape(k)}\s+([0-9.eE+-]+)", txt, re.M)
            if m:
                out[k.split(":")[-1]] = float(m.group(1))
        return out
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=2)
    args = ap.parse_args()

    call_chat(args.base_url, args.model, PROMPTS["reason"], max_tokens=128)
    for name, prompt in PROMPTS.items():
        m0 = get_spec_metrics(args.base_url)
        runs = [call_chat(args.base_url, args.model, prompt, max_tokens=args.max_tokens) for _ in range(args.iters)]
        m1 = get_spec_metrics(args.base_url)
        drafts = m1.get("spec_decode_num_drafts_total", 0) - m0.get("spec_decode_num_drafts_total", 0)
        acc = m1.get("spec_decode_num_accepted_tokens_total", 0) - m0.get("spec_decode_num_accepted_tokens_total", 0)
        dtok = m1.get("spec_decode_num_draft_tokens_total", 0) - m0.get("spec_decode_num_draft_tokens_total", 0)
        tok_per_pass = (acc + drafts) / drafts if drafts > 0 else 0.0
        acc_rate = (acc / dtok * 100.0) if dtok > 0 else 0.0
        total_gen_s = sum(r["gen_s"] for r in runs)
        ms_per_step = (total_gen_s * 1000.0 / drafts) if drafts > 0 else 0.0
        best_tps = max(r["tps"] for r in runs)
        med_tps = sorted(r["tps"] for r in runs)[len(runs) // 2]
        print(
            f"[{name}] med={med_tps:.1f} tok/s (best={best_tps:.1f}) ttft={runs[-1]['ttft_ms']}ms "
            f"tok/pass={tok_per_pass:.2f} acc={acc_rate:.1f}% ms/step={ms_per_step:.2f} "
            f"toks={runs[-1]['completion_tokens']} sha={runs[-1]['sha']}"
        )


if __name__ == "__main__":
    main()
