#!/usr/bin/env python3
"""Report on a run directory: per (decoding, condition) group, parse-failure rate, repair
rate, prompt/completion/reasoning token statistics, latency, finish reasons; and the
smoke-test checks (thinking separated when enabled, absent when disabled).

    python scripts/run_report.py $TWIN_RESULTS_DIR/runs/<run>
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
import zlib
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twin import client  # noqa: E402


def _stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return f"mean {statistics.mean(xs):.0f}  median {statistics.median(xs):.0f}  max {max(xs):.0f}"


LOG_LINE = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, "
                      r"Running: (\d+) reqs, Waiting: (\d+) reqs(?:[^\n]*?, Preemptions: (\d+))?[^\n]*?KV cache usage: ([\d.]+)%")


def server_summary(text: str, width: int = 8, min_samples: int = 6):
    """vLLM logs its load every 10 s. Mean throughput by number of running requests (bins of
    ``width`` with at least ``min_samples`` lines), plus peak load."""
    rows = [(float(p), float(g), int(r), int(w), int(x or 0), float(k))
            for p, g, r, w, x, k in LOG_LINE.findall(text)]
    if not rows:
        return None
    bins = collections.defaultdict(list)
    for row in rows:
        bins[row[2] // width].append(row)
    table = [{"running": statistics.mean(r[2] for r in b), "samples": len(b),
              "generation_tok_s": statistics.mean(r[1] for r in b), "prompt_tok_s": statistics.mean(r[0] for r in b)}
             for _, b in sorted(bins.items()) if len(b) >= min_samples]
    return {"bins": table, "max_running": max(r[2] for r in rows), "max_waiting": max(r[3] for r in rows),
            "preemptions": sum(r[4] for r in rows), "max_cache_pct": max(r[5] for r in rows)}


def repetitive(text: str, tail: int = 12000, threshold: float = 0.10) -> bool:
    """A repetition loop: the last ``tail`` characters compress to under 10 % of their size. In the
    pilots this held for all 16 cut-off responses that were kept and for 7 of 284 finished ones."""
    b = (text or "")[-tail:].encode("utf-8")
    return bool(b) and len(zlib.compress(b, 9)) / len(b) < threshold


def thinking_by_decoding(run_dir: Path) -> dict:
    """decoding name -> enable_thinking, from the run's config.yaml (empty if absent)."""
    p = run_dir / "config.yaml"
    if not p.exists():
        return {}
    return {d["name"]: bool(d.get("enable_thinking")) for d in (yaml.safe_load(p.read_text()) or {}).get("run", {}).get("decodings", [])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    files = sorted(run_dir.glob("*.jsonl"))
    if not files:
        print(f"no JSONL files in {run_dir}")
        return 1
    groups = collections.defaultdict(dict)
    for f in files:
        for rid, rec in client.load_jsonl(f).items():
            m = rec.get("meta", {})
            groups[(m.get("decoding", "?"), m.get("condition", "?"))][rid] = rec
    thinks = thinking_by_decoding(run_dir)

    problems = []
    for (dec, cond), recs in sorted(groups.items()):
        n = len(recs)
        ok = sum(1 for r in recs.values() if r.get("ok"))
        repaired = sum(1 for r in recs.values() if r.get("repaired"))
        usage = [r.get("usage") or {} for r in recs.values()]
        prompt_t = [u.get("prompt_tokens") for u in usage]
        compl_t = [u.get("completion_tokens") for u in usage]
        reasoning_chars = [len(r.get("reasoning") or "") for r in recs.values() if r.get("text") is not None]
        with_reasoning = sum(1 for r in recs.values() if r.get("reasoning"))
        latency = [r.get("latency_s") for r in recs.values()]
        finish = collections.Counter(r.get("finish_reason") for r in recs.values())
        errors = collections.Counter(e.split(":")[-1].strip()[:60] for r in recs.values() for e in (r.get("errors") or []))
        print(f"== {dec} / {cond}: {n} personas, ok {ok} ({ok / max(n, 1):.1%}), repaired {repaired}, "
              f"finish {dict(finish)}")
        print(f"   prompt tokens     {_stats(prompt_t)}")
        print(f"   completion tokens {_stats(compl_t)}")
        truncated = sum(1 for r in recs.values() if r.get("n_truncated") or r.get("finish_reason") == "length")
        all_tokens = [t for r in recs.values() for t in (r.get("attempt_tokens") or [(r.get("usage") or {}).get("completion_tokens")]) if t]
        is_thinking = thinks.get(dec, not dec.startswith("nonthinking"))
        # the last attempt was cut off, so the answers came from the repair prompt
        rescued = sum(1 for r in recs.values() if r.get("ok") and r.get("repaired") and r.get("finish_reason") == "length")
        if is_thinking:
            over = {cap: sum(t >= cap for t in all_tokens) for cap in (12288, 16384, 20480, 24000)}
            print(f"   responses at or above N completion tokens: {over} of {len(all_tokens)}")
            cut = [c for r in recs.values() for c in client.cut_off_responses(r)]
            n_cut = sum(r.get("n_truncated") or 0 for r in recs.values()) + sum(c["call"] == "repair" for c in cut)
            done = [r.get("reasoning") for r in recs.values() if r.get("finish_reason") == "stop"]
            print(f"   cut-off responses {n_cut}, text kept {len(cut)}, of which repetitive "
                  f"{sum(repetitive(c['reasoning'] or c['text']) for c in cut)}; "
                  f"repetitive among finished responses {sum(map(repetitive, done))} of {len(done)}")
        print(f"   reasoning chars   {_stats(reasoning_chars)}   (responses with reasoning: {with_reasoning}/{n})")
        print(f"   latency s         {_stats(latency)}")
        if errors:
            print("   top errors:", dict(errors.most_common(5)))
        if is_thinking and with_reasoning < ok:
            problems.append(f"{dec}/{cond}: {ok - with_reasoning} ok responses have no separated reasoning "
                            "(check --reasoning-parser qwen3)")
        if not is_thinking and with_reasoning:
            problems.append(f"{dec}/{cond}: {with_reasoning} responses contain reasoning although enable_thinking=false")
        if rescued:
            problems.append(f"{dec}/{cond}: {rescued} of {n} personas were answered only by the repair prompt, "
                            "after every attempt was cut off")
        if truncated:
            problems.append(f"{dec}/{cond}: {truncated} of {n} personas had a response cut off at max_tokens")
    for p in (run_dir.glob("progress*.json")):
        prog = json.loads(p.read_text())
        for g, st in prog.get("groups", {}).items():
            if "seconds" in st and st.get("total"):
                done = st.get("succeeded", 0) + st.get("failed", 0)
                if done:
                    print(f"throughput {g}: {st['seconds'] / done:.1f} s/persona ({done} in {st['seconds'] / 60:.1f} min)")
    for log in sorted(run_dir.glob("vllm*.log")):
        s = server_summary(log.read_text(encoding="utf-8", errors="replace"))
        if s:
            print(f"server {log.name}: at most {s['max_running']} running, {s['max_waiting']} waiting, "
                  f"cache {s['max_cache_pct']:.0f}% full, preemptions {s['preemptions']}")
            for b in s["bins"]:
                print(f"   ~{b['running']:.0f} running: {b['generation_tok_s']:.0f} tok/s generated, "
                      f"{b['prompt_tok_s']:.0f} tok/s prompt ({b['samples']} samples)")
    print("\nCHECKS:", "all passed" if not problems else "")
    for p in problems:
        print(" -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
