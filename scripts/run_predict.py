#!/usr/bin/env python3
"""Run a prediction job against a vLLM server: build one prompt per persona x condition,
send it, validate/repair the JSON answers, and append records to JSONL files in the run dir.

Usually launched by slurm/serve_and_run.sbatch with the resolved config written by
scripts/submit.py:

    python scripts/run_predict.py --config $RUN_DIR/config.yaml --run-dir $RUN_DIR [--chunk i/n]

Outputs: $RUN_DIR/<condition>.<decoding>[.chunkIII].jsonl, progress.json.
Re-running resumes (records with ok=true are skipped).

--dry-run builds the prompts without a server and writes a preview of the first ones.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twin import client, data, perturb, prompts, runconfig  # noqa: E402


def all_pids() -> List[int]:
    return sorted(int(r["pid"]) for r in data.iter_wave_split(["pid"]))


def persona_jobs(pids: Iterable[int], condition: str, decoding: Dict[str, Any],
                 question_ids: Optional[List[str]], include_reasoning: bool) -> Iterator[client.Job]:
    """One job per persona for a (condition, decoding) group, in pid order. ``condition`` is a
    persona mode or a perturbation condition such as ``remove_30-s1``."""
    spec_seed = perturb.parse_condition(condition)
    mode = "full" if spec_seed else condition
    wanted = set(pids)
    cols = ["pid", "wave4_Q_wave1_3_A"] + ([] if condition == "none" else ["wave1_3_persona_json"])
    rows = {int(r["pid"]): r for r in data.iter_wave_split(cols, pids=wanted)}
    for pid in sorted(wanted):
        row = rows[pid]
        holdout = data.parse_blocks(row["wave4_Q_wave1_3_A"])
        persona = data.parse_blocks(row["wave1_3_persona_json"]) if condition != "none" else None
        info: Dict[str, Any] = {}
        if spec_seed:
            persona, info = perturb.perturb_blocks(persona, spec_seed[0].name, spec_seed[1], pid)
        p = prompts.build_prompt(persona, holdout, persona_mode=mode, question_ids=question_ids,
                                 include_reasoning=include_reasoning)
        digest = hashlib.sha256((p.system + "\n" + p.user).encode("utf-8")).hexdigest()
        meta = {"pid": pid, "condition": condition, "decoding": decoding["name"], "question_ids": p.question_ids,
                "n_questions": p.n_questions, "prompt_sha256": digest, "prompt_chars": len(p.user),
                "questions": p.questions, **({"perturb": info} if info else {})}
        yield client.Job(id=f"{decoding['name']}/{condition}/{pid}", messages=p.messages(), meta=meta)


def group_output(run_dir: Path, condition: str, decoding_name: str, chunk_spec) -> Path:
    suffix = f".chunk{chunk_spec[0]:03d}" if chunk_spec else ""
    return run_dir / f"{condition}.{decoding_name}{suffix}.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="resolved config written by scripts/submit.py")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    ap.add_argument("--chunk", help="i/n: run the i-th of n contiguous persona chunks (job arrays)")
    ap.add_argument("--limit", type=int, help="only the first N selected personas")
    ap.add_argument("--workers", type=int, help="override run.workers and run.workers_control")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="build prompts only; write a preview, no requests")
    ap.add_argument("--preview", type=int, default=2, help="personas per group to write in --dry-run")
    args = ap.parse_args()

    cfg = runconfig.load_yaml(args.config)
    run, model = cfg["run"], cfg["model"]
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    chunk_spec = runconfig.parse_chunk(args.chunk)

    pids = runconfig.select_pids(run["personas"], all_pids())
    if chunk_spec:
        pids = runconfig.chunk(pids, *chunk_spec)
    if args.limit:
        pids = pids[: args.limit]
    print(f"run {run['name']}: model {model['served_name']}, {len(pids)} personas, "
          f"conditions {run['conditions']}, decodings {[d['name'] for d in run['decodings']]}", flush=True)

    sender = None
    if not args.dry_run:
        vc = client.VLLMClient(args.base_url, api_key=args.api_key)
        if not client.wait_for_server(args.base_url, timeout_s=60, poll_s=5):
            print(f"server at {args.base_url} not healthy", file=sys.stderr)
            return 2
        sender = vc

    progress_path = run_dir / ("progress.json" if not chunk_spec else f"progress.chunk{chunk_spec[0]:03d}.json")
    progress: Dict[str, Any] = {"run": run["name"], "model": model["hf_id"], "n_personas": len(pids),
                                "chunk": args.chunk, "groups": {}, "started": time.time()}
    validator = client.ResponseValidator()
    rc = 0
    for decoding in run["decodings"]:
        gen = runconfig.generation_config(model, decoding)
        for condition in run["conditions"]:
            jobs = persona_jobs(pids, condition, decoding, run.get("question_ids"), run.get("include_reasoning", False))
            out = group_output(run_dir, condition, decoding["name"], chunk_spec)
            t0 = time.time()
            if args.dry_run:
                preview_dir = run_dir / "prompts_preview"
                preview_dir.mkdir(exist_ok=True)
                n = 0
                chars = []
                for job in jobs:
                    chars.append(job.meta["prompt_chars"])
                    if n < args.preview:
                        (preview_dir / f"{decoding['name']}.{condition}.{job.meta['pid']}.txt").write_text(
                            job.messages[0]["content"] + "\n=====\n" + job.messages[1]["content"], encoding="utf-8")
                    n += 1
                stats = {"total": n, "prompt_chars_mean": sum(chars) / max(1, n), "prompt_chars_max": max(chars or [0]),
                         "request_kwargs": gen.request_kwargs()}
            else:
                st = client.run_jobs(jobs, out, sender.sender(gen), validator=validator,
                                     workers=args.workers or runconfig.workers_for(run, condition), resume=not args.no_resume,
                                     max_attempts=run.get("max_attempts", 2), repair=run.get("repair", True),
                                     progress=lambda rec, s: print(
                                         f"  {rec['id']}: {'ok' if rec['ok'] else 'FAIL'} "
                                         f"({s.succeeded + s.failed}/{s.total - s.skipped})", flush=True)
                                     if (s.succeeded + s.failed) % 25 == 0 or not rec["ok"] else None)
                stats = client.stats_dict(st)
                if st.failed:
                    rc = 1
            stats["seconds"] = time.time() - t0
            stats["output"] = str(out)
            progress["groups"][f"{decoding['name']}/{condition}"] = stats
            progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print(f"group {decoding['name']}/{condition}: {stats}", flush=True)
    progress["finished"] = time.time()
    progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
