#!/usr/bin/env python3
"""Submit a run to Slurm from a clean, up-to-date checkout.

    python scripts/submit.py --model configs/models/27b.yaml --run configs/runs/pilot.yaml
    python scripts/submit.py --model configs/models/122b_a10b.yaml --run configs/runs/predict.yaml --array 2
    python scripts/submit.py ... --fallback h100 --set run.workers=8 --set model.slurm.time=12:00:00
    python scripts/submit.py --resume <run name>          # resubmit a run that hit the wall limit

What it does:
1. refuses a dirty working tree, or a HEAD behind origin/main that is not a release tag (v1.0, ...);
2. resolves model + run config (+ overrides) and writes it to $RUN_DIR/config.yaml;
3. snapshots `src configs scripts slurm` at HEAD into $RUN_DIR/code (jobs never touch git);
4. writes $RUN_DIR/run_meta.json (commit, config hash, model, submitter, time) and job.env;
5. runs sbatch with the model's partition/GPUs/memory/time and records the job id.

$RUN_DIR = $TWIN_RESULTS_DIR/runs/<name>; the name defaults to <run>_<model>_<date-time>.
"""
from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import os
import re
import shlex
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from twin import runconfig  # noqa: E402

SBATCH_SCRIPT = "slurm/serve_and_run.sbatch"      # default; run.sbatch in the run config overrides it


def sbatch_script(cfg: Dict[str, Any]) -> str:
    return cfg["run"].get("sbatch") or SBATCH_SCRIPT


# --------------------------------------------------------------------------- git


def git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.check_output(["git", *args], cwd=str(cwd), text=True).strip()


def check_git(fetch: bool = True) -> Dict[str, Any]:
    """Abort unless the tree is clean and HEAD is either a release tag or not behind origin/main."""
    dirty = git("status", "--porcelain", "--untracked-files=normal")
    if dirty:
        sys.exit("refusing to submit: working tree has uncommitted or untracked files:\n" + dirty +
                 "\nmove your own files out of the repo, or commit your changes "
                 "(jobs run a snapshot of a committed state)")
    if fetch:
        try:
            git("fetch", "-q", "origin", "main")
        except subprocess.CalledProcessError as exc:
            sys.exit(f"git fetch failed ({exc}); use --no-fetch only if you know origin/main is current")
    behind = int(git("rev-list", "--count", "HEAD..origin/main"))
    released = git("tag", "--points-at", "HEAD", "--list", "v*")      # a release tag may be older than main
    if behind and not released:
        sys.exit(f"refusing to submit: HEAD is {behind} commit(s) behind origin/main; "
                 "run `git pull --ff-only`, or check out a release tag")
    ahead = int(git("rev-list", "--count", "origin/main..HEAD"))
    if ahead:
        print(f"warning: HEAD is {ahead} commit(s) ahead of origin/main")
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "ahead_of_origin": ahead}


SNAPSHOT_PATHS = ("src", "configs", "scripts", "slurm")


def snapshot_code(commit: str, run_dir: Path, script: str = SBATCH_SCRIPT) -> None:
    """Extract ``SNAPSHOT_PATHS`` at ``commit`` into $RUN_DIR/code (only what is committed)."""
    present = set(git("ls-tree", "--name-only", commit).splitlines())
    missing = [p for p in SNAPSHOT_PATHS if p not in present]
    if missing:
        sys.exit(f"commit {commit[:12]} does not contain {missing}; commit and push them first")
    code = run_dir / "code"
    code.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", "archive", commit, *SNAPSHOT_PATHS], cwd=str(REPO),
                             check=True, stdout=subprocess.PIPE).stdout
    subprocess.run(["tar", "-x", "-C", str(code)], input=archive, check=True)
    if not (code / script).exists():
        sys.exit(f"commit {commit[:12]} has no {script}; commit and push it first")


# --------------------------------------------------------------------------- sbatch


def job_env(cfg: Dict[str, Any], run_dir: Path, conda_env: str) -> Dict[str, str]:
    m = cfg["model"]
    env = {
        "RUN_DIR": str(run_dir),
        "RUN_NAME": cfg["run"]["name"],
        "MODEL_ID": m["hf_id"],
        "MODEL_REVISION": m.get("revision") or "",      # empty: whatever the cache calls "main"
        "SERVED_NAME": m["served_name"],
        "TP": str(m["tp"]),
        "MAX_MODEL_LEN": str(m["max_model_len"]),
        "VLLM_EXTRA_ARGS": str(m.get("vllm_args", "") or ""),
        "CONDA_ENV": conda_env,
    }
    # record the scratch paths the job will use (<scratch>/persona/..., set by scripts/setup_env.sh);
    # the job script sets HF_HOME from TWIN_HF_HOME for itself, never globally
    for var in ("TWIN_HF_HOME", "TWIN_DATA_DIR", "TWIN_RESULTS_DIR"):
        if os.environ.get(var):
            env[var] = os.environ[var]
    return env


def write_job_env(env: Dict[str, str], path: Path) -> None:
    lines = [f"export {k}={shlex.quote(v)}" for k, v in env.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sbatch_command(cfg: Dict[str, Any], run_dir: Path, name: str, array: int = 1,
                   extra: Optional[List[str]] = None) -> List[str]:
    s = cfg["model"]["slurm"]
    cmd = ["sbatch", f"--job-name={name}", f"--partition={s['partition']}", f"--gpus={s['gpus']}",
           f"--cpus-per-task={s.get('cpus', 8)}", f"--mem={s.get('mem', '64G')}", f"--time={s.get('time', '1-23:00:00')}",
           f"--output={run_dir}/slurm-%A_%a.out" if array > 1 else f"--output={run_dir}/slurm-%j.out",
           "--nodes=1", "--ntasks=1"]
    if array > 1:
        cmd.append(f"--array=0-{array - 1}")
    for item in s.get("extra", []) or []:
        cmd.append(str(item))
    for item in extra or []:
        cmd.append(item)
    cmd += [f"--export=ALL,RUN_DIR={run_dir}", str(run_dir / "code" / sbatch_script(cfg))]
    return cmd


def results_root() -> Path:
    root = os.environ.get("TWIN_RESULTS_DIR")
    if not root:
        sys.exit("TWIN_RESULTS_DIR is not set (export it in ~/.bashrc, see scripts/setup_env.sh)")
    return Path(root).expanduser()


def default_name(cfg: Dict[str, Any]) -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    decs = "+".join(d["name"] for d in cfg["run"]["decodings"])
    fb = f"_{cfg['model']['fallback']}" if cfg["model"].get("fallback") else ""
    return f"{cfg['run']['name']}_{cfg['model']['key']}{fb}_{decs}_{stamp}"


# --------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="configs/models/<key>.yaml")
    ap.add_argument("--run", help="configs/runs/<run>.yaml")
    ap.add_argument("--name", help="run directory name (default <run>_<model>_<decodings>_<timestamp>)")
    ap.add_argument("--fallback", help="apply model.fallbacks.<name>")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set run.workers=8 --set model.slurm.time=12:00:00")
    ap.add_argument("--array", type=int, default=1, help="split personas over N array tasks (one server each)")
    ap.add_argument("--sbatch-arg", action="append", default=[], help="extra sbatch option, e.g. --sbatch-arg=--qos=x")
    ap.add_argument("--conda-env", default=os.environ.get("TWIN_CONDA_ENV", "twin"),
                    help="conda env name or prefix path (default $TWIN_CONDA_ENV)")
    ap.add_argument("--resume", metavar="RUN_NAME", help="resubmit an existing run dir (same code snapshot)")
    ap.add_argument("--no-fetch", action="store_true", help="skip `git fetch` before the behind-origin check")
    ap.add_argument("--no-git-check", action="store_true", help="(debugging only) skip the clean/up-to-date checks")
    ap.add_argument("--dry-run", action="store_true", help="prepare the run dir and print the sbatch command")
    args = ap.parse_args()

    root = results_root() / "runs"
    if args.resume:
        run_dir = root / args.resume
        if not (run_dir / "config.yaml").exists():
            sys.exit(f"{run_dir} is not a submitted run dir")
        cfg = runconfig.load_yaml(run_dir / "config.yaml")
        if not (run_dir / "code" / sbatch_script(cfg)).exists():
            sys.exit(f"{run_dir} has no code snapshot")
        meta = json.loads((run_dir / "run_meta.json").read_text())
        name = args.resume
        array = args.array if args.array > 1 else int(meta.get("array", 1))
        print(f"resuming {run_dir} at commit {meta.get('commit', '?')[:12]}")
    else:
        if not (args.model and args.run):
            ap.error("--model and --run are required (or --resume RUN_NAME)")
        state = {"commit": None} if args.no_git_check else check_git(fetch=not args.no_fetch)
        cfg = runconfig.build_config(REPO / args.model, REPO / args.run, args.overrides, args.fallback)
        if "mech" in cfg["run"] and "ablate" in (cfg["run"]["mech"].get("stages") or []) and \
                "observe" not in cfg["run"]["mech"]["stages"] and not cfg["run"]["mech"].get("observe_run"):
            sys.exit("this ablation run needs --set run.mech.observe_run=<finished mech_observe run name>")
        name = args.name or default_name(cfg)
        if not re.fullmatch(r"[A-Za-z0-9._+-]+", name):
            sys.exit(f"bad run name {name!r}")
        run_dir = root / name
        if run_dir.exists():
            sys.exit(f"{run_dir} exists; choose --name or use --resume {name}")
        run_dir.mkdir(parents=True)
        commit = state["commit"] or git("rev-parse", "HEAD")
        snapshot_code(commit, run_dir, sbatch_script(cfg))
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        meta = {"name": name, "commit": commit, "branch": state.get("branch"), "config_sha256": runconfig.config_hash(cfg),
                "model_id": cfg["model"]["hf_id"], "model_revision": cfg["model"].get("revision"), "served_name": cfg["model"]["served_name"],
                "fallback": cfg["model"].get("fallback"), "run": cfg["run"]["name"], "array": args.array,
                "submitted_by": getpass.getuser(), "submit_host": socket.gethostname(),
                "created": dt.datetime.now().isoformat(timespec="seconds"), "slurm_job_ids": [],
                "overrides": args.overrides, "git_checked": not args.no_git_check}
        array = args.array
        write_job_env(job_env(cfg, run_dir, args.conda_env), run_dir / "job.env")

    cmd = sbatch_command(cfg, run_dir, name, array=array, extra=args.sbatch_arg)
    print("run dir:", run_dir)
    print("sbatch:", " ".join(shlex.quote(c) for c in cmd))
    if args.dry_run:
        meta["dry_run"] = True
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"dry run, nothing submitted. Delete this folder before the real run with the same name:\n  rm -r {run_dir}")
        return 0
    out = subprocess.run(cmd, text=True, capture_output=True)
    if out.returncode != 0:
        print(out.stdout, out.stderr, file=sys.stderr)
        sys.exit(f"sbatch failed with code {out.returncode}")
    m = re.search(r"Submitted batch job (\d+)", out.stdout)
    job_id = m.group(1) if m else out.stdout.strip()
    meta.setdefault("slurm_job_ids", []).append(job_id)
    meta["last_submitted"] = dt.datetime.now().isoformat(timespec="seconds")
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"submitted job {job_id}; logs in {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
