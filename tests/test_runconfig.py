import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from twin import client, runconfig
from .conftest import requires_data

REPO = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_deep_merge_and_overrides():
    base = {"a": {"b": 1, "c": [1, 2]}, "d": "x"}
    out = runconfig.deep_merge(base, {"a": {"b": 2, "e": 3}, "d": None})
    assert out == {"a": {"b": 2, "c": [1, 2], "e": 3}, "d": None} and base["a"]["b"] == 1
    ov = runconfig.apply_overrides(base, ["a.b=50", "a.gpus=h200:1", "a.list=[x, y]", "new.key=true", "d=12:00:00"])
    assert ov["a"]["b"] == 50 and ov["a"]["gpus"] == "h200:1" and ov["a"]["list"] == ["x", "y"]
    assert ov["new"]["key"] is True and ov["d"] == "12:00:00"
    with pytest.raises(ValueError):
        runconfig.apply_overrides(base, ["novalue"])


def test_decoding_presets():
    th = runconfig.resolve_decoding("thinking")
    assert th["name"] == "thinking" and th["enable_thinking"]
    # the model card's general-task settings
    assert (th["temperature"], th["top_p"], th["top_k"], th["presence_penalty"], th["max_tokens"]) == (1.0, 0.95, 20, 1.5, 24000)
    kw = runconfig.generation_config({"served_name": "m"}, th).request_kwargs()
    assert kw["temperature"] == 1.0 and kw["presence_penalty"] == 1.5 and kw["max_tokens"] == 24000
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}, "top_k": 20}
    nt = runconfig.resolve_decoding({"preset": "nonthinking", "max_tokens": 4096, "name": "nt4k"})
    assert nt["name"] == "nt4k" and not nt["enable_thinking"] and nt["max_tokens"] == 4096 and nt["temperature"] == 0.0
    with pytest.raises(KeyError):
        runconfig.resolve_decoding("sampling")
    with pytest.raises(KeyError):
        runconfig.resolve_decoding({"temperature": 1.0})
    gen = runconfig.generation_config({"served_name": "m"}, nt)
    assert isinstance(gen, client.GenerationConfig) and gen.model == "m" and gen.top_k is None
    kw = gen.request_kwargs()
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}} and kw["temperature"] == 0.0


@pytest.mark.parametrize("model", ["9b", "27b", "35b_a3b", "122b_a10b"])
@pytest.mark.parametrize("run", ["smoke", "pilot", "predict"])
def test_build_config_from_repo_files(model, run):
    cfg = runconfig.build_config(REPO / "configs/models" / f"{model}.yaml", REPO / "configs/runs" / f"{run}.yaml")
    m, r = cfg["model"], cfg["run"]
    assert m["hf_id"].startswith("Qwen/Qwen3.5-") and m["served_name"] and m["tp"] >= 1
    assert set(m["slurm"]) >= {"partition", "gpus", "cpus", "mem", "time"} and "fallbacks" not in m
    assert all(d["name"] in ("thinking", "nonthinking") for d in r["decodings"])
    assert set(r["conditions"]) <= {"full", "none", "demographics"} and r["name"] == run
    assert runconfig.config_hash(cfg) == runconfig.config_hash(json.loads(json.dumps(cfg)))
    # yaml round trip (what submit.py writes and run_predict.py reads)
    assert yaml.safe_load(yaml.safe_dump(cfg, sort_keys=False)) == cfg


def test_fallbacks_and_overrides():
    cfg = runconfig.build_config(REPO / "configs/models/122b_a10b.yaml", REPO / "configs/runs/predict.yaml",
                                 overrides=["run.workers=8", "model.slurm.time=12:00:00"], fallback="fp8")
    m = cfg["model"]
    assert m["hf_id"].endswith("-FP8") and m["tp"] == 2 and m["slurm"]["gpus"] == "h200:2" and m["fallback"] == "fp8"
    assert m["slurm"]["partition"] == "gpu_h200" and m["slurm"]["time"] == "12:00:00" and cfg["run"]["workers"] == 8
    with pytest.raises(KeyError):
        runconfig.build_config(REPO / "configs/models/9b.yaml", REPO / "configs/runs/predict.yaml", fallback="nope")
    with pytest.raises(ValueError):
        runconfig.build_config(REPO / "configs/models/9b.yaml", REPO / "configs/runs/predict.yaml",
                               overrides=["run.conditions=[summary]"])


# GPU partitions of Bouchet, from docs.ycrc.yale.edu/clusters/bouchet (read 2026-11-24):
# partition -> (GPU types, most GPUs per job, most CPUs per GPU, GiB per GPU, max wall hours).
# CPUs and memory per GPU are the smallest node share in the partition. gpu_h200 rejects more
# than its share of 6 CPUs per GPU (seen 2026-11-24, not documented), so the others are treated
# alike. gpu_devel is capped per user: 12 CPUs, 2 GPUs, 256G.
PARTITIONS = {
    "gpu": (("a5000", "rtx_5000_ada", "a40", "l40s"), 4, 8, 60, 48),
    "gpu_rtx6000": (("rtx_pro_6000_blackwell",), 8, 16, 281, 48),
    "gpu_h100": (("h100",), 4, 12, 244, 48),
    "gpu_h200": (("h200",), 8, 6, 249, 48),
    "gpu_b200": (("b200",), 8, 16, 281, 48),
    "gpu_devel": (("rtx_5000_ada", "rtx_pro_6000_blackwell", "h200", "b200"), 2, 12, 256, 6),
}


def _all_models():
    for path in sorted((REPO / "configs/models").glob("*.yaml")):
        for fb in [None, *runconfig.load_yaml(path).get("fallbacks", {})]:
            yield path, fb


@pytest.mark.parametrize("path,fallback", list(_all_models()), ids=lambda v: getattr(v, "stem", v) or "default")
def test_slurm_requests_fit_the_partition(path, fallback):
    raw = runconfig.load_yaml(path)
    cfg = runconfig.build_config(path, REPO / "configs/runs/predict.yaml", fallback=fallback)
    s = cfg["model"]["slurm"]
    types, max_gpus, cpus, mem, hours = PARTITIONS[s["partition"]]
    gpu_type, _, n = str(s["gpus"]).rpartition(":")
    assert gpu_type in types if gpu_type else s["partition"] == "gpu_devel"
    assert int(n) == cfg["model"]["tp"] <= max_gpus
    per_job = 1 if s["partition"] == "gpu_devel" else int(n)
    assert s["cpus"] <= cpus * per_job
    # L40S and A40 nodes have 244 GiB per GPU; only the a5000 and rtx_5000_ada nodes have less
    mem_per_gpu = 244 if gpu_type in ("l40s", "a40") else mem
    assert int(s["mem"].rstrip("G")) <= mem_per_gpu * per_job
    days, _, hms = s["time"].rpartition("-")
    assert int(days or 0) * 24 + int(hms.split(":")[0]) <= hours
    # attention heads of every Qwen3.5 size divide over 1, 2 or 4 GPUs
    assert cfg["model"]["tp"] in (1, 2, 4)
    # a fallback on other hardware states its own concurrency unless it can keep the default
    fb = raw["fallbacks"].get(fallback, {}) if fallback else {}
    assert ("workers" in fb) == ("workers_control" in fb)
    assert 1 <= cfg["run"]["workers"] <= cfg["run"]["workers_control"]


def test_workers_and_override_precedence():
    m, predict, smoke = REPO / "configs/models/9b.yaml", REPO / "configs/runs/predict.yaml", REPO / "configs/runs/smoke.yaml"
    run = runconfig.build_config(m, predict)["run"]
    assert (run["workers"], run["workers_control"]) == (28, 48)
    assert [runconfig.workers_for(run, c) for c in ("full", "none", "demographics", "remove_10-s1")] == [28, 48, 48, 28]
    run = runconfig.build_config(m, predict, fallback="l40s")["run"]
    assert (run["workers"], run["workers_control"]) == (12, 24)
    # an explicit run.workers, in the run file or as an override, applies to every condition
    run = runconfig.build_config(m, smoke)["run"]
    assert run["workers"] == 4 and runconfig.workers_for(run, "none") == 4
    run = runconfig.build_config(m, predict, ["run.workers=8"])["run"]
    assert runconfig.workers_for(run, "full") == runconfig.workers_for(run, "none") == 8
    run = runconfig.build_config(m, predict, ["run.workers=8", "run.workers_control=16"])["run"]
    assert runconfig.workers_for(run, "none") == 16
    # overrides win over the fallback
    cfg = runconfig.build_config(m, smoke, ["model.slurm.time=00:30:00", "model.slurm.gpus=b200:1"], fallback="devel")
    assert cfg["model"]["slurm"]["time"] == "00:30:00" and cfg["model"]["slurm"]["gpus"] == "b200:1"
    assert cfg["model"]["slurm"]["partition"] == "gpu_devel" and cfg["model"]["fallback"] == "devel"
    # configs written before this change have no workers_control
    assert runconfig.workers_for({"workers": 32}, "none") == 32 and runconfig.workers_for({}, "full") == 16


def test_server_summary():
    rr = _load_script("run_report")
    line = ("INFO [loggers.py:335] Engine 000: Avg prompt throughput: {p:.1f} tokens/s, Avg generation throughput: {g:.1f} "
            "tokens/s, Running: {r} reqs, Waiting: {w} reqs,{x} GPU KV cache usage: {k:.1f}%, Prefix cache hit rate: 0.0%\n")
    text = "".join(line.format(p=100, g=500, r=28, w=2, x="", k=80) for _ in range(6))
    text += "".join(line.format(p=0, g=800, r=44, w=0, x=" Deferred: 1 reqs, Preemptions: 3,", k=97.5) for _ in range(6))
    text += line.format(p=0, g=30, r=1, w=0, x="", k=2)
    s = rr.server_summary(text)
    assert s["max_running"] == 44 and s["max_waiting"] == 2 and s["preemptions"] == 18 and s["max_cache_pct"] == 97.5
    assert [(round(b["running"]), round(b["generation_tok_s"]), b["samples"]) for b in s["bins"]] == [(28, 500, 6), (44, 800, 6)]
    assert rr.server_summary("no such lines") is None


def test_select_pids_and_chunks(tmp_path):
    pids = list(range(1, 101))
    assert runconfig.select_pids({"select": "all"}, pids) == pids
    r1 = runconfig.select_pids({"select": "random", "n": 10, "seed": 3}, pids)
    assert len(r1) == 10 and r1 == sorted(r1) and r1 == runconfig.select_pids({"select": "random", "n": 10, "seed": 3}, pids)
    assert r1 != runconfig.select_pids({"select": "random", "n": 10, "seed": 4}, pids)
    assert runconfig.select_pids({"select": "list", "pids": [5, 999, 1]}, pids) == [1, 5]
    f = tmp_path / "pids.txt"
    f.write_text("# header\n7\n3\n")
    assert runconfig.select_pids({"select": "file", "path": str(f)}, pids) == [3, 7]
    chunks = [runconfig.chunk(pids, i, 3) for i in range(3)]
    assert sum(chunks, []) == pids and [len(c) for c in chunks] == [33, 33, 34]
    assert runconfig.parse_chunk("2/5") == (2, 5) and runconfig.parse_chunk(None) is None


@pytest.mark.parametrize("model", ["9b", "27b", "35b_a3b", "122b_a10b"])
def test_model_revisions_are_pinned(model, tmp_path):
    """The report's checkpoints are pinned; the FP8 fallbacks, which it does not use, are not."""
    submit = _load_script("submit")
    path, run = REPO / f"configs/models/{model}.yaml", REPO / "configs/runs/predict.yaml"
    cfg = runconfig.build_config(path, run)
    rev = cfg["model"]["revision"]
    assert len(rev) == 40 and set(rev) <= set("0123456789abcdef")
    assert submit.job_env(cfg, tmp_path, "twin")["MODEL_REVISION"] == rev
    if "fp8" in runconfig.load_yaml(path)["fallbacks"]:
        fp8 = runconfig.build_config(path, run, fallback="fp8")
        assert fp8["model"]["revision"] is None and submit.job_env(fp8, tmp_path, "twin")["MODEL_REVISION"] == ""


def test_git_check_allows_release_tags(tmp_path, monkeypatch):
    """A clean checkout may be submitted from main or from a release tag, not from an old untagged commit."""
    import subprocess
    submit = _load_script("submit")
    work = tmp_path / "work"

    def git(*args, cwd=work):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=cwd, check=True,
                       capture_output=True)

    work.mkdir()
    git("init", "-q", "-b", "main")
    for i in range(3):
        git("commit", "-q", "--allow-empty", "-m", str(i))
    git("tag", "v1.0", "HEAD~1")
    git("update-ref", "refs/remotes/origin/main", "main")
    real = submit.git
    monkeypatch.setattr(submit, "git", lambda *a, cwd=work: real(*a, cwd=cwd))
    assert submit.check_git(fetch=False)["ahead_of_origin"] == 0
    git("checkout", "-q", "v1.0")
    submit.check_git(fetch=False)
    git("checkout", "-q", "main~2")
    with pytest.raises(SystemExit, match="behind origin/main"):
        submit.check_git(fetch=False)
    git("checkout", "-q", "main")
    (work / "notes.txt").write_text("x")
    with pytest.raises(SystemExit, match="uncommitted or untracked"):
        submit.check_git(fetch=False)


def test_submit_helpers(tmp_path, monkeypatch):
    submit = _load_script("submit")
    cfg = runconfig.build_config(REPO / "configs/models/27b.yaml", REPO / "configs/runs/pilot.yaml")
    run_dir = tmp_path / "runs" / "pilot_27b"
    env = submit.job_env(cfg, run_dir, "twin")
    assert env["MODEL_ID"] == "Qwen/Qwen3.5-27B" and env["TP"] == "1" and env["MAX_MODEL_LEN"] == "81920"
    monkeypatch.setenv("TWIN_HF_HOME", "/scratch/x/persona/hf_cache")
    env2 = submit.job_env(cfg, run_dir, "twin")
    assert env2["TWIN_HF_HOME"] == "/scratch/x/persona/hf_cache" and "HF_HOME" not in env2
    submit.write_job_env(env, tmp_path / "job.env")
    text = (tmp_path / "job.env").read_text()
    assert "export VLLM_EXTRA_ARGS='--gpu-memory-utilization 0.90'" in text and f"export RUN_DIR={run_dir}" in text
    cmd = submit.sbatch_command(cfg, run_dir, "pilot_27b", array=1)
    assert cmd[0] == "sbatch" and "--partition=gpu_h200" in cmd and "--gpus=h200:1" in cmd and "--mem=120G" in cmd
    assert "--time=1-23:00:00" in cmd and cmd[-1].endswith("code/slurm/serve_and_run.sbatch")
    assert f"--export=ALL,RUN_DIR={run_dir}" in cmd and not any(c.startswith("--array") for c in cmd)
    cmd2 = submit.sbatch_command(cfg, run_dir, "x", array=4, extra=["--qos=test"])
    assert "--array=0-3" in cmd2 and "--qos=test" in cmd2 and any("%A_%a" in c for c in cmd2)
    assert submit.default_name(cfg).startswith("pilot_27b_thinking+nonthinking_")
    for run in ("smoke", "mech_smoke"):
        dev = runconfig.build_config(REPO / "configs/models/9b.yaml", REPO / f"configs/runs/{run}.yaml", fallback="devel")
        cmd3 = submit.sbatch_command(dev, run_dir, "x")
        assert "--partition=gpu_devel" in cmd3 and "--gpus=1" in cmd3 and "--cpus-per-task=8" in cmd3 and "--time=02:00:00" in cmd3


@requires_data
def test_run_predict_jobs_and_dry_run(tmp_path, persona_row):
    rp = _load_script("run_predict")
    pid = int(persona_row["pid"])
    dec = runconfig.resolve_decoding("nonthinking")
    jobs = list(rp.persona_jobs([pid], "full", dec, None, False))
    assert len(jobs) == 1 and jobs[0].id == f"nonthinking/full/{pid}"
    j = jobs[0]
    assert [m["role"] for m in j.messages] == ["system", "user"]
    assert j.meta["pid"] == pid and j.meta["n_questions"] == len(j.meta["question_ids"]) == len(j.meta["questions"])
    assert "questions" not in j.record_meta() and len(j.meta["prompt_sha256"]) == 64
    none_job = next(rp.persona_jobs([pid], "none", dec, None, False))
    assert "Persona Profile" not in none_job.messages[1]["content"] and none_job.meta["prompt_chars"] < j.meta["prompt_chars"]
    assert rp.group_output(tmp_path, "full", "thinking", (3, 8)).name == "full.thinking.chunk003.jsonl"
    # dry run through main()
    cfg = runconfig.build_config(REPO / "configs/models/9b.yaml", REPO / "configs/runs/smoke.yaml",
                                 overrides=[f"run.personas={{select: list, pids: [{pid}]}}", "run.conditions=[none]",
                                            "run.decodings=[nonthinking]"])
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    run_dir = tmp_path / "run"
    sys.argv = ["run_predict.py", "--config", str(cfg_path), "--run-dir", str(run_dir), "--dry-run", "--preview", "1"]
    assert rp.main() == 0
    prog = json.loads((run_dir / "progress.json").read_text())
    assert prog["groups"]["nonthinking/none"]["total"] == 1
    preview = list((run_dir / "prompts_preview").glob("*.txt"))
    assert len(preview) == 1 and preview[0].name == f"nonthinking.none.{pid}.txt"


def test_context_guard():
    m, r = REPO / "configs/models/27b.yaml", REPO / "configs/runs/pilot.yaml"
    with pytest.raises(ValueError, match="max_model_len"):      # no prompt fits 49152 with a 24K answer budget
        runconfig.build_config(m, r, ["model.max_model_len=49152"])
    wide = "run.decodings=[{preset: thinking, max_tokens: 24000}, nonthinking]"
    cfg = runconfig.build_config(m, r, [wide])
    assert [d["name"] for d in cfg["run"]["decodings"]] == ["thinking", "nonthinking"]
    assert cfg["run"]["decodings"][0]["max_tokens"] == 24000 and cfg["run"]["decodings"][0]["enable_thinking"] is True
    with pytest.raises(ValueError, match="max_model_len"):
        runconfig.build_config(m, r, [wide, "model.max_model_len=65536"])
    for model in ("9b", "27b", "35b_a3b", "122b_a10b"):
        path = REPO / f"configs/models/{model}.yaml"
        for fb in [None, *runconfig.load_yaml(path).get("fallbacks", {})]:
            for run in ("smoke", "pilot", "predict", "robust", "robust_122b"):
                runconfig.build_config(path, REPO / f"configs/runs/{run}.yaml", [wide], fallback=fb)


def test_repetitive_separates_loops_from_text():
    import random
    rr = _load_script("run_report")
    rng = random.Random(0)
    words = [f"word{i}" for i in range(3000)]
    assert not rr.repetitive(" ".join(rng.choice(words) for _ in range(3000)))
    assert rr.repetitive("*Wait, I need to ensure I don't mix up Q23.* Slider.\n" * 400)
    assert rr.repetitive("\n".join(f"- She is \"Agree strongly\" on item {i}" for i in range(600)))   # counting loop
    assert not rr.repetitive("") and not rr.repetitive(None)


@pytest.mark.parametrize("model", ["9b", "27b", "35b_a3b", "122b_a10b"])
def test_main_runs_use_the_same_decoding(model):
    """One decoding for all four models in the prediction and robustness runs."""
    for run in ("predict", "robust", "robust_122b"):
        cfg = runconfig.build_config(REPO / f"configs/models/{model}.yaml", REPO / f"configs/runs/{run}.yaml")
        assert cfg["run"]["decodings"] == [{"name": "thinking", **runconfig.DECODING_PRESETS["thinking"]}]
