#!/usr/bin/env python3
"""Experiment 3 (mechanism): selfcheck -> observe -> select -> ablate -> report.

    python scripts/run_mech.py --config $RUN_DIR/config.yaml --run-dir $RUN_DIR [--stages observe,select]

Launched by slurm/mech.sbatch. Stages come from run.mech.stages:
  selfcheck  selfcheck.json: the active Gated DeltaNet kernel vs reference PyTorch code on random
             inputs, and cached prefix vs full pass on real prompts (MoE: with expert routing
             pinned, unpinned differences recorded as routing noise); the job stops on disagreement
  observe  records.csv, arrays.npz, means.pt (dense), neurons.csv (dense), layers.csv, conditions.csv
  select   sets.json (cross-fitted candidate + control sets), candidates.csv, stability.json.
           run.mech.select_unit: auto (experts for MoE, MLP layers for dense), layers (also
           for MoE: whole MoE blocks, ranked like dense MLPs) or experts
  ablate   ablate.jsonl (one record per persona x task x set; resumable). Dense models: the
           chosen MLP layers get run.mech.ablate_reference at the question and answer tokens,
           persona_mean (their mean over the other fold's own-persona prompts; removes what
           varies between personas) or no_persona (their output for the same question without
           a persona; removes the persona's whole effect on them). MoE: experts are masked.
  report   ablation_pairs.csv, ablation_summary.csv
All files go to $RUN_DIR/mech/. An ablate run reads observe/select output from
run.mech.observe_run (a run name under $TWIN_RESULTS_DIR/runs) or from its own directory.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from twin import data, runconfig  # noqa: E402
from twin.mech import prompts as P  # noqa: E402
from twin.mech import report, select  # noqa: E402

MECH_DEFAULTS: Dict[str, Any] = {
    "stages": ["observe", "select"], "seed": 20261124, "max_blocks": None, "checkpoint_every": 50,
    "observe_run": None, "ks_layers": [2, 4, 8], "ks_experts": [16, 64, 256], "n_controls": 5, "n_boot": 200,
    "device": "cuda", "dtype": "bfloat16", "selfcheck_tol": 0.1, "kernel_tol": 0.05,
    "ablate_reference": "persona_mean", "select_unit": "auto",
}
ABLATE_REFERENCES = ("persona_mean", "no_persona")


def atomic_pickle(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


class Context:
    def __init__(self, cfg: Dict[str, Any], run_dir: Path):
        self.cfg, self.run_dir = cfg, run_dir
        self.mech = {**MECH_DEFAULTS, **(cfg["run"].get("mech") or {})}
        self.out = run_dir / "mech"
        self.out.mkdir(parents=True, exist_ok=True)
        obs = self.mech["observe_run"]
        self.obs = data.results_dir() / "runs" / obs / "mech" if obs else self.out
        self._model = None
        self._data = None

    @property
    def pids(self) -> List[int]:
        everyone = [int(r["pid"]) for r in data.iter_wave_split(["pid"])]
        return runconfig.select_pids(self.cfg["run"]["personas"], everyone)

    def data(self) -> P.MechData:
        if self._data is None:
            self._data = P.load(self.pids, self.mech["seed"], self.mech["max_blocks"])
        return self._data

    def kernels(self):
        """fla's kernels are GPU-only, so CPU runs (tests) use the reference code."""
        from twin.mech import model as M
        return M.reference_kernels() if str(self.mech["device"]) == "cpu" else contextlib.nullcontext()

    def model(self):
        if self._model is None:
            from twin.mech import model as M
            t0 = time.time()
            self._model = M.load_model(self.cfg["model"]["hf_id"], self.mech["device"], self.mech["dtype"],
                                       revision=self.cfg["model"].get("revision"))
            try:
                import fla  # noqa: F401
                fast = "fla installed"
            except Exception as exc:  # noqa: BLE001
                fast = f"fla NOT usable ({exc}); Gated DeltaNet runs the slow reference path"
            print(f"model loaded in {time.time() - t0:.0f} s; {fast}", flush=True)
        return self._model


def load_observation(obs: Path) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, Any]]:
    if not (obs / "observe_meta.json").exists():
        sys.exit(f"{obs} has no finished observation (observe_meta.json missing)")
    with np.load(obs / "arrays.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return pd.read_csv(obs / "records.csv"), arrays, json.loads((obs / "observe_meta.json").read_text())


# --------------------------------------------------------------------------- selfcheck


def stage_selfcheck(ctx: Context) -> None:
    """The tests cover the reference code on CPU; the cluster runs the fla kernels. Check here,
    on the real model, that (a) the active kernel matches the reference code, including states,
    and (b) continuing from a cached prefix gives the same answer probabilities as a full pass.
    (a) is the sensitive part: answer probabilities can hide a wrong kernel.

    In an MoE model, any two ways of computing the same pass in bf16 (cached or not, fla or
    reference kernel) round differently, and that flips the expert choice wherever two router
    logits are nearly tied; one flip changes that token's MLP output, so answer probabilities
    move without any error in the code. For MoE models the prompt comparisons are therefore
    judged with the routing pinned to the full pass's (intervene.pin_routing); the unpinned
    differences and the share of expert choices that flipped are recorded as routing noise."""
    from twin.mech import intervene
    from twin.mech import model as M

    model, tok = ctx.model()
    moe = M.is_moe(model)
    kernel = M.kernel_check(model)
    print(f"selfcheck kernel, relative errors: {({k: round(v, 5) for k, v in kernel.items()})}", flush=True)
    mdata = ctx.data()
    option_ids = P.option_token_ids(tok, 9)
    top_k = M.layers(model)[0].mlp.gate.top_k if moe else 0
    rows = []

    def probs(logits, n):
        return logits[option_ids[:n]].softmax(-1).cpu().numpy()

    def flipped(flips: Dict[int, int], tokens: int) -> float:
        return sum(flips.values()) / (len(flips) * tokens * top_k)

    for pid in mdata.pids[:2]:
        for task in P.TASK_NAMES[:2]:
            n = mdata.items[pid][task].n_options
            for cond in ("own", "none"):
                enc = P.encode(tok, mdata.prompt(pid, task, cond))
                cut = enc.regions["question"][0]
                runner = M.Runner(model, max_prefixes=1)
                t0 = time.time()
                with intervene.record_routing(model) if moe else contextlib.nullcontext({}) as routing:
                    full = probs(runner.logits(enc.ids, 0), n)
                seconds = time.time() - t0

                def change(logits) -> float:
                    return float(np.abs(probs(logits, n) - full).max())

                runner.prefix(enc.ids[:cut])
                row = {"pid": pid, "task": task, "condition": cond, "tokens": len(enc.ids), "full_pass_seconds": round(seconds, 2),
                       "cached_vs_full": change(runner.logits(enc.ids, cut))}
                if moe:
                    with intervene.pin_routing(model, routing, cut) as flips:
                        row["cached_vs_full_pinned"] = change(runner.logits(enc.ids, cut))
                    row["flipped_cached"] = flipped(flips, len(enc.ids) - cut)
                if cond == "none":      # short prompt: the reference code is slow
                    with M.reference_kernels():
                        row["kernels_vs_reference"] = change(M.Runner(model).logits(enc.ids, 0))
                        if moe:
                            with intervene.pin_routing(model, routing, 0) as flips:
                                row["kernels_vs_reference_pinned"] = change(M.Runner(model).logits(enc.ids, 0))
                            row["flipped_kernels"] = flipped(flips, len(enc.ids))
                rows.append(row)
                print("selfcheck " + json.dumps(row), flush=True)
    checked = ("cached_vs_full_pinned", "kernels_vs_reference_pinned") if moe else ("cached_vs_full", "kernels_vs_reference")
    worst = {k: max(r[k] for r in rows if k in r) for k in checked}
    noise = {k: max(r[k] for r in rows if k in r) for k in
             ("cached_vs_full", "kernels_vs_reference", "flipped_cached", "flipped_kernels")} if moe else {}
    (ctx.out / "selfcheck.json").write_text(json.dumps({"kernel": kernel, "prompts": rows, "checked": worst,
                                                        "routing_noise": noise}, indent=2))
    if moe:
        print(f"selfcheck routing noise (MoE, not checked): largest unpinned change {noise['cached_vs_full']:.4f} cached, "
              f"{noise['kernels_vs_reference']:.4f} kernels; expert choices flipped at most "
              f"{noise['flipped_cached']:.2%} cached, {noise['flipped_kernels']:.2%} kernels", flush=True)
    print(f"selfcheck: largest change in an answer probability {worst}, tolerance {ctx.mech['selfcheck_tol']}", flush=True)
    if not (all(v <= ctx.mech["selfcheck_tol"] for v in worst.values())        # also catches NaN
            and all(v <= ctx.mech["kernel_tol"] for v in kernel.values())):
        sys.exit("selfcheck failed: do not trust mechanistic results from this setup")


# --------------------------------------------------------------------------- observe


def stage_observe(ctx: Context) -> None:
    import torch

    from twin.mech import model as M
    from twin.mech.observe import LAYER_FIELDS, Observer

    model, tok = ctx.model()
    mdata = ctx.data()
    ob = Observer(model, tok, mdata)
    ckpt = ctx.out / "observe_state.pkl"
    if ckpt.exists():
        with open(ckpt, "rb") as f:
            ob.state = pickle.load(f)
        print(f"resuming: {len(ob.state['done'])} personas done", flush=True)
    todo = [p for p in mdata.pids if p not in set(ob.state["done"])]
    t0 = time.time()
    for n, pid in enumerate(todo, 1):
        ob.run_pid(pid)
        if n == 1 or n % 10 == 0 or n == len(todo):
            rate = (time.time() - t0) / n
            print(f"observe {n}/{len(todo)}: {rate:.1f} s/persona, about {rate * (len(todo) - n) / 60:.0f} min left", flush=True)
        if n % ctx.mech["checkpoint_every"] == 0 and n < len(todo):
            atomic_pickle(ob.state, ckpt)
    rec = pd.DataFrame([{k: v for k, v in r.items() if k != "probs"} for r in ob.state["records"]])
    rec.to_csv(ctx.out / "records.csv", index=False)
    arrays = ob.arrays()
    np.savez_compressed(ctx.out / "arrays.npz", **arrays)
    if ob.collect_means:
        torch.save(ob.means(), ctx.out / "means.pt")
    neurons = ob.top_neurons()
    if neurons:
        pd.DataFrame(neurons).to_csv(ctx.out / "neurons.csv", index=False)
    report.layer_table(rec, arrays, LAYER_FIELDS).to_csv(ctx.out / "layers.csv", index=False)
    table = report.condition_table(rec)
    table.to_csv(ctx.out / "conditions.csv", index=False)
    gate = M.layers(model)[0].mlp.gate if ob.moe else None
    meta = {"model": ctx.cfg["model"]["hf_id"], "revision": ctx.cfg["model"].get("revision"), "moe": ob.moe, "layers": ob.L, "layer_types": M.layer_types(model),
            "num_experts": gate.num_experts if gate else None, "top_k": gate.top_k if gate else None,
            "n_personas": len(mdata.pids), "fold_of": {str(k): v for k, v in ob.fold_of.items()}, "seed": ctx.mech["seed"],
            "max_blocks": ctx.mech["max_blocks"], "prefix_passes": ob.runner.prefix_passes, "seconds": time.time() - t0}
    (ctx.out / "observe_meta.json").write_text(json.dumps(meta, indent=2))
    if ckpt.exists():
        ckpt.unlink()
    print(table[table["task"] == "all"].round(3).to_string(index=False), flush=True)


# --------------------------------------------------------------------------- select


def stage_select(ctx: Context) -> None:
    rec, arrays, meta = load_observation(ctx.obs)
    unit = ctx.mech["select_unit"]
    if unit not in ("auto", "layers", "experts") or (unit == "experts" and not meta["moe"]):
        sys.exit(f"mech.select_unit must be auto, layers or experts (experts only for MoE), not {unit!r}")
    experts = meta["moe"] and unit != "layers"     # layers: MLP or whole MoE block outputs, ranked the same way
    fold_of = {int(k): v for k, v in meta["fold_of"].items()}
    rows_of = {int(p): i for i, p in enumerate(arrays["routing_pids"])} if experts else {}
    rng = P.stream("bootstrap", ctx.mech["seed"])
    folds: Dict[int, Dict[str, Any]] = {}
    table, stability = [], {}
    for f in sorted(set(fold_of.values())):
        train = sorted(p for p, v in fold_of.items() if v != f) or sorted(fold_of)
        if experts:
            rows = [rows_of[p] for p in train]
            c, t = arrays["routing_counts"], arrays["routing_tokens"]
            scores = select.expert_scores(c, t, rows)
            usage = select.expert_frequency(c, t, rows, "none")
            folds[f] = {"scores": scores, "usage": usage, "top_k": meta["top_k"]}
            own = select.expert_frequency(c, t, rows, "own")
            vs_contrast = select.expert_scores(c, t, rows, "contrast")
            for rank, (layer, e) in enumerate(select.top_experts(scores, max(ctx.mech["ks_experts"]), meta["top_k"], meta["num_experts"])):
                table.append({"fold": f, "rank": rank, "layer": layer, "expert": e, "score": scores[layer, e],
                              "freq_own": own[layer, e], "freq_none": usage[layer, e], "score_vs_contrast": vs_contrast[layer, e]})
            for k in ctx.mech["ks_experts"]:
                stability[f"fold{f}_k{k}"] = select.bootstrap_stability(
                    lambda s: select.expert_scores(c, t, s),
                    lambda sc, k=k: select.top_experts(sc, k, meta["top_k"], meta["num_experts"]), rows, ctx.mech["n_boot"], rng)
        else:
            sub = rec["pid"].isin(train).to_numpy()
            fn = select.bootstrap_layer_scores(rec[sub], arrays["dla_mlp"][sub])
            scores = fn(train)
            folds[f] = {"scores": scores, "types": meta["layer_types"]}
            for rank, layer in enumerate(select.top_layers(scores, meta["layers"])):
                table.append({"fold": f, "rank": rank, "layer": layer, "type": meta["layer_types"][layer], "score": scores[layer]})
            for k in ctx.mech["ks_layers"]:
                stability[f"fold{f}_k{k}"] = select.bootstrap_stability(
                    fn, lambda sc, k=k: select.top_layers(sc, k), train, ctx.mech["n_boot"], rng)
    kind = "experts" if experts else "layers"
    sets = select.build_sets(kind, ctx.mech[f"ks_{kind}"], ctx.mech["n_controls"], ctx.mech["seed"], folds)
    (ctx.out / "sets.json").write_text(json.dumps({"kind": kind, "sets": sets}, indent=1))
    (ctx.out / "stability.json").write_text(json.dumps(stability, indent=2))
    pd.DataFrame(table).to_csv(ctx.out / "candidates.csv", index=False)
    print(f"select: {len(sets)} {kind} sets; bootstrap Jaccard {({k: round(v['mean'], 2) for k, v in stability.items()})}", flush=True)


# --------------------------------------------------------------------------- ablate


def stage_ablate(ctx: Context) -> None:
    import torch

    from twin.mech import intervene
    from twin.mech import model as M
    from twin.mech.observe import option_readout, suffix_mlp

    reference = ctx.mech["ablate_reference"]
    if reference not in ABLATE_REFERENCES:
        sys.exit(f"mech.ablate_reference must be one of {ABLATE_REFERENCES}, not {reference!r}")
    rec, _, meta = load_observation(ctx.obs)
    # sets chosen by a select stage of this run win over the observation run's own
    sets_path = ctx.out / "sets.json" if (ctx.out / "sets.json").exists() else ctx.obs / "sets.json"
    if not sets_path.exists():
        sys.exit(f"{sets_path} missing: run the select stage first")
    spec = json.loads(sets_path.read_text())
    if reference != "persona_mean" and spec["kind"] != "layers":
        sys.exit(f"mech.ablate_reference {reference!r} applies to MLP layers (dense models); experts are masked")
    print(f"ablate: {len(spec['sets'])} {spec['kind']} sets from {sets_path}, {reference} reference", flush=True)
    if meta["model"] != ctx.cfg["model"]["hf_id"]:
        sys.exit(f"observation is for {meta['model']}, this run uses {ctx.cfg['model']['hf_id']}")
    if meta["seed"] != ctx.mech["seed"] or meta["max_blocks"] != ctx.mech["max_blocks"]:
        sys.exit("mech.seed and mech.max_blocks must match the observation run")
    fold_of = {int(k): v for k, v in meta["fold_of"].items()}
    missing = [p for p in ctx.pids if p not in fold_of]
    if missing:
        sys.exit(f"{len(missing)} personas were not observed, e.g. {missing[:3]}")
    path = ctx.out / "ablate.jsonl"
    done = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:      # a killed job can leave a partial last line
                    continue
                if r.get("reference", "persona_mean") != reference:
                    sys.exit(f"{path} holds results with reference {r.get('reference', 'persona_mean')!r}; this run uses {reference!r}")
                done.add((r["pid"], r["task"], r["k"], r["name"]))
    if spec["kind"] == "layers" and reference == "persona_mean" and not (ctx.obs / "means.pt").exists():
        sys.exit(f"{ctx.obs / 'means.pt'} missing: the persona_mean reference needs the observation's means.pt "
                 "(MoE observations never save it); use mech.ablate_reference: no_persona")
    model, tok = ctx.model()
    mdata = ctx.data()
    means = torch.load(ctx.obs / "means.pt", map_location="cpu") if spec["kind"] == "layers" and reference == "persona_mean" else None
    no_persona: Dict[str, Any] = {}      # qid -> MLP outputs; the no-persona prompt is the same for every persona
    option_ids = P.option_token_ids(tok, 9)
    runner = M.Runner(model, max_prefixes=1)
    observed = rec[rec["condition"] == "own"].set_index(["pid", "task"])["pred"].to_dict()

    t0, mismatch, n_new, own_fold = time.time(), 0, 0, 0
    with open(path, "a") as f:
        if path.stat().st_size and not path.read_bytes().endswith(b"\n"):
            f.write("\n")
        for n, pid in enumerate(mdata.pids, 1):
            fold = fold_of[pid]
            my_sets = [{"k": 0, "name": "unablated", "members": []}] + [s for s in spec["sets"] if s["fold"] == fold]
            for task in P.TASK_NAMES:
                todo = [s for s in my_sets if (pid, task, s["k"], s["name"]) not in done]
                if not todo:
                    continue
                item = mdata.items[pid][task]
                enc = P.encode(tok, mdata.prompt(pid, task, "own"))
                cut = enc.regions["question"][0]
                pos = [i - cut for r in ("question", "answer") for i in range(*enc.regions[r])]
                runner.prefix(enc.ids[:cut])
                ref = None
                if spec["kind"] == "layers" and reference == "persona_mean":     # from the other fold's personas
                    ref = next((means[k] for k in ((1 - fold, item.qid), (fold, item.qid)) if k in means))
                    own_fold += (1 - fold, item.qid) not in means
                elif spec["kind"] == "layers":
                    if item.qid not in no_persona:
                        no_persona[item.qid] = suffix_mlp(model, P.encode(tok, mdata.prompt(pid, task, "none")))
                    ref = no_persona[item.qid]
                for s in todo:
                    if s["name"] == "unablated":
                        logits = runner.logits(enc.ids, cut)
                    elif spec["kind"] == "layers":
                        with intervene.mean_ablate_mlps(model, s["members"], pos, ref):
                            logits = runner.logits(enc.ids, cut)
                    else:
                        with intervene.mask_experts(model, [tuple(m) for m in s["members"]], pos):
                            logits = runner.logits(enc.ids, cut)
                    ro = option_readout(logits, option_ids[: item.n_options])
                    if s["name"] == "unablated":
                        mismatch += ro["pred"] != observed[(pid, task)]
                    f.write(json.dumps({"pid": pid, "fold": fold, "task": task, "qid": item.qid, "k": s["k"], "name": s["name"],
                                        "reference": reference,
                                        "pred": ro["pred"], "human": item.human,
                                        "accuracy": P.scaled_accuracy(item.qid, ro["pred"], item.human),
                                        "probs": [round(float(x), 6) for x in ro["probs"]],
                                        "valid_mass": ro["valid_mass"], "top1_valid": ro["top1_valid"]}) + "\n")
                    n_new += 1
            f.flush()
            if n == 1 or n % 10 == 0:
                print(f"ablate {n}/{len(mdata.pids)} personas, {n_new} passes, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"ablate done ({reference} reference): {n_new} passes; unablated predictions differing from the observation run: {mismatch}; "
          f"persona x task pairs with same-fold reference means: {own_fold} (0 expected outside smoke tests)", flush=True)


# --------------------------------------------------------------------------- report


def stage_report(ctx: Context) -> None:
    rec, arrays, _ = load_observation(ctx.obs)
    none = (rec["condition"] == "none").to_numpy()
    none_probs = {(int(p), t): arrays["probs"][i] for i, (p, t) in
                  zip(np.flatnonzero(none), zip(rec.loc[none, "pid"], rec.loc[none, "task"]))}
    rows = {}
    with open(ctx.out / "ablate.jsonl") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            rows[(r["pid"], r["task"], r["k"], r["name"])] = r
    pairs = report.ablation_pairs(pd.DataFrame(list(rows.values())), none_probs)
    pairs.to_csv(ctx.out / "ablation_pairs.csv", index=False)
    summary = report.ablation_summary(pairs)
    summary.to_csv(ctx.out / "ablation_summary.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)


STAGES = {"selfcheck": stage_selfcheck, "observe": stage_observe, "select": stage_select, "ablate": stage_ablate, "report": stage_report}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--stages", help="comma-separated; default run.mech.stages")
    args = ap.parse_args()
    ctx = Context(runconfig.load_yaml(args.config), Path(args.run_dir))
    stages = args.stages.split(",") if args.stages else ctx.mech["stages"]
    for s in stages:
        if s not in STAGES:
            sys.exit(f"unknown stage {s!r}; known: {sorted(STAGES)}")
    for s in stages:
        t0 = time.time()
        print(f"== {s}", flush=True)
        with ctx.kernels():
            STAGES[s](ctx)
        print(f"== {s} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
