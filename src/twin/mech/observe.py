"""Observational pass (Experiment 3): residual norms, MLP deltas, direct-logit attribution, routing.

For every persona x task, the four conditions (own, none, contrast, random) are run and
compared at the same token positions: the question tokens (identical text in all conditions)
and the answer position (the last prompt token).

Direction ``d`` of a persona x task = unembedding of the option chosen under the own persona
minus that of its runner-up. It is fixed across the four conditions. Direct-logit attribution
freezes the final RMSNorm at the prompt's own scale, so embedding + all mixer outputs + all
MLP outputs sum to the logit difference (tested).

Accumulated over own-persona prompts, per fold of personas: mean MLP output at every question
and answer token (per question variant; reference for mean-ablation). Per persona: expert
routing counts by condition, region, layer and expert.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from . import model as M
from . import prompts as P

LAYER_FIELDS = ("resid_norm_q", "resid_norm_a", "dla_mlp", "dla_mixer", "lens",
                "diff_resid_q", "diff_resid_a", "diff_mlp_q", "diff_mlp_a")
MAX_OPTIONS = 10


def final_scale(norm, x: torch.Tensor) -> torch.Tensor:
    """Elementwise factor the final RMSNorm applies to ``x`` (zero-centered weight)."""
    x = x.float()
    s = (1.0 + norm.weight.float()) * torch.rsqrt(x.pow(2).mean() + norm.eps)
    if not torch.allclose(s * x, norm(x[None])[0].float(), rtol=1e-3, atol=1e-4):
        raise RuntimeError("final norm is not the expected zero-centered RMSNorm")
    return s


@contextmanager
def hooks():
    """Collect hook handles and always remove them."""
    handles: List[Any] = []
    try:
        yield handles
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def suffix_mlp(model, enc: P.Encoded) -> torch.Tensor:
    """MLP outputs [layers, question + answer tokens, d] (CPU, in the model's dtype, so exact) of
    one prompt, computed as in the observation pass: cached prefix, then the question and answer
    tokens."""
    cut = enc.regions["question"][0]
    q, a = ((s - cut, e - cut) for s, e in (enc.regions["question"], enc.regions["answer"]))
    runner = M.Runner(model, max_prefixes=1)
    runner.prefix(enc.ids[:cut])
    cap = Capture(model, q, a, routing=False, neurons=False)
    with cap.on():
        runner.logits(enc.ids, cut)
    return cap.stacked("mlp").to(next(model.parameters()).dtype).cpu()


class Capture:
    """Activations of one suffix pass at the question and answer tokens (float32, on device)."""

    def __init__(self, model, q: Tuple[int, int], a: Tuple[int, int], routing: bool, neurons: bool):
        self.model, self.routing, self.neurons = model, routing, neurons
        self.pos = list(range(*q)) + list(range(*a))
        self.n_q = q[1] - q[0]
        L = len(M.layers(model))
        self.resid: List[Optional[torch.Tensor]] = [None] * L     # [positions, d]
        self.mlp: List[Optional[torch.Tensor]] = [None] * L       # [positions, d]
        self.mixer: List[Optional[torch.Tensor]] = [None] * L     # [d] at the answer position
        self.preact: List[Optional[torch.Tensor]] = [None] * L    # [d_ff] at the answer position
        self.experts: List[Optional[torch.Tensor]] = [None] * L   # [suffix tokens, top_k]
        self.embed: Optional[torch.Tensor] = None

    @contextmanager
    def on(self):
        with hooks() as hs:
            def grab(store, i, where):
                def fn(_m, _inp, out):
                    x = M.first(out)
                    store[i] = x[0, where].detach().float()
                return fn

            def pre_embed(_m, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                self.embed = x[0, -1].detach().float()

            def pre_down(i):
                def fn(_m, args):
                    self.preact[i] = args[0].reshape(-1, args[0].shape[-1])[-1].detach().float()
                return fn

            def gate(i):
                def fn(_m, _inp, out):
                    self.experts[i] = out[2].detach()
                return fn

            for i, layer in enumerate(M.layers(self.model)):
                hs.append(layer.register_forward_hook(grab(self.resid, i, self.pos)))
                hs.append(layer.mlp.register_forward_hook(grab(self.mlp, i, self.pos)))
                hs.append(M.mixer(layer).register_forward_hook(grab(self.mixer, i, -1)))
                if self.neurons:
                    hs.append(layer.mlp.down_proj.register_forward_pre_hook(pre_down(i)))
                if self.routing:
                    hs.append(layer.mlp.gate.register_forward_hook(gate(i)))
            hs.append(M.layers(self.model)[0].register_forward_pre_hook(pre_embed, with_kwargs=True))
            yield self

    def stacked(self, name: str) -> torch.Tensor:
        return torch.stack(getattr(self, name))


@contextmanager
def routing_counts(model, spans: Dict[str, Tuple[int, int]]):
    """Expert counts [layers, experts] per region for one forward pass."""
    L, E = len(M.layers(model)), M.layers(model)[0].mlp.gate.num_experts
    counts = {r: torch.zeros(L, E, dtype=torch.int64) for r in spans}
    with hooks() as hs:
        def fn_for(i):
            def fn(_m, _inp, out):
                for r, (a, b) in spans.items():
                    if b > a:
                        counts[r][i] += torch.bincount(out[2][a:b].flatten().cpu(), minlength=E)
            return fn
        for i, layer in enumerate(M.layers(model)):
            hs.append(layer.mlp.gate.register_forward_hook(fn_for(i)))
        yield counts


def attribution(model, cap: Capture, d: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per-layer contributions to the logit difference along ``d`` at the answer position."""
    norm = M.text_model(model).norm
    x = cap.resid[-1][-1]
    s = final_scale(norm, x)
    sd = s * d
    lens = torch.stack([norm(r[-1][None])[0].float() @ d for r in cap.resid])
    return {"dla_mlp": torch.stack([m[-1] @ sd for m in cap.mlp]),
            "dla_mixer": torch.stack([m @ sd for m in cap.mixer]),
            "dla_embed": cap.embed @ sd, "lens": lens, "scaled_direction": sd}


def option_readout(logits: torch.Tensor, option_ids: List[int]) -> Dict[str, Any]:
    logp = torch.log_softmax(logits, dim=-1)
    opt = logp[option_ids]
    probs = torch.softmax(opt, dim=-1).cpu().numpy()
    order = np.argsort(-probs)
    return {"probs": probs, "pred": int(order[0]) + 1, "runner": int(order[1]) + 1,
            "valid_mass": float(opt.exp().sum()), "top1_valid": bool(int(logits.argmax()) in option_ids)}


class Observer:
    def __init__(self, model, tokenizer, mdata: P.MechData, collect_means: Optional[bool] = None):
        self.model, self.tok, self.data = model, tokenizer, mdata
        self.moe = M.is_moe(model)
        self.collect_means = (not self.moe) if collect_means is None else collect_means
        self.option_ids = P.option_token_ids(tokenizer, 9)
        self.L = len(M.layers(model))
        self.W_U = model.lm_head.weight
        self.runner = M.Runner(model, max_prefixes=4)   # own, none, random, and the current contrast persona
        self.fold_of = {p: i % 2 for i, p in enumerate(mdata.pids)}
        self.state: Dict[str, Any] = {"done": [], "records": [], "layer": {f: [] for f in LAYER_FIELDS}, "routing": {},
                                      "tokens": {}, "mean_sum": {}, "mean_n": {}, "neuron": {}}

    # -- helpers ------------------------------------------------------------------------

    def _run(self, enc: P.Encoded, neurons: bool) -> Tuple[torch.Tensor, Capture]:
        cut = enc.regions["question"][0]
        shift = {r: (a - cut, b - cut) for r, (a, b) in enc.regions.items() if r != "persona"}
        if self.moe and enc.regions["persona"][1] > 0:
            a, b = enc.regions["persona"]
            ctx = lambda: routing_counts(self.model, {"persona": (a, b)})  # noqa: E731
            self.runner.prefix_context = ctx
        else:
            self.runner.prefix_context = None
        cap = Capture(self.model, shift["question"], shift["answer"], routing=self.moe, neurons=neurons)
        self.runner.prefix(enc.ids[:cut])       # before the hooks: they must see only the suffix
        with cap.on():
            logits = self.runner.logits(enc.ids, cut)
        return logits, cap

    def _add_routing(self, pid: int, task: str, cond: str, enc: P.Encoded, cap: Capture) -> None:
        c = P.CONDITIONS.index(cond)
        E = M.layers(self.model)[0].mlp.gate.num_experts
        if pid not in self.state["routing"]:
            self.state["routing"][pid] = np.zeros((len(P.CONDITIONS), len(P.REGIONS), self.L, E), dtype=np.int32)
            self.state["tokens"][pid] = np.zeros((len(P.CONDITIONS), len(P.REGIONS)), dtype=np.int64)
        counts, tokens = self.state["routing"][pid], self.state["tokens"][pid]
        cut = enc.regions["question"][0]
        # persona tokens: own and random share one persona across tasks, count it once
        a, b = enc.regions["persona"]
        if b > a and (cond == "contrast" or task == P.TASK_NAMES[0]):
            extra = self.runner.prefix(enc.ids[:cut])[1]
            counts[c, 0] += extra["persona"].numpy().astype(np.int32)
            tokens[c, 0] += b - a
        for r in ("question", "answer"):
            a, b = enc.regions[r]
            ri = P.REGIONS.index(r)
            for i in range(self.L):
                idx = cap.experts[i][a - cut:b - cut].flatten().cpu().numpy()
                counts[c, ri, i] += np.bincount(idx, minlength=E).astype(np.int32)
            tokens[c, ri] += b - a

    # -- main ---------------------------------------------------------------------------

    @torch.no_grad()
    def run_pid(self, pid: int) -> None:
        st, fold = self.state, self.fold_of[pid]
        for task in P.TASK_NAMES:
            item = self.data.items[pid][task]
            own: Optional[Capture] = None
            d = chosen = runner = None
            for cond in P.CONDITIONS:
                enc = P.encode(self.tok, self.data.prompt(pid, task, cond))
                logits, cap = self._run(enc, neurons=not self.moe and cond in ("own", "none"))
                ro = option_readout(logits, self.option_ids[: item.n_options])
                if cond == "own":
                    own, chosen, runner = cap, ro["pred"], ro["runner"]
                    d = (self.W_U[self.option_ids[chosen - 1]] - self.W_U[self.option_ids[runner - 1]]).float()
                if len(cap.pos) != len(own.pos):
                    raise RuntimeError(f"pid {pid} {task} {cond}: question tokens do not align across conditions")
                att = attribution(self.model, cap, d)
                resid, mlp = cap.stacked("resid"), cap.stacked("mlp")
                nq = cap.n_q
                dr, dm = resid - own.stacked("resid"), mlp - own.stacked("mlp")
                row = {"resid_norm_q": resid[:, :nq].norm(dim=-1).mean(1), "resid_norm_a": resid[:, -1].norm(dim=-1),
                       "dla_mlp": att["dla_mlp"], "dla_mixer": att["dla_mixer"], "lens": att["lens"],
                       "diff_resid_q": dr[:, :nq].norm(dim=-1).mean(1), "diff_resid_a": dr[:, -1].norm(dim=-1),
                       "diff_mlp_q": dm[:, :nq].norm(dim=-1).mean(1), "diff_mlp_a": dm[:, -1].norm(dim=-1)}
                for f in LAYER_FIELDS:
                    st["layer"][f].append(row[f].cpu().numpy().astype(np.float32))
                probs = np.full(MAX_OPTIONS, np.nan, dtype=np.float32)
                probs[: item.n_options] = ro["probs"]
                st["records"].append({
                    "pid": pid, "fold": fold, "task": task, "qid": item.qid, "condition": cond,
                    "source_pid": self.data.source_pid(pid, task, cond), "n_options": item.n_options,
                    "human": item.human, "pred": ro["pred"], "chosen": chosen, "runner": runner,
                    "logit_diff": float(logits[self.option_ids[chosen - 1]] - logits[self.option_ids[runner - 1]]),
                    "dla_embed": float(att["dla_embed"]), "valid_mass": ro["valid_mass"], "top1_valid": ro["top1_valid"],
                    "accuracy": P.scaled_accuracy(item.qid, ro["pred"], item.human), "n_tokens": len(enc.ids),
                    "probs": probs})
                if not self.moe and cond in ("own", "none"):
                    self._add_neurons(fold, cond, cap, att["scaled_direction"])
                if cond == "own" and self.collect_means:
                    key = (fold, item.qid)
                    if key not in st["mean_sum"]:
                        st["mean_sum"][key] = torch.zeros(mlp.shape, dtype=torch.float32)
                        st["mean_n"][key] = 0
                    st["mean_sum"][key] += mlp.cpu()
                    st["mean_n"][key] += 1
                if self.moe:
                    self._add_routing(pid, task, cond, enc, cap)
        st["done"].append(pid)

    def _add_neurons(self, fold: int, cond: str, cap: Capture, sd: torch.Tensor) -> None:
        """Running sum of each MLP neuron's contribution to the logit difference."""
        contrib = torch.stack([cap.preact[i] * (layer.mlp.down_proj.weight.float().T @ sd)
                               for i, layer in enumerate(M.layers(self.model))]).cpu()
        key = (fold, cond)
        if key not in self.state["neuron"]:
            self.state["neuron"][key] = [torch.zeros_like(contrib), 0]
        self.state["neuron"][key][0] += contrib
        self.state["neuron"][key][1] += 1

    # -- output -------------------------------------------------------------------------

    def arrays(self) -> Dict[str, np.ndarray]:
        st = self.state
        out = {f: np.stack(st["layer"][f]) for f in LAYER_FIELDS}
        out["probs"] = np.stack([r["probs"] for r in st["records"]])
        if self.moe:
            pids = sorted(st["routing"])
            out["routing_pids"] = np.array(pids)
            out["routing_counts"] = np.stack([st["routing"][p] for p in pids])
            out["routing_tokens"] = np.stack([st["tokens"][p] for p in pids])
        return out

    def means(self) -> Dict[Tuple[int, str], torch.Tensor]:
        """(fold, qid) -> mean MLP output [layers, question+answer tokens, d], bfloat16."""
        return {k: (v / self.state["mean_n"][k]).to(torch.bfloat16) for k, v in self.state["mean_sum"].items()}

    def top_neurons(self, per_layer: int = 20) -> List[Dict[str, Any]]:
        if not self.state["neuron"]:
            return []
        mean = {c: sum(v[0] for k, v in self.state["neuron"].items() if k[1] == c) /
                sum(v[1] for k, v in self.state["neuron"].items() if k[1] == c) for c in ("own", "none")}
        delta = mean["own"] - mean["none"]
        rows = []
        for layer in range(delta.shape[0]):
            for n in torch.argsort(-delta[layer].abs())[:per_layer].tolist():
                rows.append({"layer": layer, "neuron": n, "delta": float(delta[layer, n]),
                             "own": float(mean["own"][layer, n]), "none": float(mean["none"][layer, n])})
        return rows
