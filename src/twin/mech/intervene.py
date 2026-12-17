"""Causal interventions (Experiment 3): MLP mean-ablation and expert masking, on chosen token positions.

Both act only inside the suffix pass (question and answer tokens), so the cached persona
prefix is identical for every ablation set.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, Sequence, Tuple

import torch

from . import model as M
from .observe import hooks


@contextmanager
def mean_ablate_mlps(model, layer_ids: Sequence[int], positions: Sequence[int], means: torch.Tensor):
    """Replace the MLP output of ``layer_ids`` at suffix ``positions`` by ``means[layer]``
    ([layers, len(positions), d]): the own-persona mean, or the no-persona outputs."""
    pos = torch.as_tensor(list(positions), dtype=torch.long)
    with hooks() as hs:
        def fn_for(i):
            ref = means[i]
            if ref.shape[0] != len(pos):
                raise ValueError(f"mean has {ref.shape[0]} positions, prompt has {len(pos)}")

            def fn(_m, _inp, out):
                x = M.first(out).clone()
                x[:, pos.to(x.device)] = ref.to(device=x.device, dtype=x.dtype)
                return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
            return fn
        for i in layer_ids:
            hs.append(M.layers(model)[i].mlp.register_forward_hook(fn_for(i)))
        yield


@contextmanager
def record_routing(model):
    """Yields {layer: [tokens, top_k] expert indices}, filled by the next forward pass."""
    got: Dict[int, torch.Tensor] = {}
    with hooks() as hs:
        def fn_for(i):
            def fn(_m, _inp, out):
                got[i] = out[2].detach().clone()
            return fn
        for i, layer in enumerate(M.layers(model)):
            hs.append(layer.mlp.gate.register_forward_hook(fn_for(i)))
        yield got


@contextmanager
def pin_routing(model, routing: Dict[int, torch.Tensor], start: int = 0):
    """Send token t of the next pass to the experts ``routing[layer][start + t]`` (from
    ``record_routing``), weighted by this pass's own router probabilities over those experts,
    renormalized as in the model. Only the discrete choice is taken over, so two passes that
    differ by rounding can be compared without bf16 ties flipping experts. Yields {layer:
    expert choices (token x slot) in which this pass's own top-k differed from the pinned one}."""
    flips: Dict[int, int] = {}
    with hooks() as hs:
        def fn_for(i):
            def fn(_m, _inp, out):
                logits, scores, own = out
                forced = routing[i][start:start + own.shape[0]].to(own.device)
                if forced.shape != own.shape:
                    raise ValueError(f"layer {i}: pinned routing has {forced.shape[0]} tokens, the pass {own.shape[0]}")
                flips[i] = int((forced.unsqueeze(-1) != own.unsqueeze(-2)).all(-1).sum())
                w = torch.softmax(logits, dim=-1, dtype=torch.float).gather(-1, forced)
                return logits, (w / w.sum(dim=-1, keepdim=True)).to(scores.dtype), forced
            return fn
        for i, layer in enumerate(M.layers(model)):
            hs.append(layer.mlp.gate.register_forward_hook(fn_for(i)))
        yield flips


@contextmanager
def mask_experts(model, experts: Sequence[Tuple[int, int]], positions: Sequence[int]):
    """Set the router logits of ``experts`` ((layer, expert) pairs) to -inf at suffix
    ``positions`` and redo top-k selection and renormalization there."""
    by_layer: Dict[int, List[int]] = {}
    for layer, e in experts:
        by_layer.setdefault(int(layer), []).append(int(e))
    pos = torch.as_tensor(list(positions), dtype=torch.long)
    with hooks() as hs:
        def fn_for(masked):
            def fn(mod, _inp, out):
                logits, scores, indices = out
                p = pos.to(logits.device)
                sub = logits[p].clone()
                sub[:, masked] = float("-inf")
                probs = torch.softmax(sub, dim=-1, dtype=torch.float)
                top, idx = torch.topk(probs, mod.top_k, dim=-1)
                top = top / top.sum(dim=-1, keepdim=True)
                scores, indices = scores.clone(), indices.clone()
                scores[p], indices[p] = top.to(scores.dtype), idx
                return logits, scores, indices
            return fn
        for layer, masked in by_layer.items():
            gate = M.layers(model)[layer].mlp.gate
            if len(masked) > gate.num_experts - gate.top_k:
                raise ValueError(f"layer {layer}: masking {len(masked)} experts leaves fewer than top_k")
            hs.append(gate.register_forward_hook(fn_for(masked)))
        yield
