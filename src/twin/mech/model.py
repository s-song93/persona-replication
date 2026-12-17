"""Model loading and cached-prefix forward passes for Qwen3.5 (dense and MoE) in transformers.

The published checkpoints are vision-language models; ``AutoModelForCausalLM`` loads the text
part and renames its weights. ``load_model`` refuses to continue if any weight was not found,
because transformers would otherwise leave it randomly initialized.

All prompts of one persona share a ~24K-token prefix. ``Runner`` computes it once and continues
from a copy of its cache (Gated DeltaNet states included) for every question and every
ablation set, which is what makes the ablation sweeps affordable.
"""
from __future__ import annotations

import copy
import importlib
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Callable, ContextManager, List, Optional, Sequence, Tuple

import torch


KERNEL_FUNCTIONS = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update")
KERNEL_MODULES = ("transformers.models.qwen3_5.modeling_qwen3_5", "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")


@contextmanager
def reference_kernels():
    """Use transformers' own PyTorch code instead of ``fla`` / ``causal_conv1d``. transformers
    picks those packages whenever they import, without looking at the device, but their kernels
    run only on a GPU; on CPU the reference code is the only path that works."""
    saved = []
    try:
        for name in KERNEL_MODULES:
            mod = importlib.import_module(name)
            for f in KERNEL_FUNCTIONS:
                fn = getattr(mod, f)
                saved.append((mod, f, fn))
                while hasattr(fn, "__wrapped__"):
                    fn = fn.__wrapped__
                setattr(mod, f, fn)
        yield
    finally:
        for mod, f, fn in saved:
            setattr(mod, f, fn)


@torch.no_grad()
def kernel_check(model, n_tokens: int = 700, split: int = 300) -> dict:
    """Relative errors of the active Gated DeltaNet kernel against the reference code, on random
    inputs with the model's own head sizes and dtype. Covers the output, the final state, a
    second segment continued from a state (what prefix caching relies on), and one-pass vs
    two-segment agreement of the active kernel itself."""
    net = next(mixer(layer) for layer in layers(model) if hasattr(layer, "linear_attn"))
    mod = importlib.import_module(type(net).__module__)
    fast = ref = mod.torch_chunk_gated_delta_rule
    while hasattr(ref, "__wrapped__"):
        ref = ref.__wrapped__
    p = net.in_proj_qkv.weight
    gen = torch.Generator().manual_seed(0)
    hv = net.num_v_heads

    def rand(*shape, uniform=False):
        x = torch.rand(*shape, generator=gen) if uniform else torch.randn(*shape, generator=gen)
        return x.to(p.device)

    q, k = (rand(1, n_tokens, hv, net.head_k_dim).to(p.dtype) for _ in range(2))
    v = rand(1, n_tokens, hv, net.head_v_dim).to(p.dtype)
    beta = (0.2 * rand(1, n_tokens, hv, uniform=True)).to(p.dtype)
    g = -0.002 * rand(1, n_tokens, hv, uniform=True)       # slow decay: the state must matter later on

    def run(fn, a, b, state):
        return fn(q[:, a:b], k[:, a:b], v[:, a:b], g=g[:, a:b], beta=beta[:, a:b], initial_state=state,
                  output_final_state=True, use_qk_l2norm_in_kernel=True)

    def rel(x, y):
        return float((x.float() - y.float()).norm() / y.float().norm())

    (o1, s1), (r1, t1) = run(fast, 0, split, None), run(ref, 0, split, None)
    (o2, s2), (r2, t2) = run(fast, split, n_tokens, t1.clone()), run(ref, split, n_tokens, t1.clone())
    one, _ = run(fast, 0, n_tokens, None)
    two, _ = run(fast, split, n_tokens, s1.clone())
    return {"output": rel(o1, r1), "state": rel(s1, t1), "continued_output": rel(o2, r2), "continued_state": rel(s2, t2),
            "two_segments_vs_one": rel(two, one[:, split:])}


def load_model(hf_id: str, device: str = "cuda", dtype: str = "bfloat16", revision: Optional[str] = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=revision)
    model, info = AutoModelForCausalLM.from_pretrained(hf_id, revision=revision, dtype=getattr(torch, dtype), attn_implementation="sdpa",
                                                       output_loading_info=True)
    missing = {str(k) for k in info["missing_keys"]}
    if missing:
        raise RuntimeError(f"{hf_id}: {len(missing)} weights missing from the checkpoint, e.g. {sorted(missing)[:3]}")
    if info.get("mismatched_keys"):
        raise RuntimeError(f"{hf_id}: mismatched weights {list(info['mismatched_keys'])[:3]}")
    model.eval().to(device)
    return model, tokenizer


def text_model(model):
    """The module holding ``layers``, ``norm`` and ``embed_tokens``."""
    inner = model.model
    return inner.language_model if hasattr(inner, "language_model") else inner


def layers(model) -> Sequence[torch.nn.Module]:
    return text_model(model).layers


def is_moe(model) -> bool:
    return hasattr(layers(model)[0].mlp, "gate")


def mixer(layer) -> torch.nn.Module:
    return layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn


def layer_types(model) -> List[str]:
    return ["linear" if hasattr(layer, "linear_attn") else "full" for layer in layers(model)]


def first(out):
    return out[0] if isinstance(out, tuple) else out


class Runner:
    """Forward passes with a small LRU of prefix caches.

    ``prefix_context``: optional factory of a context manager active during prefix passes; the
    object it yields is stored with the prefix (routing counts over persona tokens use this).
    """

    def __init__(self, model, max_prefixes: int = 2,
                 prefix_context: Optional[Callable[[], ContextManager[Any]]] = None):
        self.model = model
        self.device = next(model.parameters()).device
        self.max_prefixes = max_prefixes
        self.prefix_context = prefix_context
        self._cache: "OrderedDict[Tuple[int, ...], Tuple[Any, Any]]" = OrderedDict()
        self.prefix_passes = 0

    def _ids(self, ids: Sequence[int]) -> torch.Tensor:
        return torch.tensor([list(ids)], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def prefix(self, ids: Sequence[int]) -> Tuple[Any, Any]:
        key = tuple(ids)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        self.prefix_passes += 1
        if self.prefix_context is None:
            extra = None
            out = self.model(self._ids(ids), use_cache=True, logits_to_keep=1)
        else:
            with self.prefix_context() as extra:
                out = self.model(self._ids(ids), use_cache=True, logits_to_keep=1)
        self._cache[key] = (out.past_key_values, extra)
        while len(self._cache) > self.max_prefixes:
            self._cache.popitem(last=False)
        return self._cache[key]

    @torch.no_grad()
    def logits(self, ids: Sequence[int], cut: int) -> torch.Tensor:
        """Last-position logits (float32). ``ids[:cut]`` must already be cached (call ``prefix``
        before registering hooks), so capture and ablation hooks only ever see ``ids[cut:]``."""
        grabbed = {}
        handle = self.model.lm_head.register_forward_pre_hook(lambda _m, args: grabbed.update(x=args[0].detach()))
        try:
            if cut <= 0:
                self.model(self._ids(ids), use_cache=False, logits_to_keep=1)
            else:
                if tuple(ids[:cut]) not in self._cache:
                    raise RuntimeError("prefix not cached: call Runner.prefix(ids[:cut]) before registering hooks")
                past = copy.deepcopy(self.prefix(ids[:cut])[0])
                self.model(self._ids(ids[cut:]), past_key_values=past, use_cache=True, logits_to_keep=1)
        finally:
            handle.remove()
        return readout(self.model.lm_head, grabbed["x"][0, -1])


def readout(lm_head: torch.nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Float32 logits from a final hidden state. The model's own bf16 logits are rounded to
    multiples of 0.125 at magnitude 16-32, which ties options exactly (7 % of readouts in the
    first smoke run) and quantizes every answer probability."""
    x = x.float()
    out = torch.cat([w.float() @ x for w in lm_head.weight.split(16384)])
    return out if lm_head.bias is None else out + lm_head.bias.float()
