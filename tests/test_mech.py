"""Mechanistic code on tiny random Qwen3.5 models (skipped without torch/transformers >= 5)."""
import copy
import json
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from twin import data, prompts, runconfig
from twin.mech import prompts as P
from twin.mech import report, select

from .conftest import requires_data

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers", minversion="5.0")
pytest.importorskip("transformers.models.qwen3_5_moe")

from twin.mech import intervene, observe  # noqa: E402
from twin.mech import model as M  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_kernels():
    """These tests run on CPU, where fla (if installed, as on the cluster) cannot run."""
    with M.reference_kernels():
        yield


COMMON = dict(vocab_size=300, hidden_size=32, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
              linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
              max_position_embeddings=65536)
DENSE = dict(intermediate_size=64)
MOE = dict(moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts=12, num_experts_per_tok=3)


def tiny(kind):
    torch.manual_seed(0)
    if kind == "dense":
        m = transformers.Qwen3_5ForCausalLM(transformers.Qwen3_5TextConfig(**COMMON, **DENSE))
    else:
        m = transformers.Qwen3_5MoeForCausalLM(transformers.Qwen3_5MoeTextConfig(**COMMON, **MOE))
    with torch.no_grad():       # spread the weights so predictions and routing are not degenerate
        for n, p in m.named_parameters():
            if p.dim() >= 2 and "conv1d" not in n:
                p.mul_(4.0)
    return m.eval()


@pytest.fixture(scope="module")
def dense():
    return tiny("dense")


@pytest.fixture(scope="module")
def moe():
    return tiny("moe")


@pytest.fixture(scope="module")
def tokenizer():
    """Byte-level tokenizer with a Qwen-like chat template; every digit is one token."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    t = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=t)
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n"
                         "{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}{% endif %}")
    return tok


IDS = list(np.random.default_rng(0).integers(0, 300, size=300))


@pytest.mark.parametrize("kind", ["dense", "moe"])
@pytest.mark.parametrize("cut", [1, 70, 299])
def test_prefix_cache_matches_full_pass(kind, cut, request):
    m = request.getfixturevalue(kind)
    full = M.Runner(m).logits(IDS, 0)
    r = M.Runner(m)
    with pytest.raises(RuntimeError, match="not cached"):     # hooks must never reach the prefix
        r.logits(IDS, cut)
    r.prefix(IDS[:cut])
    a, b = r.logits(IDS, cut), r.logits(IDS, cut)
    assert torch.allclose(a, full, atol=1e-4, rtol=1e-4) and torch.equal(a, b) and r.prefix_passes == 1


def test_readout_is_float32(dense):
    """bf16 logits are rounded to multiples of 0.125 at magnitude 16-32; the readout must not be."""
    m = copy.deepcopy(dense)
    with torch.no_grad():
        m.lm_head.weight.mul_(400.0)                          # put logits in the coarse range
    ref = M.Runner(m).logits(IDS, 0)                          # float32 reference
    m = m.to(torch.bfloat16)
    logits = M.Runner(m).logits(IDS, 0)
    assert logits.dtype == torch.float32
    frac = (logits / 0.125) % 1
    assert ((frac > 0.01) & (frac < 0.99)).float().mean() > 0.5
    with torch.no_grad():
        native = m(torch.tensor([IDS]), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    assert torch.linalg.norm(logits - ref) < 2 * torch.linalg.norm(native - ref) + 1e-3


def test_prefix_lru_keeps_the_shared_prefixes(dense):
    r = M.Runner(dense, max_prefixes=4)
    own, none, rnd = (tuple(IDS[i:i + 30]) for i in (0, 40, 80))
    for task in range(3):
        for p in (own, none, tuple(IDS[100 + 10 * task:130 + 10 * task]), rnd):
            r.prefix(p)
    assert r.prefix_passes == 3 + 3          # own, none, random once; one contrast prefix per task


@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_attribution_sums_to_logit_difference(kind, request):
    m = request.getfixturevalue(kind)
    cap = observe.Capture(m, (0, 20), (20, 100), routing=kind == "moe", neurons=kind == "dense")
    r = M.Runner(m)
    r.prefix(IDS[:100])
    with cap.on():
        logits = r.logits(IDS[:200], 100)
    d = m.lm_head.weight[17] - m.lm_head.weight[42]
    att = observe.attribution(m, cap, d.detach())
    total = att["dla_embed"] + att["dla_mlp"].sum() + att["dla_mixer"].sum()
    target = logits[17] - logits[42]
    assert abs(float(target)) > 1e-3 and torch.isclose(total, target, rtol=1e-3, atol=1e-4)
    assert torch.isclose(att["lens"][-1], target, rtol=1e-3, atol=1e-4)
    if kind == "dense":      # neuron contributions sum to the MLP contribution
        sd = att["scaled_direction"]
        for i, layer in enumerate(M.layers(m)):
            assert torch.isclose((cap.preact[i] * (layer.mlp.down_proj.weight.T @ sd)).sum(), att["dla_mlp"][i], rtol=1e-3, atol=1e-4)
    assert cap.stacked("resid").shape == (8, 100, 32) and cap.n_q == 20


def test_hooks_are_removed(dense):
    before = M.Runner(dense).logits(IDS[:50], 0)
    cap = observe.Capture(dense, (0, 5), (5, 50), routing=False, neurons=True)
    with pytest.raises(ZeroDivisionError):
        with cap.on():
            1 / 0
    with intervene.mean_ablate_mlps(dense, [1], range(50), torch.zeros(8, 50, 32)):
        assert not torch.allclose(M.Runner(dense).logits(IDS[:50], 0), before)
    assert torch.equal(M.Runner(dense).logits(IDS[:50], 0), before)
    assert not any(len(layer._forward_hooks) or len(layer.mlp._forward_hooks) for layer in M.layers(dense))


def test_mean_ablation(dense):
    cut, pos = 40, list(range(10, 60))
    cap = observe.Capture(dense, (10, 40), (40, 60), routing=False, neurons=False)
    r = M.Runner(dense)
    r.prefix(IDS[:cut])
    with cap.on():
        base = r.logits(IDS[:100], cut)
    actual = cap.stacked("mlp")
    with intervene.mean_ablate_mlps(dense, range(8), pos, actual):     # replacing by itself changes nothing
        assert torch.allclose(r.logits(IDS[:100], cut), base, atol=1e-5)
    with intervene.mean_ablate_mlps(dense, [3], pos, actual * 0):
        assert not torch.allclose(r.logits(IDS[:100], cut), base, atol=1e-4)
    with pytest.raises(ValueError):
        with intervene.mean_ablate_mlps(dense, [3], pos[:-1], actual):
            r.logits(IDS[:100], cut)


def test_no_persona_reference(dense):
    regions = {"persona": (0, 0), "question": (40, 90), "answer": (90, 100)}
    enc = P.Encoded(ids=list(IDS[:100]), regions=regions)
    ref = observe.suffix_mlp(dense, enc)
    assert ref.shape == (8, 60, 32) and ref.dtype == next(dense.parameters()).dtype
    pos, r = list(range(60)), M.Runner(dense)
    r.prefix(enc.ids[:40])
    base = r.logits(enc.ids, 40)
    with intervene.mean_ablate_mlps(dense, range(8), pos, ref):      # its own outputs: nothing changes
        assert torch.allclose(r.logits(enc.ids, 40), base, atol=1e-5)
    other = list(IDS[200:240]) + list(IDS[40:100])                    # same question and answer, other prefix
    r.prefix(other[:40])
    seen = {}
    with intervene.mean_ablate_mlps(dense, [2, 5], pos, ref):
        with observe.hooks() as hs:
            for i in (2, 3):
                hs.append(M.layers(dense)[i].mlp.register_forward_hook(lambda _m, _x, out, i=i: seen.update({i: M.first(out)[0].clone()})))
            r.logits(other, 40)
    assert torch.equal(seen[2], ref[2]) and not torch.allclose(seen[3], ref[3], atol=1e-4)


def test_expert_masking(moe):
    r, cut, pos = M.Runner(moe), 40, list(range(10, 60))
    seen = {}

    def watch(i):
        def fn(_m, _inp, out):
            seen[i] = out
        return fn

    r.prefix(IDS[:cut])
    base = r.logits(IDS[:100], cut)
    masked = [(2, 0), (2, 5), (2, 7), (4, 1)]
    with intervene.mask_experts(moe, masked, pos):
        with observe.hooks() as hs:
            for i in (2, 4, 5):
                hs.append(M.layers(moe)[i].mlp.gate.register_forward_hook(watch(i)))
            out = r.logits(IDS[:100], cut)
    _, scores, idx = seen[2]
    assert not np.isin(idx[pos].numpy(), [0, 5, 7]).any() and not (seen[4][2][pos] == 1).any()
    assert torch.allclose(scores.sum(-1), torch.ones(60), atol=1e-5) and idx.shape == (60, 3)
    assert all(len(set(row.tolist())) == 3 for row in idx)
    outside = [i for i in range(60) if i not in pos]
    with observe.hooks() as hs:
        hs.append(M.layers(moe)[2].mlp.gate.register_forward_hook(watch(2)))
        r.logits(IDS[:100], cut)
    assert torch.equal(seen[2][2][outside], idx[outside]) and torch.equal(seen[2][1][outside], scores[outside])
    assert not torch.allclose(out, base, atol=1e-5)
    with intervene.mask_experts(moe, [], pos):
        assert torch.equal(r.logits(IDS[:100], cut), base)
    with pytest.raises(ValueError):
        with intervene.mask_experts(moe, [(0, e) for e in range(10)], pos):
            pass


def test_pin_routing(moe):
    r, cut = M.Runner(moe), 40
    with intervene.record_routing(moe) as own:
        full = r.logits(IDS[:100], 0)
    with intervene.record_routing(moe) as other:
        r.logits(IDS[100:200], 0)
    assert set(own) == set(range(8)) and own[0].shape == (100, 3)
    r.prefix(IDS[:cut])
    with intervene.record_routing(moe) as unpinned:
        base = r.logits(IDS[:100], cut)
    with intervene.pin_routing(moe, own, cut) as flips:       # its own routing: nothing changes
        assert torch.allclose(r.logits(IDS[:100], cut), base, atol=1e-6)
    assert torch.allclose(base, full, atol=1e-4) and sum(flips.values()) == 0
    seen = {}
    with intervene.pin_routing(moe, other, cut) as flips:
        with observe.hooks() as hs:
            hs.append(M.layers(moe)[2].mlp.gate.register_forward_hook(lambda _m, _i, out: seen.update(out=out)))
            pinned = r.logits(IDS[:100], cut)
    logits, scores, idx = seen["out"]
    assert torch.equal(idx, other[2][cut:100])
    w = torch.softmax(logits, -1, dtype=torch.float).gather(-1, idx)
    assert torch.allclose(scores, w / w.sum(-1, keepdim=True), atol=1e-6)
    # layer 0's router input does not depend on any pinned layer, so its count is exact
    manual = (other[0][cut:100].unsqueeze(-1) != unpinned[0].unsqueeze(-2)).all(-1).sum()
    assert flips[0] == int(manual) > 0 and not torch.allclose(pinned, base, atol=1e-4)
    with pytest.raises(ValueError, match="pinned routing has"):
        with intervene.pin_routing(moe, own, 90):
            r.logits(IDS[:100], cut)


@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_load_vision_language_checkpoint(kind, tmp_path, tokenizer):
    vis = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=32)
    C, G = ((transformers.Qwen3_5Config, transformers.Qwen3_5ForConditionalGeneration) if kind == "dense" else
            (transformers.Qwen3_5MoeConfig, transformers.Qwen3_5MoeForConditionalGeneration))
    vl = G(C(text_config={**COMMON, **(DENSE if kind == "dense" else MOE)}, vision_config=vis)).eval()
    vl.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    lm, tok = M.load_model(str(tmp_path), device="cpu", dtype="float32")
    x = torch.tensor([IDS[:40]])
    with torch.no_grad():
        assert torch.allclose(vl(x).logits, lm(x).logits, atol=1e-5)
    assert M.is_moe(lm) == (kind == "moe") and len(M.layers(lm)) == 8
    # a checkpoint with missing weights must be refused, not silently randomized
    import safetensors.torch as st
    f = next(tmp_path.glob("*.safetensors"))
    w = st.load_file(f)
    drop = next(k for k in w if "layers.3.linear_attn" in k or "layers.3.self_attn" in k)
    st.save_file({k: v for k, v in w.items() if k != drop}, f, metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="missing"):
        M.load_model(str(tmp_path), device="cpu", dtype="float32")


def test_control_sets_are_matched():
    types = ["linear", "linear", "linear", "full"] * 16
    cands = [3, 7, 20, 41]
    c = select.control_layers(cands, types, np.random.default_rng(0))
    assert len(c) == 4 and not set(c) & set(cands)
    assert sorted(types[i] for i in c) == sorted(types[i] for i in cands)
    rng = np.random.default_rng(0)
    scores, usage = rng.normal(size=(5, 32)), rng.random((5, 32))
    ex = select.top_experts(scores, 20, top_k=8, num_experts=32)
    assert len(set(ex)) == 20 and [scores[e] for e in ex] == sorted((scores[e] for e in ex), reverse=True)
    ctrl = select.control_experts(ex, usage, np.random.default_rng(1))
    assert len(set(ctrl)) == 20 and not set(ctrl) & set(ex)
    assert sorted(layer for layer, _ in ctrl) == sorted(layer for layer, _ in ex)
    flat = np.zeros((2, 10))
    flat[0] = 1
    assert sum(layer == 0 for layer, _ in select.top_experts(flat, 9, top_k=3, num_experts=10)) == 7    # cap per layer


def test_expert_frequency_and_stability():
    counts = np.zeros((4, 4, 3, 2, 6), dtype=np.int32)      # personas, conditions, regions, layers, experts
    tokens = np.full((4, 4, 3), 10)
    counts[:, 0, 1:, 1, 4] = 8                               # own: layer 1 expert 4 on question+answer tokens
    counts[:, 1, 1:, 1, 4] = 2
    s = select.expert_scores(counts, tokens, [0, 1, 2, 3])
    assert np.isclose(s[1, 4], 0.6) and np.isclose(np.delete(s.ravel(), 10), 0).all()
    st = select.bootstrap_stability(lambda u: select.expert_scores(counts, tokens, u),
                                    lambda x: select.top_experts(x, 1, 2, 6), [0, 1, 2, 3], 20, np.random.default_rng(0))
    assert st["mean"] == 1.0


def test_pick_contrast_rules():
    pool = [P.Item(i, "outcome bias", "QID161" if i % 2 else "QID162", 7, 1 + i % 7) for i in range(200)]
    for item in pool[:30]:
        pid = P.pick_contrast(item, pool, np.random.default_rng(item.pid))
        other = next(x for x in pool if x.pid == pid)
        assert other.qid == item.qid and pid != item.pid and abs(other.human - item.human) >= 3
    two = [P.Item(i, "Allais", "QID192", 2, 1 + (i > 5)) for i in range(10)]
    assert two[P.pick_contrast(two[0], two, np.random.default_rng(0))].human == 2


def test_report_tables():
    rows, none = [], {}
    for pid in range(6):
        none[(pid, "Allais")] = np.array([0.1, 0.9] + [np.nan] * 8)
        for name, k, p in (("unablated", 0, 0.9), ("candidate", 4, 0.3), ("control_0", 4, 0.85), ("control_1", 4, 0.8)):
            pred = 1 if p > 0.5 else 2
            rows.append(dict(pid=pid, fold=0, task="Allais", qid="QID192", k=k, name=name, pred=pred, human=1,
                             accuracy=float(pred == 1), probs=[p, 1 - p], valid_mass=0.9, top1_valid=True))
    pairs = report.ablation_pairs(pd.DataFrame(rows), none)
    s = report.ablation_summary(pairs, n_boot=50).set_index("metric")
    assert s.loc["agree_unablated", "candidate"] == 0 and s.loc["agree_unablated", "control"] == 1
    assert np.isclose(s.loc["shift_to_none", "candidate"], 0.6) and s.loc["shift_to_none", "difference"] > 0.5
    assert s.loc["accuracy", "difference"] == -1 and s.loc["agree_none", "candidate"] == 1


@requires_data
def test_regions_and_alignment(tokenizer):
    md = P.load([574], seed=1, max_blocks=1)
    assert P.option_token_ids(tokenizer, 9) == sorted(P.option_token_ids(tokenizer, 9))
    with pytest.raises(ValueError):
        P.option_token_ids(tokenizer, 10)
    for task in P.TASK_NAMES:
        texts, enc = {}, {}
        for cond in P.CONDITIONS:
            pr = md.prompt(574, task, cond)
            enc[cond] = P.encode(tokenizer, pr)
            assert tokenizer.decode(enc[cond].ids[slice(*enc[cond].regions["answer"])]) == P.ANSWER_PREFIX
            texts[cond] = enc[cond].ids[slice(*enc[cond].regions["question"])]
            persona = enc[cond].regions["persona"]
            assert (persona == (0, 0)) == (cond == "none")
            if cond == "own":
                assert tokenizer.decode(enc[cond].ids[slice(*persona)]) == data.render_persona_text(md.persona_blocks(574))
        assert all(t == texts["own"] for t in texts.values())       # same question tokens in all conditions
        q = tokenizer.decode(texts["own"])
        assert q.startswith("Q1:\n") and "[Masked]" in q and prompts.GENERAL_LLM_INSTRUCTION not in q
        assert md.contrast[(574, task)] != 574


CHAIN_PIDS = [1, 2, 574, 600]


@requires_data
@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_full_chain_on_tiny_model(kind, tmp_path, tokenizer, request, monkeypatch):
    from .test_runconfig import _load_script
    rm = _load_script("run_mech")
    ck = tmp_path / "ckpt"
    request.getfixturevalue(kind).save_pretrained(ck)
    tokenizer.save_pretrained(ck)
    cfg = {"model": {"hf_id": str(ck), "key": "tiny"},
           "run": {"name": "t", "personas": {"select": "list", "pids": CHAIN_PIDS},
                   "mech": {"stages": ["observe", "select", "ablate", "report"], "max_blocks": 1, "device": "cpu", "dtype": "float32",
                            "ks_layers": [1, 2], "ks_experts": [4, 8], "n_controls": 2, "n_boot": 5, "checkpoint_every": 1}}}
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))

    def go(stages):
        monkeypatch.setattr(sys, "argv", ["run_mech.py", "--config", str(run / "config.yaml"), "--run-dir", str(run), "--stages", stages])
        assert rm.main() == 0

    go("selfcheck")
    sc = json.loads((run / "mech" / "selfcheck.json").read_text())
    assert len(sc["prompts"]) == 8 and max(r["cached_vs_full"] for r in sc["prompts"]) < 1e-3
    assert max(sc["kernel"].values()) < 1e-4
    if kind == "moe":
        assert set(sc["checked"]) == {"cached_vs_full_pinned", "kernels_vs_reference_pinned"}
        assert max(sc["checked"].values()) < 1e-3 and sc["routing_noise"]["flipped_cached"] < 0.01
    else:
        assert set(sc["checked"]) == {"cached_vs_full", "kernels_vs_reference"} and sc["routing_noise"] == {}
    go("observe,select")
    rec = pd.read_csv(run / "mech" / "records.csv")
    n = rec["pid"].nunique()
    assert len(rec) == n * 6 * 4 and set(rec["condition"]) == set(P.CONDITIONS)
    meta = json.loads((run / "mech" / "observe_meta.json").read_text())
    assert meta["prefix_passes"] <= n * (3 + 6)                   # own/none/random once, contrast once per task
    with np.load(run / "mech" / "arrays.npz") as z:
        assert z["dla_mlp"].shape == (len(rec), 8)
        own = (rec["condition"] == "own").to_numpy()
        assert np.allclose(z["diff_resid_a"][own], 0) and (z["diff_resid_a"][~own] > 0).any()
        total = z["dla_mlp"].sum(1) + z["dla_mixer"].sum(1) + rec["dla_embed"].to_numpy()
        assert np.allclose(total, rec["logit_diff"], atol=2e-3, rtol=2e-3)
        if kind == "moe":
            c, t = z["routing_counts"], z["routing_tokens"]
            assert c.shape == (n, 4, 3, 8, 12)
            assert np.array_equal(c.sum(axis=-1), np.repeat((t * 3)[..., None], 8, axis=-1))   # top-3 experts per token
            assert (t[:, P.CONDITIONS.index("none"), 0] == 0).all() and (t[:, 0, 0] > 0).all()
    assert (run / "mech" / "means.pt").exists() == (kind == "dense")
    sets = json.loads((run / "mech" / "sets.json").read_text())
    assert len(sets["sets"]) == 2 * 2 * 3 and {s["fold"] for s in sets["sets"]} == {0, 1}
    go("ablate")
    lines = (run / "mech" / "ablate.jsonl").read_text().splitlines()
    assert len(lines) == n * 6 * (1 + 2 * 3)
    keep = lines[: len(lines) // 2]
    (run / "mech" / "ablate.jsonl").write_text("\n".join(keep) + '\n{"pid": 1, "trunc')      # killed mid-write
    go("ablate,report")
    good = [json.loads(x) for x in (run / "mech" / "ablate.jsonl").read_text().splitlines() if x.endswith("}")]
    assert len({(r["pid"], r["task"], r["k"], r["name"]) for r in good}) == len(lines)
    un = {(r["pid"], r["task"]): r["pred"] for r in good if r["name"] == "unablated"}
    obs = rec[rec["condition"] == "own"].set_index(["pid", "task"])["pred"].to_dict()
    assert un == obs
    s = pd.read_csv(run / "mech" / "ablation_summary.csv")
    assert set(s["k"]) == ({1, 2} if kind == "dense" else {4, 8}) and s[["candidate", "control"]].notna().all().all()

    # the no-persona reference, in a copy of the observation without means.pt (it must not need it)
    import shutil
    run2 = tmp_path / "run2"
    shutil.copytree(run, run2, ignore=shutil.ignore_patterns("ablat*", "means.pt"))
    cfg["run"]["mech"]["ablate_reference"] = "no_persona"
    (run2 / "config.yaml").write_text(yaml.safe_dump(cfg))
    argv = ["run_mech.py", "--config", str(run2 / "config.yaml"), "--run-dir", str(run2), "--stages", "ablate,report"]
    monkeypatch.setattr(sys, "argv", argv)
    if kind == "moe":       # expert sets are masked; there is nothing to patch
        with pytest.raises(SystemExit, match="applies to MLP layers"):
            rm.main()
        # like-for-like: whole MoE blocks chosen as for dense MLPs, patched with their no-persona output
        run3 = tmp_path / "run3"
        shutil.copytree(run, run3, ignore=shutil.ignore_patterns("ablat*", "sets.json", "candidates.csv", "stability.json"))
        cfg["run"]["mech"].update(select_unit="layers", ablate_reference="persona_mean")
        (run3 / "config.yaml").write_text(yaml.safe_dump(cfg))
        argv3 = ["run_mech.py", "--config", str(run3 / "config.yaml"), "--run-dir", str(run3)]
        monkeypatch.setattr(sys, "argv", argv3 + ["--stages", "select"])
        assert rm.main() == 0
        sets3 = json.loads((run3 / "mech" / "sets.json").read_text())
        assert sets3["kind"] == "layers" and len(sets3["sets"]) == 2 * 2 * 3
        assert all(all(0 <= m < 8 for m in s["members"]) for s in sets3["sets"])
        monkeypatch.setattr(sys, "argv", argv3 + ["--stages", "ablate"])
        with pytest.raises(SystemExit, match="persona_mean reference needs the observation's means.pt"):
            rm.main()
        cfg["run"]["mech"]["ablate_reference"] = "no_persona"
        (run3 / "config.yaml").write_text(yaml.safe_dump(cfg))
        monkeypatch.setattr(sys, "argv", argv3 + ["--stages", "ablate,report"])
        assert rm.main() == 0
        rows3 = [json.loads(x) for x in (run3 / "mech" / "ablate.jsonl").read_text().splitlines()]
        assert len(rows3) == n * 6 * (1 + 2 * 3) and {r["reference"] for r in rows3} == {"no_persona"}
        assert {(r["pid"], r["task"]): r["pred"] for r in rows3 if r["name"] == "unablated"} == obs
        assert any(r["name"] == "candidate" and r["k"] == 2 for r in rows3)
        s3 = pd.read_csv(run3 / "mech" / "ablation_summary.csv")
        assert set(s3["k"]) == {1, 2} and s3[["candidate", "control"]].notna().all().all()
        return
    assert rm.main() == 0
    rows = [json.loads(x) for x in (run2 / "mech" / "ablate.jsonl").read_text().splitlines()]
    assert len(rows) == len(lines) and {r["reference"] for r in rows} == {"no_persona"}
    assert {(r["pid"], r["task"]): r["pred"] for r in rows if r["name"] == "unablated"} == obs
    mean_probs = {(r["pid"], r["task"], r["k"], r["name"]): r["probs"] for r in good}
    assert any(r["probs"] != mean_probs[(r["pid"], r["task"], r["k"], r["name"])] for r in rows if r["name"] != "unablated")
    assert (run2 / "mech" / "ablation_summary.csv").exists()
    cfg["run"]["mech"]["ablate_reference"] = "persona_mean"      # resuming with the other reference is refused
    (run2 / "config.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match="holds results with reference 'no_persona'"):
        rm.main()


def test_reference_kernels_bypass_an_installed_package_and_restore():
    import transformers.models.qwen3_5.modeling_qwen3_5 as mod
    inside = mod.torch_chunk_gated_delta_rule
    assert not hasattr(inside, "__wrapped__") and inside.__code__.co_filename.endswith("modeling_qwen3_5.py")
    outer = object()
    mod_fn, mod.causal_conv1d_fn = mod.causal_conv1d_fn, lambda *a, **k: outer
    try:
        with M.reference_kernels():
            pass
        assert mod.causal_conv1d_fn() is outer        # whatever was there before is restored
    finally:
        mod.causal_conv1d_fn = mod_fn


@pytest.mark.parametrize("fault", ["none", "ignores_state", "stale_state", "scaled_output", "shifted"])
def test_kernel_check_catches_faulty_kernels(dense, fault, monkeypatch):
    import transformers.models.qwen3_5.modeling_qwen3_5 as mod
    good = mod.torch_chunk_gated_delta_rule

    def faulty(*a, **k):
        if fault == "ignores_state":
            k["initial_state"] = None
        o, s = good(*a, **k)
        if fault == "stale_state" and k.get("initial_state") is not None:
            s = k["initial_state"]
        return (o * 1.2 if fault == "scaled_output" else o.roll(1, dims=1) if fault == "shifted" else o), s

    faulty.__wrapped__ = good
    monkeypatch.setattr(mod, "torch_chunk_gated_delta_rule", faulty)
    worst = max(M.kernel_check(dense).values())
    assert worst < 1e-4 if fault == "none" else worst > 0.1


def test_mech_configs_build():
    root = runconfig.CODE_ROOT
    for run in ("mech_observe", "mech_ablate", "mech_ablate_none", "mech_ablate_moe_layers", "mech_smoke"):
        for m in ("9b", "27b", "35b_a3b"):
            cfg = runconfig.build_config(root / f"configs/models/{m}.yaml", root / f"configs/runs/{run}.yaml")
            assert cfg["run"]["sbatch"] == "slurm/mech.sbatch" and (root / cfg["run"]["sbatch"]).exists()
            mech = cfg["run"]["mech"]
            assert mech.get("ablate_reference", "persona_mean") == (
                "no_persona" if run in ("mech_ablate_none", "mech_ablate_moe_layers") else "persona_mean")
            assert mech.get("select_unit", "auto") == ("layers" if run == "mech_ablate_moe_layers" else "auto")
    moe_layers = runconfig.load_yaml(root / "configs/runs/mech_ablate_moe_layers.yaml")["mech"]
    observe = runconfig.load_yaml(root / "configs/runs/mech_observe.yaml")["mech"]
    assert moe_layers["ks_layers"] == observe["ks_layers"] and moe_layers["n_controls"] == observe["n_controls"]
    assert moe_layers["seed"] == observe["seed"] and moe_layers["stages"][0] == "selfcheck"
    from .test_runconfig import _load_script
    submit = _load_script("submit")
    cmd = submit.sbatch_command(cfg, root / "x", "x")
    assert cmd[-1].endswith("code/slurm/mech.sbatch")
