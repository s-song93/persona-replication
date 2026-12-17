import json
import re

import numpy as np
import pandas as pd
import pytest

from twin import data, perturb, prompts, robust, runconfig, score
from twin.irrelevant_bank import bank

from .conftest import requires_data

ALL = list(perturb.PERTURBATIONS)


@pytest.fixture(scope="module")
def blocks(persona_row):
    return data.parse_blocks(persona_row["wave1_3_persona_json"])


@pytest.fixture(scope="module")
def pid(persona_row):
    return int(persona_row["pid"])


def _answers(blocks):
    return [(q["QuestionID"], json.dumps(q.get("Answers"), sort_keys=True)) for q in data.iter_questions(blocks, False)]


def _qids(blocks):
    return [q["QuestionID"] for q in data.iter_questions(blocks, True)]


def _position(q, row):
    p = q["Answers"]["SelectedByPosition"]
    return p[row] if q["QuestionType"] == "Matrix" else p


def test_condition_names():
    spec, seed = perturb.parse_condition("remove_30-s2")
    assert spec.kind == "remove" and spec.severity == 0.3 and seed == 2
    assert perturb.parse_condition("full") is None and perturb.parse_condition("bogus_10-s1") is None
    assert len(ALL) == 10


@pytest.mark.parametrize("name", ALL)
def test_deterministic_and_input_untouched(blocks, pid, name):
    before = json.dumps(blocks, sort_keys=True)
    a, ia = perturb.perturb_blocks(blocks, name, 1, pid)
    b, ib = perturb.perturb_blocks(blocks, name, 1, pid)
    assert json.dumps(blocks, sort_keys=True) == before
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) and ia == ib
    c, _ = perturb.perturb_blocks(blocks, name, 2, pid)
    d, _ = perturb.perturb_blocks(blocks, name, 1, pid + 1)
    assert json.dumps(a) != json.dumps(c) and json.dumps(a) != json.dumps(d)
    assert json.dumps(a, sort_keys=True) != before
    assert data.render_persona_text(a) != data.render_persona_text(blocks)


@pytest.mark.parametrize("frac,name", [(0.1, "remove_10"), (0.3, "remove_30"), (0.5, "remove_50")])
def test_remove_drops_exact_item_count(blocks, pid, frac, name):
    n = len(perturb.list_items(blocks))
    out, info = perturb.perturb_blocks(blocks, name, 1, pid)
    assert info["n_selected"] == round(frac * n)
    assert len(perturb.list_items(out)) == n - round(frac * n)


def test_remove_is_nested_and_keeps_answers(blocks, pid):
    def lines(bs):
        out = set()
        for q in data.iter_questions(bs, False):
            if q["QuestionType"] == "Matrix":
                a = q["Answers"]
                out |= {(q["QuestionID"], r, p) for r, p in zip(q["Rows"], a["SelectedByPosition"])}
            else:
                out.add((q["QuestionID"], json.dumps(q["Answers"], sort_keys=True) if q["QuestionType"] != "TE" else "te"))
        return out
    full, r10, r30, r50 = lines(blocks), *(lines(perturb.perturb_blocks(blocks, f"remove_{k}", 1, pid)[0]) for k in (10, 30, 50))
    assert r50 < r30 < r10 < full


def test_random_and_flip_change_matched_cells(blocks, pid):
    n_closed = sum(i.closed for i in perturb.list_items(blocks))
    for k in (10, 30):
        _, ir = perturb.perturb_blocks(blocks, f"random_{k}", 1, pid)
        _, fl = perturb.perturb_blocks(blocks, f"flip_{k}", 1, pid)
        assert ir["n_selected"] == fl["n_selected"] == round(k / 100 * n_closed)
        assert fl["n_changed"] == fl["n_selected"]              # flips always change the answer
        assert 0.3 * ir["n_selected"] < ir["n_changed"] <= ir["n_selected"]   # uniform draw may repeat the original


@pytest.mark.parametrize("name", ["random_30", "flip_30"])
def test_replacements_stay_valid_and_consistent(blocks, pid, name):
    out, info = perturb.perturb_blocks(blocks, name, 1, pid)
    assert _qids(out) == _qids(blocks)
    changed = 0
    items = {(i.block, i.question, i.row): i for i in perturb.list_items(blocks)}
    for (bi, qi, row), it in items.items():
        if not it.closed:
            continue
        q0, q1 = blocks[bi]["Questions"][qi], out[bi]["Questions"][qi]
        a1 = q1["Answers"]
        if it.qtype == "Matrix":
            assert str(a1["SelectedText"][row]) == str(q1["Columns"][a1["SelectedByPosition"][row] - 1])
        elif it.qtype == "MC":
            assert a1["SelectedText"] == q1["Options"][a1["SelectedByPosition"] - 1]
        if _position(q0, row) != _position(q1, row):
            changed += 1
            if name == "flip_30":
                assert it.flippable and _position(q0, row) + _position(q1, row) == len(q0["Columns"]) + 1
    assert changed == info["n_changed"]
    text = [q for q in data.iter_questions(out, False) if q["QuestionType"] == "TE"]
    assert [q["Answers"] for q in text] == [q["Answers"] for q in data.iter_questions(blocks, False) if q["QuestionType"] == "TE"]


def test_severity_nested_for_replacements(blocks, pid):
    for kind in ("random", "flip"):
        a, b, c = blocks, *(perturb.perturb_blocks(blocks, f"{kind}_{k}", 1, pid)[0] for k in (10, 30))
        for it in perturb.list_items(blocks):
            if it.qtype not in ("MC", "Matrix"):
                continue
            p = [_position(x[it.block]["Questions"][it.question], it.row) for x in (a, b, c)]
            assert p[1] == p[0] or p[2] == p[1]      # whatever 10 % changed, 30 % changed the same way


def test_reorder_preserves_content(blocks, pid):
    for name in ("reorder_blocks", "reorder_items"):
        out, _ = perturb.perturb_blocks(blocks, name, 1, pid)
        assert sorted(_answers(out)) == sorted(_answers(blocks)) and _answers(out) != _answers(blocks)
    items, _ = perturb.perturb_blocks(blocks, "reorder_items", 1, pid)
    assert [b["BlockName"] for b in items] == [b["BlockName"] for b in blocks]
    for b0, b1 in zip(blocks, items):   # descriptive text keeps its position
        assert [i for i, q in enumerate(b0["Questions"]) if q["QuestionType"] == "DB"] == \
               [i for i, q in enumerate(b1["Questions"]) if q["QuestionType"] == "DB"]
    bs, _ = perturb.perturb_blocks(blocks, "reorder_blocks", 1, pid)
    for i, b in enumerate(bs):          # an intro-only block is still followed by an answered block
        if all(q["QuestionType"] == "DB" for q in b["Questions"]):
            assert any(q["QuestionType"] != "DB" for q in bs[i + 1]["Questions"])


def test_irrelevant_items_are_added_and_rendered(blocks, pid):
    out, info = perturb.perturb_blocks(blocks, "irrelevant_40", 1, pid)
    added = [q for q in data.iter_questions(out, False) if q["QuestionID"].startswith("SYN")]
    assert len(added) == info["n_changed"] == 40 and len({q["QuestionID"] for q in added}) == 40
    kept = [a for a in _answers(out) if not a[0].startswith("SYN")]
    assert kept == _answers(blocks)
    assert json.dumps(out[0]) == json.dumps(blocks[0])           # demographics block untouched
    text = data.render_persona_text(out)
    for q in added:
        assert q["QuestionText"] in text
        assert f"Answer: {q['Answers']['SelectedByPosition']} - {q['Answers']['SelectedText']}" in text


STOP = ("risk", "danger", "die", "dead", "death", "kill", "diseas", "vaccin", "flu", "virus", "medic", "surg", "doctor",
        "hospital", "health", "pain", "engineer", "lawyer", "occupation", "job", "work", "car", "cars", "vehicle", "seatbelt",
        "fire", "coffee", "jacket", "calculator", "price", "buy", "purchas", "pay", "dollar", "cost", "save", "saving", "sale",
        "store", "grocer", "product", "money", "income", "lotter", "gambl", "win", "lose", "chance", "probab", "percent",
        "random", "marble", "tray", "dice", "card", "cards", "deck", "red", "green", "game", "food", "eat", "drink", "beer",
        "alcohol", "milk", "meat", "bicycle", "bike", "pesticid", "chemical", "nuclear", "policy", "tax", "government",
        "politic", "vote", "immigra", "climate", "energy", "africa", "country", "countries", "nation", "redwood", "tree",
        "trees", "tall", "height", "movie", "ticket", "theater", "feminis", "bank", "teller", "philosoph", "discriminat")


def test_bank_is_clean():
    items = bank()
    assert len(items) == 40 and len({q["QuestionText"] for q in items}) == 40
    for q in items:
        assert 3 <= len(q["Options"]) <= 5 and len(set(q["Options"])) == len(q["Options"])
        words = re.findall(r"[a-z]+", (q["QuestionText"] + " " + " ".join(q["Options"])).lower())
        hits = [w for w in words if w in STOP or any(w.startswith(s) for s in STOP if len(s) >= 5)]
        assert not hits, (q["QuestionText"], hits)


@requires_data
def test_all_perturbations_on_many_personas():
    n = 0
    for row in data.iter_wave_split(["pid", "wave1_3_persona_json", "wave4_Q_wave1_3_A"]):
        if int(row["pid"]) % 25 and int(row["pid"]) not in (574,):
            continue
        blocks = data.parse_blocks(row["wave1_3_persona_json"])
        holdout = data.parse_blocks(row["wave4_Q_wave1_3_A"])
        base = prompts.build_prompt(blocks, holdout)
        tail = base.user.split(prompts.COMBINED_PROMPT_SEPARATOR, 1)[1]
        n_closed = sum(i.closed for i in perturb.list_items(blocks))
        for name in ALL:
            out, info = perturb.perturb_blocks(blocks, name, 1, int(row["pid"]))
            p = prompts.build_prompt(out, holdout)
            assert p.user.split(prompts.COMBINED_PROMPT_SEPARATOR, 1)[1] == tail     # holdout part identical
            assert p.system == base.system and p.question_ids == base.question_ids
            if name.startswith("flip"):
                assert info["n_selected"] == round(perturb.PERTURBATIONS[name].severity * n_closed)
        n += 1
    assert n > 50


@requires_data
def test_samples_and_configs():
    pids = {int(r["pid"]) for r in data.iter_wave_split(["pid"])}
    s300 = runconfig.select_pids({"select": "file", "path": "configs/samples/robust300.txt"}, pids)
    s100 = runconfig.select_pids({"select": "file", "path": "configs/samples/robust100.txt"}, pids)
    s150 = runconfig.select_pids({"select": "file", "path": "configs/samples/mech150.txt"}, pids)
    assert (len(s300), len(s100), len(s150)) == (300, 100, 150) and set(s100) < set(s300) and set(s150) < set(s300)
    with pytest.raises(ValueError):
        runconfig.select_pids({"select": "file", "path": "configs/samples/robust300.txt"}, [1, 2, 3])


def test_robust_run_configs():
    root = runconfig.CODE_ROOT
    cfg = runconfig.build_config(root / "configs/models/27b.yaml", root / "configs/runs/robust.yaml")
    assert len(cfg["run"]["conditions"]) == 21 and cfg["run"]["conditions"][0] == "full"
    assert "remove_10-s2" in cfg["run"]["conditions"]
    cfg = runconfig.build_config(root / "configs/models/122b_a10b.yaml", root / "configs/runs/robust_122b.yaml")
    assert len(cfg["run"]["conditions"]) == 11
    with pytest.raises(ValueError):
        runconfig.expand_conditions(["remove_99"], [1])
    with pytest.raises(ValueError):
        runconfig.expand_conditions(["full", "full"], [1])


@requires_data
def test_run_predict_builds_perturbed_jobs(persona_row):
    from .test_runconfig import _load_script
    rp = _load_script("run_predict")
    pid = int(persona_row["pid"])
    dec = runconfig.resolve_decoding("nonthinking")
    full = next(rp.persona_jobs([pid], "full", dec, None, False))
    pert = next(rp.persona_jobs([pid], "remove_30-s1", dec, None, False))
    assert pert.id == f"nonthinking/remove_30-s1/{pid}" and pert.meta["condition"] == "remove_30-s1"
    assert pert.meta["perturb"]["kind"] == "remove" and "perturb" not in full.meta
    assert pert.meta["prompt_chars"] < full.meta["prompt_chars"] and pert.meta["question_ids"] == full.meta["question_ids"]
    json.dumps(pert.record_meta())


@requires_data
def test_robust_analysis_on_synthetic_predictions(truth_frames):
    w13, w4 = truth_frames
    pids = w13.index[:40]
    base = w4.reindex(pids)                       # stand-in baseline: the retest answers
    noisy = base.copy()
    cols = [c for c in base.columns if c.startswith("QID9_")]
    noisy[cols] = 3 - noisy[cols]                 # flip every pricing answer (codes 1/2)
    long, tasks = robust.long_table({"full": base, "flip_30-s1": noisy, "flip_30-s2": noisy, "remove_10-s1": base},
                                    base, w13, w4, "m", "thinking")
    s = robust.summarize(long).set_index("perturbation")
    assert np.isclose(s.loc["full", "consistency"], 1) and np.isclose(s.loc["remove_10", "consistency_drop"], 0)
    assert s.loc["flip_30", "consistency_drop"] > 0.04 and s.loc["flip_30", "n_personas"] == 40
    assert np.isclose(s.loc["remove_10", "d_accuracy"], 0) and s.loc["flip_30", "severity"] == 0.3
    t = tasks.set_index(["condition", "task"])["consistency"]
    assert np.isclose(t[("flip_30-s1", "pricing")], 0) and np.isclose(t[("flip_30-s1", "Allais")], 1)
    assert pd.Series(long.loc[long["perturbation"] == "flip_30", "seed"]).nunique() == 2


@requires_data
def test_robust_analysis_uses_both_unperturbed_runs(truth_frames):
    w13, w4 = truth_frames
    pids = w13.index[:40]
    phase3 = w4.reindex(pids)
    repeat = phase3.copy()
    cols = [c for c in phase3.columns if c.startswith("QID9_")]
    repeat[cols] = 3 - repeat[cols]                # the repeat disagrees on every pricing answer
    preds = {"full": repeat, "remove_10-s1": phase3}
    sc = score.Scorer(w13)
    masks = [w13, w4]
    a1, a2 = (sc.score(p, masks=masks).respondent.reindex(pids) for p in (phase3, repeat))
    floor = sc.consistency(repeat, phase3, masks=masks).respondent.reindex(pids)
    long, tasks = robust.long_table(preds, phase3, w13, w4, "m", "thinking")
    lt = long.set_index(["condition", "pid"])
    full, pert = lt.loc["full"].reindex(pids), lt.loc["remove_10-s1"].reindex(pids)
    assert np.allclose(full["d_accuracy"], a2 - a1) and np.allclose(full["consistency"], floor)
    assert np.allclose(full["consistency_drop"], 0)
    assert np.allclose(pert["d_accuracy"], a1 - (a1 + a2) / 2)
    assert np.allclose(pert["consistency"], (1 + floor) / 2)
    assert np.allclose(pert["consistency_drop"], floor - (1 + floor) / 2)
    t = tasks.set_index(["condition", "task"])["consistency"]
    assert np.isclose(t[("remove_10-s1", "pricing")], 0.5) and np.isclose(t[("full", "pricing")], 0)
    one, _ = robust.long_table(preds, phase3, w13, w4, "m", "thinking", two_reference=False)
    one = one.set_index(["condition", "pid"]).loc["remove_10-s1"].reindex(pids)
    assert np.allclose(one["d_accuracy"], 0) and np.allclose(one["consistency"], 1)
    assert np.allclose(one["consistency_drop"], floor - 1)
    s = robust.summarize(long).set_index("perturbation")
    assert np.isnan(s.loc["full", "consistency_drop_p"])          # zero by definition, not tested


def test_holm():
    adj = robust.holm([0.01, np.nan, 0.04, 0.03])
    assert np.isnan(adj[1]) and np.allclose(adj[[0, 2, 3]], [0.03, 0.06, 0.06])
    assert np.allclose(robust.holm([0.5, 0.9]), [1.0, 1.0])


def _synthetic_long():
    rng = np.random.default_rng(0)
    rows = []
    for model, slope in (("a", 0.002), ("b", 0.004), ("c", 0.0)):
        pids = range(30) if model != "c" else range(10)
        for pid in pids:
            base = rng.normal(0, 0.001)
            rows.append(dict(model=model, decoding="thinking", condition="full", perturbation="full", kind="full",
                             severity=0.0, seed=0, pid=pid, accuracy=0.7, d_accuracy=0.0, consistency=0.8,
                             consistency_drop=0.0))
            for sev in (0.1, 0.3, 0.5):
                for seed in (1, 2):
                    drop = slope * sev * 10 + base + (0.0005 if seed == 1 else -0.0005)
                    rows.append(dict(model=model, decoding="thinking", condition=f"remove_{int(sev * 100)}-s{seed}",
                                     perturbation=f"remove_{int(sev * 100)}", kind="remove", severity=sev, seed=seed,
                                     pid=pid, accuracy=0.7, d_accuracy=-drop, consistency=0.8 - drop,
                                     consistency_drop=drop))
    return pd.DataFrame(rows)


def test_pooled_summary_and_dose_slopes():
    long = _synthetic_long()
    pooled = robust.pooled_summary(long, ["a", "b"]).set_index("perturbation")
    assert (pooled["model"] == "pooled:a+b").all() and pooled.loc["remove_30", "n_personas"] == 30
    per = long[long["model"].isin(["a", "b"]) & (long["perturbation"] == "remove_30")]
    assert np.isclose(pooled.loc["remove_30", "consistency_drop"], per["consistency_drop"].mean())
    assert np.isclose(pooled.loc["remove_30", "consistency_drop"], (0.006 + 0.012) / 2, atol=0.001)
    both = robust.pooled_summary(long, ["a", "c"])            # c has only personas 0-9
    assert (both["n_personas"] == 10).all()
    with pytest.raises(ValueError):
        robust.pooled_summary(long, ["a", "zzz"])
    s = robust.summarize(long).set_index(["model", "perturbation"])
    assert s.loc[("a", "remove_30"), "consistency_drop_p"] < 1e-6 and s.loc[("c", "remove_30"), "consistency_drop_p"] > 0.01
    dose = robust.dose_slopes(long, ["a", "b"]).set_index(["model", "value"])
    assert np.isclose(dose.loc[("a", "consistency_drop"), "slope_mean"], 0.002)
    assert np.isclose(dose.loc[("b", "consistency_drop"), "slope_mean"], 0.004)
    assert np.isclose(dose.loc[("pooled:a+b", "consistency_drop"), "slope_mean"], 0.003)
    assert np.isclose(dose.loc[("a", "d_accuracy"), "slope_mean"], -0.002)
    s = robust.add_holm(pd.concat([robust.summarize(long), robust.pooled_summary(long, ["a", "b"])],
                                  ignore_index=True))
    tested = (s["kind"] != "full") & ~s["model"].str.startswith("pooled:")
    assert s.loc[tested, "consistency_drop_holm"].notna().all() and s.loc[~tested, "consistency_drop_holm"].isna().all()
