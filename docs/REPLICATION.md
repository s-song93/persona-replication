# Replicating the persona experiments on Bouchet

This guide is for people with an account on Bouchet, Yale's HPC cluster. It takes you from cloning the repo to the numbers
in the report: setup, downloads, the three experiments and the analysis. Reference results are in [RESULTS.md](RESULTS.md),
and the reasons behind the setup are in [DESIGN.md](DESIGN.md).

**The question.** When a language model is given a long description of a person (a *persona*), does it predict that
person's answers, or only those of a generic respondent?

| Experiment | What it does | Models |
|---|---|---|
| 1. Accuracy | Predicts held-out survey answers for 2,058 people with the full persona, demographics only, and no persona | 9B, 27B, 35B-A3B, 122B-A10B |
| 2. Robustness | Repeats the predictions after ten edits to the persona | same four |
| 3. Mechanism | Reads and changes the model's internal activations | 27B, 35B-A3B |

All models are Qwen3.5 checkpoints used as released. Nothing is trained.

**Contents:** [1 Before you start](#1-before-you-start) · [2 Get the code](#2-get-the-code) ·
[3 Environment](#3-set-up-the-environment) · [4 Data and models](#4-download-the-data-and-models) ·
[5 Test the setup](#5-test-the-setup) · [6 Run](#6-run-the-experiments) · [7 Analyze](#7-compute-the-results) ·
[8 Compare](#8-compare-with-the-reference-results) · [9 Troubleshooting](#9-troubleshooting)

---

## 1. Before you start

### What you need

- **A Bouchet account**, and the Yale VPN if you are off campus.
- **About 500 GB of free scratch space.** The four models take about 370 GiB. Scratch quota is shared by your whole group,
  so check it with `getquota`.

### Compute

| Model | Partition and GPUs per job | Experiment 1 | Experiment 2 |
|---|---|---|---|
| Qwen3.5-9B (dense) | `gpu_h100`, 1 × H100 | 1 job, 12.7 h | 2 jobs, 10.8 h each |
| Qwen3.5-27B (dense) | `gpu_h200`, 1 × H200 | 2 jobs, 11.5 h each | 3 jobs, 13.5 h each |
| Qwen3.5-35B-A3B (MoE) | `gpu_h200`, 1 × H200 | 1 job, 8.6 h | 1 job, 12.6 h |
| Qwen3.5-122B-A10B (MoE) | `gpu_h200`, 4 × H200 | 1 job, 7.2 h | 1 job, 1.9 h |

Experiment 3 consists of six jobs on one H200 each, of about 0.5 to 1.6 hours. In total, the main runs used about 128 H200
and 34 H100 GPU-hours. Times do not include waiting in the queue, which can be long for 122B-A10B.

**Less time or GPU budget?** Use [the small version](#a-small-version) in step 6: one model, one H100.

### Bouchet rules that matter here

Limits as listed in the [Bouchet documentation](https://docs.ycrc.yale.edu/clusters/bouchet/) in December 2026:

| Rule | What it means for you |
|---|---|
| No computation on login nodes | Use the login node only for `git` and for submitting jobs. Do setup, tests and analysis on a `devel` node |
| Scratch files older than 30 days are deleted | Finish within 30 days of the download, and [copy your results](#75-save-your-results) to project space |
| `gpu_h200`: at most 6 running jobs and 16 GPUs per person | You can submit more. The rest wait in the queue |
| `gpu_devel`: one submitted job per person, 6 hours | Run the smoke tests one after the other |
| `devel`: 4 CPUs, 60 GB, 6 hours | Enough for every step in this guide that needs no GPU |
| GPU partitions: 2 days per job | Every run fits. A run that is cut off can be resumed |

### Two kinds of shell

Each step below says where to run it.

**Login node:** where you land after connecting. **Compute node:** what you get after this command:

```bash
salloc -p devel --cpus-per-task=4 --mem=20G --time=04:00:00
```

After step 3 is done, start every new shell of either kind with:

```bash
module load miniconda
conda activate "$TWIN_CONDA_ENV"
cd ~/persona-replication
```

---

## 2. Get the code

*Login node*

```bash
git clone https://github.com/s-song93/persona-replication.git ~/persona-replication
cd ~/persona-replication
git checkout v1.0
```

`v1.0` is the released version. Git will say that you are in a "detached HEAD" state. That is expected.

**Keep the repo folder clean.** `submit.py` refuses to run when the folder contains changed or new files, so that every
run can be traced to a commit. Save your own files elsewhere. All commands below write to scratch.

---

## 3. Set up the environment

*Compute node*

Find your scratch folder first:

```bash
mydirectories
```

Use your **personal** folder inside your group's scratch space. It normally looks like
`/nfs/roberts/scratch/pi_<PI's NetID>/<your NetID>`. Then run:

```bash
bash ~/persona-replication/scripts/setup_env.sh /path/to/your/scratch/folder    # change this path
source ~/.bashrc
```

The script:
- creates one folder, `persona/`, in your scratch folder for models, data and results, and touches nothing else there;
- builds the conda environment `~/.conda/envs/twin` with the exact versions of the original runs (vLLM 0.34.0,
  PyTorch 2.14.0, Transformers 5.22.2, flash-linear-attention 0.6.0), and stops if they differ;
- adds these variables to your `~/.bashrc`:

| Variable | Points to |
|---|---|
| `TWIN_REPO` | the cloned repo |
| `TWIN_DATA_DIR` | the dataset |
| `TWIN_RESULTS_DIR` | runs and results |
| `TWIN_HF_HOME` | the downloaded models |
| `TWIN_CONDA_ENV` | the conda environment |

It ends with `env ready at ...`. Running it again is safe.

- **If you cannot write to `~/.conda`**, or your home folder (125 GiB) is nearly full, add a second argument: the full path
  of a new folder in your project space where the environment should be built.
- **If you belong to several Slurm accounts**, choose one for all jobs by adding
  `export SBATCH_ACCOUNT=<account>` to your `~/.bashrc`.
- **Do not install `causal-conv1d`**, even if a warning suggests it. The original runs did not have it, and it changes the
  numerics of Experiment 3.

---

## 4. Download the data and models

*Login node.* The download itself runs as a job on the `day` partition:

```bash
cd ~/persona-replication
sbatch slurm/download.sbatch
```

This can take several hours. When it has finished, check the log:

```bash
tail -n 15 twin-download-*.out
```

You should see `ok:` for each model and `dataset checksums OK`. If a model failed, submit the job again; finished downloads
are skipped.

To fetch only some models, name them: `MODELS="Qwen/Qwen3.5-9B" sbatch slurm/download.sbatch`. Each model is downloaded at the
exact version used for the report, which is the `revision` in its file in `configs/models/`.

The dataset is [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) (CC BY 4.0). It includes the
answers its authors collected from GPT-4.1-mini, which the report uses as a baseline. You do not need access to that model.

---

## 5. Test the setup

### Unit tests

*Compute node*

```bash
python -m pytest -q -k "not full_chain"
```

They check, among other things, that the persona text matches the dataset's for all 2,058 people, and that the scorer gives
the published scores (0.817 for people asked again, 0.717 for GPT-4.1-mini, about 0.592 for random answers). If the dataset
is not found, those tests are **skipped rather than failed**, so check that the summary does not say
`Twin-2K-500 data not found`.

### Smoke tests

*Login node.* Two short jobs on `gpu_devel` with 9B. The first tests the prediction pipeline on two people:

```bash
python scripts/submit.py --model configs/models/9b.yaml --run configs/runs/smoke.yaml --fallback devel --name smoke_9b
```

When it has finished, read its report on a *compute node*. Every group should show `ok 2 (100.0%)`:

```bash
python scripts/run_report.py $TWIN_RESULTS_DIR/runs/smoke_9b
```

The second tests the mechanism pipeline on four people. Submit it on the *login node* after the first has finished:

```bash
python scripts/submit.py --model configs/models/9b.yaml --run configs/runs/mech_smoke.yaml --fallback devel --name mech_smoke_9b
```

Its log, `$TWIN_RESULTS_DIR/runs/mech_smoke_9b/slurm-<job id>.out`, should end with `run_mech exit code 0`.

Before the long 122B-A10B runs, also check that the model loads on four GPUs:

```bash
python scripts/submit.py --model configs/models/122b_a10b.yaml --run configs/runs/smoke.yaml --set model.slurm.time=03:00:00 --name smoke_122b
```

---

## 6. Run the experiments

*Login node for this whole step*

`submit.py` combines a model file and a run file, saves a copy of the code and settings in `$TWIN_RESULTS_DIR/runs/<name>/`,
and submits the job. Step 7 uses the `--name` values below, so keep them.

**Follow your jobs:**

```bash
squeue --me
```

```bash
tail -f $TWIN_RESULTS_DIR/runs/predict_9b/slurm-*.out
```

**Useful options of `submit.py`:**

| Option | Effect |
|---|---|
| `--resume <name>` | Continues a run that was cut off. Finished answers are kept |
| `--set model.slurm.time=1-00:00:00` | Shorter time limit (the default is 47 hours), which can help a job start sooner |
| `--sbatch-arg=--exclude=<node>` | Avoids a node with a broken GPU |
| `--dry-run` | Prepares the run folder and prints the Slurm command without submitting. Delete the folder before the real run |

### Experiment 1: accuracy

```bash
python scripts/submit.py --model configs/models/9b.yaml        --run configs/runs/predict.yaml --name predict_9b
python scripts/submit.py --model configs/models/27b.yaml       --run configs/runs/predict.yaml --name predict_27b --array 2
python scripts/submit.py --model configs/models/35b_a3b.yaml   --run configs/runs/predict.yaml --name predict_35b_a3b
python scripts/submit.py --model configs/models/122b_a10b.yaml --run configs/runs/predict.yaml --name predict_122b_a10b
```

Each run sends 3 × 2,058 prompts. `--array 2` splits the people over two jobs.

### Experiment 2: robustness

```bash
python scripts/submit.py --model configs/models/9b.yaml        --run configs/runs/robust.yaml      --name robust_9b --array 2
python scripts/submit.py --model configs/models/27b.yaml       --run configs/runs/robust.yaml      --name robust_27b --array 3
python scripts/submit.py --model configs/models/35b_a3b.yaml   --run configs/runs/robust.yaml      --name robust_35b_a3b
python scripts/submit.py --model configs/models/122b_a10b.yaml --run configs/runs/robust_122b.yaml --name robust_122b_a10b
```

You do not have to wait for Experiment 1 before submitting these, but the analysis needs both.

These runs use 300 people, ten edits and two random seeds (122B-A10B: 100 people and one seed). Each also repeats the
unedited prompt, which measures how much two identical runs differ. The people are fixed lists in `configs/samples/`. In the
code, the edit called "reverse" in the report is `flip`, and "randomize" is `random`.

### Experiment 3: mechanism

First observe both models and select the candidate layers and experts:

```bash
python scripts/submit.py --model configs/models/27b.yaml     --run configs/runs/mech_observe.yaml --name observe_27b
python scripts/submit.py --model configs/models/35b_a3b.yaml --run configs/runs/mech_observe.yaml --name observe_35b_a3b
```

**Wait until both have finished**, because the next jobs read their output. Then run the four interventions:

```bash
# 27B: layer outputs set to their average over other people's personas
python scripts/submit.py --model configs/models/27b.yaml --run configs/runs/mech_ablate.yaml \
  --set run.mech.observe_run=observe_27b --name ablate_mean_27b
# 27B: layer outputs replaced with their no-persona values
python scripts/submit.py --model configs/models/27b.yaml --run configs/runs/mech_ablate_none.yaml \
  --set run.mech.observe_run=observe_27b --name ablate_patch_27b
# 35B-A3B: selected experts switched off
python scripts/submit.py --model configs/models/35b_a3b.yaml --run configs/runs/mech_ablate.yaml \
  --set run.mech.observe_run=observe_35b_a3b --name ablate_experts_35b_a3b
# 35B-A3B: whole MoE blocks replaced with their no-persona values
python scripts/submit.py --model configs/models/35b_a3b.yaml --run configs/runs/mech_ablate_moe_layers.yaml \
  --set run.mech.observe_run=observe_35b_a3b --name ablate_patch_35b_a3b
```

### Optional: the decoding ablation

The 50-person pilot behind the choice of temperature 1.0 with a presence penalty of 1.5:

```bash
python scripts/submit.py --model configs/models/9b.yaml      --run configs/runs/pilot.yaml --set 'run.conditions=[full,none,demographics]' --name pilot_9b
python scripts/submit.py --model configs/models/27b.yaml     --run configs/runs/pilot.yaml --set 'run.conditions=[full,none,demographics]' --name pilot_27b
python scripts/submit.py --model configs/models/9b.yaml      --run configs/runs/pilot_loops.yaml --name pilot_loops_9b
python scripts/submit.py --model configs/models/27b.yaml     --run configs/runs/pilot_card.yaml  --name pilot_card_27b
python scripts/submit.py --model configs/models/35b_a3b.yaml --run configs/runs/pilot_card.yaml  --name pilot_card_35b_a3b
```

### A small version

9B on 200 random people shows the main pattern of Experiment 1 in roughly a tenth of the time, on one H100:

```bash
python scripts/submit.py --model configs/models/9b.yaml --run configs/runs/predict.yaml \
  --set 'run.personas={select: random, n: 200, seed: 1}' --name predict_9b_small
```

Expect wider confidence intervals. For this version, download only 9B in step 4 (`MODELS="Qwen/Qwen3.5-9B"`). To analyze it,
run these on a *compute node* instead of step 7:

```bash
python scripts/score_run.py $TWIN_RESULTS_DIR/runs/predict_9b_small --out $TWIN_RESULTS_DIR/summary/predict_9b_small
python scripts/report_numbers.py accuracy $TWIN_RESULTS_DIR/summary/predict_9b_small
python scripts/report_numbers.py baselines
```

### If the H200 queue is long

`--fallback h100` runs 27B or 35B-A3B on two H100s per job for Experiments 1 and 2, and `--fallback b200` uses B200s. The
original runs did not use these options, so run a smoke test with the same option first. Keep Experiment 3 on one H200.

### Settings used

| | Experiments 1 and 2 | Experiment 3 |
|---|---|---|
| Mode | thinking | non-thinking |
| Temperature | 1.0 | none: option probabilities are read directly |
| Top-p / top-k | 0.95 / 20 | not used |
| Presence penalty | 1.5 | not used |
| Longest response | 24,000 tokens | one answer token |

These are already in the config files. You do not need to set them.

---

## 7. Compute the results

*Compute node for this whole step.* No GPU is needed.

```bash
export OUT=$TWIN_RESULTS_DIR/summary
mkdir -p $OUT
```

### 7.1 Check each run, then score Experiment 1

```bash
for m in 9b 27b 35b_a3b 122b_a10b; do
  python scripts/run_report.py $TWIN_RESULTS_DIR/runs/predict_$m
  python scripts/score_run.py  $TWIN_RESULTS_DIR/runs/predict_$m --out $OUT/predict_$m
done
```

Every group should report `ok 2058 (100.0%)`. A `CHECKS` line about a single cut-off response is harmless: the original
runs had a few too, and every person still got a valid answer. Each `$OUT/predict_<model>/thinking.<condition>/` folder then holds
`summary.json` (overall accuracy), `task_level.csv`, `respondent.csv` and `predictions.csv`.

### 7.2 Experiment 2

```bash
for m in 9b 27b 35b_a3b 122b_a10b; do
  python scripts/analyze_robust.py $TWIN_RESULTS_DIR/runs/robust_$m \
    --baseline $TWIN_RESULTS_DIR/runs/predict_$m --out $OUT/robust_$m
done
python scripts/pool_robust.py $OUT/robust_{9b,27b,35b_a3b,122b_a10b}/long.csv --pool 9b,27b,35b_a3b --out $OUT/robust_pooled
```

`--baseline` is required for the report's numbers: every edit is compared with two unedited runs, the one from Experiment 1
and the repeat inside the robustness run. The results are in `$OUT/robust_pooled/summary.csv`. `consistency_drop` is the drop
in agreement, and `d_accuracy` is the change in accuracy.

### 7.3 Baselines, paired differences and mechanism tables

`scripts/report_numbers.py` prints the remaining numbers: the baselines, the paired "full minus no persona" differences, and
the "gap closed" measure.

```bash
python scripts/report_numbers.py baselines
python scripts/report_numbers.py accuracy $OUT/predict_{9b,27b,35b_a3b,122b_a10b}
python scripts/report_numbers.py mech $TWIN_RESULTS_DIR/runs/ablate_{mean_27b,patch_27b,experts_35b_a3b,patch_35b_a3b}
```

`baselines` needs only the dataset, so you can run it before any model.

### 7.4 Mechanism: accuracy by persona

This prints accuracy with the person's own persona, a random stranger's, a contrasting one and none, with the paired
differences between them:

```bash
python scripts/report_numbers.py persona $TWIN_RESULTS_DIR/runs/observe_{27b,35b_a3b}
```

The selected layers and experts are in
`$TWIN_RESULTS_DIR/runs/observe_<model>/mech/candidates.csv`. For the 35B-A3B block patching, they are in `ablate_patch_35b_a3b/mech/candidates.csv`.

### 7.5 Save your results

Scratch files are deleted after 30 days. Copy the runs and summaries (about 5 GB, without the models) to your project space:

```bash
rsync -a $TWIN_RESULTS_DIR/ /path/to/your/project/folder/persona_results/    # change this path
```

`mydirectories` also shows your project folder.

---

## 8. Compare with the reference results

All reference tables are in [RESULTS.md](RESULTS.md), together with how close a rerun should get. In short:

- **Baselines** should match to three decimals.
- **Accuracy and robustness** should be close, but not identical, because the models sample their answers.
- **Mechanism** should be nearly identical on the same GPU type.

---

## 9. Troubleshooting

| Problem | What to do |
|---|---|
| `refusing to submit: working tree has uncommitted or untracked files` | Move your files out of the repo (`git status` lists them) |
| `refusing to submit: HEAD is N commit(s) behind origin/main` | Check out a release (`git checkout v1.0`), or run `git pull --ff-only` on `main` |
| `TWIN_RESULTS_DIR is not set` | Run `source ~/.bashrc` |
| `No module named 'yaml'` or similar | Activate the environment (see [Two kinds of shell](#two-kinds-of-shell)) |
| `... exists; choose --name or use --resume` | The run folder exists, perhaps from a `--dry-run`. Resume it, delete it, or pick another name |
| `sbatch` rejects the account | Set `SBATCH_ACCOUNT` (step 3) |
| A second `gpu_devel` job is rejected | Wait until the first has finished |
| Jobs stay pending with reason `QOSMax...` | You have reached a partition limit. They start when others finish |
| 122B-A10B stays pending for hours | Normal: it needs four free H200s on one node. One original job waited about 18 hours |
| The job stops at the GPU check | That node has a broken GPU. Run `python scripts/submit.py --resume <name> --sbatch-arg=--exclude=<node>` |
| The job hit its time limit | `python scripts/submit.py --resume <name>` |
| `vllm exited before becoming healthy` | The end of the Slurm log lists the error lines; the full log is `vllm*.log` in the run folder. After fixing the cause, use `--resume <name>` |
| `conda: command not found` near the top of a job log | Harmless. It can appear when `miniconda` was loaded in the shell you submitted from. Check `versions.json` in the run folder if you want to be sure that the right environment was used |
| `selfcheck` stops an Experiment 3 run | Compare `versions.json` in the run folder with the versions in step 3 |
| Model files are missing after a few weeks | The 30-day purge removed them. Run the download job again |

For problems with the cluster itself, contact YCRC at research.computing@yale.edu.

---

## Where things are in the repo

| Path | Contents |
|---|---|
| `configs/models/`, `configs/runs/` | one file per model and per experiment |
| `configs/samples/` | the fixed lists of people for Experiments 2 and 3 |
| `slurm/` | the job scripts |
| `src/twin/prompts.py`, `data.py` | builds the prompts and the persona text |
| `src/twin/parse.py`, `score.py` | reads the model's answers and scores them |
| `src/twin/perturb.py`, `robust.py` | the ten edits and the robustness analysis |
| `src/twin/mech/` | observation, selection and interventions |
| `scripts/` | submitting, running and analyzing |
| `tests/` | unit tests |
| `docs/RESULTS.md`, `docs/DESIGN.md` | reference results, and why the experiments were set up this way |

## Credit

The dataset, prompt template and scoring method come from Toubia et al. (2025), *Twin-2K-500: A dataset for building digital
twins of over 2,000 people based on their answers to over 500 questions* ([arXiv:2505.17479](https://arxiv.org/abs/2505.17479)).
Code adapted from their repository is listed in [NOTICE](../NOTICE).
