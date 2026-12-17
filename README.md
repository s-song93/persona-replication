# Digital twins or generic respondents?

When a language model is given a long description of a person (a *persona*), does it predict that person's answers, or only
those of a typical respondent? This repo tests four Qwen3.5 models on the
[Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) survey of 2,058 U.S. adults. It contains
everything needed to rerun the experiments on Bouchet, Yale's HPC cluster.

## Main results

| Predictor | Accuracy (0 to 1) |
|---|---|
| Four Qwen3.5 models with the full persona | 0.668 to 0.693 |
| The same models without a persona | 0.665 to 0.685 |
| The median answer of the other participants | **0.755** |
| The same people, asked again a few weeks later | 0.817 |

- **Accuracy:** removing the persona costs only 0.003 to 0.009.
- **Robustness:** predictions barely change beyond run-to-run noise, even when 30% of the persona's answers are randomized.
- **Mechanism:** in 27B and 35B-A3B, eight feed-forward blocks carry about half of the persona's effect on the answer
  probabilities. In 27B, this is mainly a shift that all personas share.

All reference tables: [docs/RESULTS.md](docs/RESULTS.md)

## What you need

- An account on Bouchet
- About 500 GB of free scratch space for all four models (check with `getquota`), or about 30 GB for the quick start
- A place to copy your results: Bouchet deletes scratch files after 30 days

| Model | GPUs per job | Experiment 1: accuracy | Experiment 2: robustness |
|---|---|---|---|
| 9B | 1 × H100 | 1 job of 12.7 h | 2 jobs of 10.8 h |
| 27B | 1 × H200 | 2 jobs of 11.5 h | 3 jobs of 13.5 h |
| 35B-A3B | 1 × H200 | 1 job of 8.6 h | 1 job of 12.6 h |
| 122B-A10B | 4 × H200 | 1 job of 7.2 h | 1 job of 1.9 h |

Experiment 3 (mechanism, 27B and 35B-A3B) takes six jobs of 0.5 to 1.6 hours on one H200 each.

## Quick start: one model, 200 people, one H100

This shows the main pattern of Experiment 1 in roughly one to two GPU-hours.

**1. Get the code** (login node)

```bash
git clone https://github.com/s-song93/persona-replication.git ~/persona-replication
cd ~/persona-replication
git checkout v1.0
```

**2. Set up the environment** (compute node). `mydirectories` shows your scratch folder.

```bash
salloc -p devel --cpus-per-task=4 --mem=20G --time=04:00:00
```

```bash
bash ~/persona-replication/scripts/setup_env.sh /path/to/your/scratch/folder    # change this path
```

When it has finished, leave the compute node with `exit`. From now on, **start every new shell** with:

```bash
source ~/.bashrc
module load miniconda
conda activate "$TWIN_CONDA_ENV"
cd ~/persona-replication
```

**3. Download the 9B model and the dataset** (login node)

```bash
MODELS="Qwen/Qwen3.5-9B" sbatch slurm/download.sbatch
```

**4. Run the model**, once the download has finished (login node)

```bash
python scripts/submit.py --model configs/models/9b.yaml --run configs/runs/predict.yaml \
  --set 'run.personas={select: random, n: 200, seed: 1}' --name predict_9b_small
```

**5. Score it**, once the job has finished (compute node)

```bash
python scripts/score_run.py $TWIN_RESULTS_DIR/runs/predict_9b_small --out $TWIN_RESULTS_DIR/summary/predict_9b_small
python scripts/report_numbers.py accuracy $TWIN_RESULTS_DIR/summary/predict_9b_small
python scripts/report_numbers.py baselines
```

Expect an accuracy near 0.67 with and without the persona, and 0.755 for the median of the other participants.

## Full replication

All 14 runs, the analysis and troubleshooting: **[docs/REPLICATION.md](docs/REPLICATION.md)**

Why the experiments were set up this way: [docs/DESIGN.md](docs/DESIGN.md)

## Names used in the code

| In the code | In the report |
|---|---|
| `random_30`, `flip_30`, `irrelevant_40` | randomize 30%, reverse 30%, add 40 irrelevant items |
| `consistency_drop`, `d_accuracy` | drop in agreement, change in accuracy |
| `mech_observe` | measuring and selecting the components |
| `mech_ablate` | mean ablation (27B) or expert masking (35B-A3B) |
| `mech_ablate_none` | activation patching, 27B |
| `mech_ablate_moe_layers` | activation patching, 35B-A3B |

## Credit and licence

- **Code:** Apache License 2.0 ([LICENSE](LICENSE)). Parts are adapted from the dataset authors' repository; see
  [NOTICE](NOTICE).
- **Dataset:** Toubia et al. (2025), *Twin-2K-500* ([arXiv:2505.17479](https://arxiv.org/abs/2505.17479)), CC BY 4.0. It is
  downloaded separately and not included here.
