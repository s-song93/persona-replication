#!/bin/bash
# Experiment 3 (mechanism): scripts/run_mech.py on one GPU with transformers (no vLLM server).
# Launched by scripts/submit.py, like serve_and_run.sbatch: resources come from the sbatch
# command line, everything runs from the code snapshot in $RUN_DIR/code, no git, no network.
set -uo pipefail

: "${RUN_DIR:?RUN_DIR must be exported by scripts/submit.py}"
source "$RUN_DIR/job.env"
if [[ "${SLURM_ARRAY_TASK_COUNT:-1}" -gt 1 ]]; then echo "mech runs do not use job arrays"; exit 1; fi

echo "job ${SLURM_JOB_ID:-?} on $(hostname) at $(date): $MODEL_ID@${MODEL_REVISION:-main}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

module reset
module load miniconda CUDA/12.9.1
CONDA_ENV="${CONDA_ENV:-${TWIN_CONDA_ENV:-twin}}"   # env name or prefix path
conda activate "$CONDA_ENV" 2>/dev/null || source activate "$CONDA_ENV"

: "${TWIN_HF_HOME:?export TWIN_HF_HOME=<scratch>/persona/hf_cache (scripts/setup_env.sh writes it to ~/.bashrc)}"
: "${TWIN_DATA_DIR:?export TWIN_DATA_DIR=<scratch>/persona/data/Twin-2K-500 (scripts/setup_env.sh)}"
export HF_HOME="$TWIN_HF_HOME"          # job-local only; other projects keep their own HF cache
export HF_HUB_OFFLINE=1
export PYTHONPATH="$RUN_DIR/code/src"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

python - <<'EOPY' > "$RUN_DIR/versions.json" 2>/dev/null || true
import json, platform
v = {"python": platform.python_version()}
for m in ("torch", "transformers", "fla", "causal_conv1d", "numpy", "pandas"):
    try:
        v[m] = getattr(__import__(m), "__version__", "installed")
    except Exception as e:  # noqa: BLE001
        v[m] = f"unavailable: {e}"
print(json.dumps(v, indent=2))
EOPY

python "$RUN_DIR/code/scripts/gpu_preflight.py" || exit 1
python "$RUN_DIR/code/scripts/run_mech.py" --config "$RUN_DIR/config.yaml" --run-dir "$RUN_DIR"
RC=$?
echo "run_mech exit code $RC at $(date)"
exit $RC
