#!/bin/bash
# Serve a Qwen3.5 model with vLLM on this node, run scripts/run_predict.py against it, stop.
# Launched by scripts/submit.py, which passes partition/GPUs/CPUs/memory/time on the sbatch
# command line, exports RUN_DIR, and writes $RUN_DIR/job.env and $RUN_DIR/config.yaml.
# Everything runs from the code snapshot in $RUN_DIR/code: no git, no network except
# the local server. Job arrays: task i of n runs persona chunk i/n.
set -uo pipefail

: "${RUN_DIR:?RUN_DIR must be exported by scripts/submit.py}"
source "$RUN_DIR/job.env"

TASK=""
CHUNK_ARGS=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && "${SLURM_ARRAY_TASK_COUNT:-1}" -gt 1 ]]; then
  TASK=".task$(printf '%03d' "$SLURM_ARRAY_TASK_ID")"
  CHUNK_ARGS=(--chunk "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT")
fi
echo "job ${SLURM_JOB_ID:-?}${TASK} on $(hostname) at $(date): $MODEL_ID@${MODEL_REVISION:-main} tp=$TP max_model_len=$MAX_MODEL_LEN"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

module reset
module load miniconda CUDA/12.9.1
CONDA_ENV="${CONDA_ENV:-${TWIN_CONDA_ENV:-twin}}"   # env name or prefix path
conda activate "$CONDA_ENV" 2>/dev/null || source activate "$CONDA_ENV"

: "${TWIN_HF_HOME:?export TWIN_HF_HOME=<scratch>/persona/hf_cache (scripts/setup_env.sh writes it to ~/.bashrc)}"
export HF_HOME="$TWIN_HF_HOME"          # job-local only; other projects keep their own HF cache
: "${TWIN_DATA_DIR:?export TWIN_DATA_DIR=<scratch>/persona/data/Twin-2K-500 (scripts/setup_env.sh)}"
# FlashInfer (used by vLLM for sampling) compiles GPU code once and keeps the build files, by default in
# ~/.cache, without noting which environment they belong to. After an environment is rebuilt in another
# place, those files still point to the old one and the server fails with "Ninja build failed". So keep
# one build folder per environment, inside the project's scratch folder.
if [[ -z "${FLASHINFER_WORKSPACE_BASE:-}" ]]; then
  ENV_ID="$(python -c 'import sys; print(sys.prefix)' | cksum | cut -d' ' -f1)"
  export FLASHINFER_WORKSPACE_BASE="$(dirname "$TWIN_HF_HOME")/flashinfer/$ENV_ID"
fi
mkdir -p "$FLASHINFER_WORKSPACE_BASE"
echo "FlashInfer build folder: $FLASHINFER_WORKSPACE_BASE"
export HF_HUB_OFFLINE=1                 # weights come from the cache filled by slurm/download.sbatch
export PYTHONPATH="$RUN_DIR/code/src"
export PYTHONUNBUFFERED=1
export VLLM_PORT="$(shuf -i 20000-29999 -n 1)"
export VLLM_API_KEY="$(openssl rand -hex 16)"
export VLLM_BASE_URL="http://127.0.0.1:$VLLM_PORT/v1"

python - <<'EOF' > "$RUN_DIR/versions$TASK.json" 2>/dev/null || true
import json, platform
v = {"python": platform.python_version()}
for m in ("vllm", "torch", "transformers", "openai", "pandas", "pyarrow"):
    try:
        v[m] = __import__(m).__version__
    except Exception as e:  # noqa: BLE001
        v[m] = f"unavailable: {e}"
print(json.dumps(v, indent=2))
EOF

python "$RUN_DIR/code/scripts/gpu_preflight.py" || exit 1

LOG="$RUN_DIR/vllm$TASK.log"
show_failure() {   # root-cause lines first: vLLM's traceback ends with a generic message
  echo "--- error lines from $LOG"
  grep -nE '(Error|error encountered|ERROR_[A-Z_]+|out of memory|No such file)' "$LOG" | grep -vE 'Engine core initialization failed' | cut -c1-300 | head -n 15
  echo "--- last lines of $LOG"
  tail -n 30 "$LOG"
}
REVISION_ARGS=()
if [[ -n "${MODEL_REVISION:-}" ]]; then
  REVISION_ARGS=(--revision "$MODEL_REVISION" --tokenizer-revision "$MODEL_REVISION")
fi
# shellcheck disable=SC2086  # VLLM_EXTRA_ARGS is a space-separated option string by design
vllm serve "$MODEL_ID" "${REVISION_ARGS[@]}" \
  --served-model-name "$SERVED_NAME" \
  --language-model-only \
  --reasoning-parser qwen3 \
  --max-model-len "$MAX_MODEL_LEN" \
  --tensor-parallel-size "$TP" \
  --host 127.0.0.1 --port "$VLLM_PORT" --api-key "$VLLM_API_KEY" \
  $VLLM_EXTRA_ARGS > "$LOG" 2>&1 &
VLLM_PID=$!
trap 'echo "stopping vllm ($VLLM_PID)"; kill "$VLLM_PID" 2>/dev/null; wait "$VLLM_PID" 2>/dev/null' EXIT

# Wait up to 45 minutes for the server (large models take a while to load).
for i in $(seq 1 270); do
  if curl -sf "http://127.0.0.1:$VLLM_PORT/health" > /dev/null; then
    echo "vllm healthy after $((i * 10)) s"; break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vllm exited before becoming healthy"; show_failure; exit 1
  fi
  sleep 10
done
curl -sf "http://127.0.0.1:$VLLM_PORT/health" > /dev/null || { echo "vllm not healthy after 45 min"; show_failure; exit 1; }

python "$RUN_DIR/code/scripts/run_predict.py" --config "$RUN_DIR/config.yaml" --run-dir "$RUN_DIR" "${CHUNK_ARGS[@]}"
RC=$?
echo "run_predict exit code $RC at $(date)"
exit $RC
