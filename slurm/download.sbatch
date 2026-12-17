#!/bin/bash
# Download the model checkpoints into $TWIN_HF_HOME and the dataset into
# $TWIN_DATA_DIR, then verify the dataset against the committed checksums. CPU-only.
#   sbatch slurm/download.sbatch                     # the four models of the report + dataset
#   MODELS="Qwen/Qwen3.5-9B" sbatch slurm/download.sbatch
#SBATCH --job-name=twin-download
#SBATCH --partition=day
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=twin-download-%j.out
set -uo pipefail

module reset
module load miniconda
CONDA_ENV="${CONDA_ENV:-${TWIN_CONDA_ENV:-twin}}"   # env name or prefix path
conda activate "$CONDA_ENV" 2>/dev/null || source activate "$CONDA_ENV"

: "${TWIN_HF_HOME:?export TWIN_HF_HOME=<scratch>/persona/hf_cache (scripts/setup_env.sh writes it to ~/.bashrc)}"
export HF_HOME="$TWIN_HF_HOME"          # job-local only; other projects keep their own HF cache
: "${TWIN_DATA_DIR:?export TWIN_DATA_DIR (see scripts/setup_env.sh)}"
REPO="${TWIN_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
MODELS="${MODELS:-Qwen/Qwen3.5-9B Qwen/Qwen3.5-27B Qwen/Qwen3.5-35B-A3B Qwen/Qwen3.5-122B-A10B}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

# the exact checkpoint pinned in configs/models/*.yaml (empty for a model that is not listed there)
revision_of() {
  python - "$REPO" "$1" <<'EOF'
import glob, sys, yaml
repo, model = sys.argv[1:]
for path in glob.glob(f"{repo}/configs/models/*.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if cfg["hf_id"] == model:
        print(cfg.get("revision") or "")
EOF
}

echo "HF_HOME=$HF_HOME"; mkdir -p "$HF_HOME"
rc=0
for m in $MODELS; do
  rev="$(revision_of "$m")"
  echo "== $m@${rev:-main}  $(date)"
  if hf download "$m" ${rev:+--revision "$rev"} --quiet; then echo "ok: $m"; else echo "FAILED: $m"; rc=1; fi
done

echo "== dataset  $(date)"
mkdir -p "$TWIN_DATA_DIR"
if hf download LLM-Digital-Twin/Twin-2K-500 --repo-type dataset --local-dir "$TWIN_DATA_DIR" --quiet; then
  ( cd "$TWIN_DATA_DIR" && (sha256sum -c "$REPO/checksums/Twin-2K-500.sha256" --quiet \
      || shasum -a 256 -c "$REPO/checksums/Twin-2K-500.sha256" --quiet) ) \
    && echo "dataset checksums OK" || { echo "dataset checksum MISMATCH"; rc=1; }
else
  echo "FAILED: dataset"; rc=1
fi
du -sh "$HF_HOME" "$TWIN_DATA_DIR" 2>/dev/null
echo "done $(date), exit $rc"
exit $rc
