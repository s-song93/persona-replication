#!/bin/bash
# One-time setup on Bouchet. Run it on a devel node, after cloning the repo
# (rerunning is safe: it refreshes its ~/.bashrc block and skips what already exists):
#   bash scripts/setup_env.sh /path/to/your/scratch [env prefix]
# <scratch>: your scratch root (see `mydirectories`). [env prefix]: where to build the conda env,
# default ~/.conda/envs/twin; pass a folder in your group's project storage when ~/.conda points
# somewhere you cannot write (e.g. after moving to a new group account). conda's package cache
# goes to <scratch>/persona/conda_pkgs unless CONDA_PKGS_DIRS is already set.
# Package versions are pinned to those of the original runs (Nov 2026), so a rebuilt
# env reproduces their numerics; MoE routing turns small numerical differences into different answers.
# Everything this project puts on scratch lives in ONE folder, <scratch>/persona/
# (hf_cache/, data/, results/); nothing else on scratch is read or written. The script
# creates that layout, writes project-scoped TWIN_* exports to ~/.bashrc (never a global
# HF_HOME: the job scripts set HF_HOME=$TWIN_HF_HOME for themselves, so other projects keep
# their own Hugging Face cache), and builds the `twin` conda env at ~/.conda/envs/twin
# (python 3.12 + uv + vLLM >= 0.17 + analysis deps).
set -euo pipefail

SCRATCH_ROOT="${1:-${SCRATCH:-}}"
[[ -n "$SCRATCH_ROOT" ]] || { echo "usage: $0 <scratch dir> [env prefix]   (your scratch root, see \`mydirectories\`)"; exit 1; }
[[ -d "$SCRATCH_ROOT" ]] || { echo "$SCRATCH_ROOT is not a directory"; exit 1; }
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# the project's one folder on scratch; passing <scratch>/persona itself also works
if [[ "$(basename "$SCRATCH_ROOT")" == persona ]]; then TWIN="$SCRATCH_ROOT"; else TWIN="$SCRATCH_ROOT/persona"; fi
mkdir -p "$TWIN/hf_cache" "$TWIN/data" "$TWIN/results/runs"
echo "scratch folder: $TWIN  (hf_cache/ data/ results/)"
ENV_PREFIX="${2:-$HOME/.conda/envs/twin}"     # explicit path, independent of envs_dirs in ~/.condarc

BEGIN='# >>> twin (persona project) >>>'
END='# <<< twin <<<'
BLOCK="$BEGIN
export TWIN_REPO=\"$REPO\"
export TWIN_DATA_DIR=\"$TWIN/data/Twin-2K-500\"
export TWIN_RESULTS_DIR=\"$TWIN/results\"
export TWIN_HF_HOME=\"$TWIN/hf_cache\"
export TWIN_CONDA_ENV=\"$ENV_PREFIX\"
$END"
touch ~/.bashrc
if grep -qF "$BEGIN" ~/.bashrc; then
  # drop the old block (earlier versions exported a global HF_HOME in it), then re-add it
  awk -v begin="$BEGIN" -v end="$END" '$0 == begin {skip=1} !skip {print} $0 == end {skip=0}' \
    ~/.bashrc > ~/.bashrc.twin.tmp && mv ~/.bashrc.twin.tmp ~/.bashrc
  printf '\n%s\n' "$BLOCK" >> ~/.bashrc
  echo "refreshed the twin block in ~/.bashrc"
else
  printf '\n%s\n' "$BLOCK" >> ~/.bashrc
  echo "added the twin block to ~/.bashrc"
fi
if grep -nE '^[[:space:]]*export HF_HOME=' ~/.bashrc; then
  echo "note: ~/.bashrc still exports a global HF_HOME (line above, from another setup); this project does not need it"
fi
eval "$BLOCK"

module reset
module load miniconda CUDA/12.9.1
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$TWIN/conda_pkgs}"   # the project's own package cache
mkdir -p "$CONDA_PKGS_DIRS" "$(dirname "$ENV_PREFIX")"
echo "conda env: $ENV_PREFIX   package cache: $CONDA_PKGS_DIRS"
# an env dir without a python binary is the leftover of a failed create: remove it
if [[ -e "$ENV_PREFIX" && ! -x "$ENV_PREFIX/bin/python" ]]; then
  echo "removing incomplete conda env at $ENV_PREFIX"
  conda env remove -y -p "$ENV_PREFIX" || rm -rf "$ENV_PREFIX"
fi
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  # a corrupted package cache (~/.conda/pkgs, e.g. after an interrupted install) makes conda
  # fail with CondaVerificationError; clean the cache and retry once before giving up.
  # `conda clean` only drops cached tarballs and unused packages; other envs are untouched.
  if ! conda create -y -p "$ENV_PREFIX" python=3.12 uv; then
    echo "conda create failed; cleaning the conda package cache and retrying once"
    conda clean -y --all
    conda create -y -p "$ENV_PREFIX" python=3.12 uv || {
      echo "conda create failed twice; check your home quota (getquota) and ~/.conda/pkgs"; exit 1; }
  fi
fi
conda activate "$ENV_PREFIX" 2>/dev/null || source activate "$ENV_PREFIX"
# versions of the Nov 2026 runs (vLLM 0.34.0 brings torch 2.14.0+cu130)
uv pip install "vllm==0.34.0" "torch==2.14.0" "transformers==5.22.2"
uv pip install "huggingface_hub[cli]==2.4.0" "pandas==3.1.1" "numpy==2.3.5" "pyarrow==26.0.1" "openai==3.58.0" scipy pyyaml pytest   # the last three were not recorded
# fast Gated-DeltaNet path for the HF-transformers mechanistic runs; needs nvcc from the CUDA module
uv pip install "flash-linear-attention==0.6.0" || echo "WARNING: flash-linear-attention failed to install (mechanistic runs use the slow path)"
# causal-conv1d did not build in the Nov 2026 env, so those runs used transformers' PyTorch fallback;
# installing it would change the numerics, so it is opt-in
if [[ "${TWIN_CAUSAL_CONV1D:-0}" == 1 ]]; then
  uv pip install --no-build-isolation causal-conv1d || echo "WARNING: causal-conv1d failed to install"
fi
uv pip install -e "$REPO"

python - <<'EOF'
import importlib.metadata as md
import vllm, torch, transformers
try:
    fla = md.version("flash-linear-attention")
except md.PackageNotFoundError:
    fla = "missing"
print("vllm", vllm.__version__, "| torch", torch.__version__, "| transformers", transformers.__version__, "| fla", fla)
want = {"vllm": (vllm.__version__, "0.34.0"), "torch": (torch.__version__.split("+")[0], "2.14.0"),
        "transformers": (transformers.__version__, "5.22.2"), "flash-linear-attention": (fla, "0.6.0")}
bad = {k: v for k, (v, w) in want.items() if v != w}
assert not bad, f"versions differ from the Nov 2026 runs: {bad}"
EOF
echo "env ready at $ENV_PREFIX. Next: sbatch $REPO/slurm/download.sbatch   (then the smoke test, see README)"
