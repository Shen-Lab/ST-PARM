#!/bin/bash
#SBATCH --job-name=parm-eval-all
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --output=/scratch/user/rujieyin/ST-PARM/job_out/eval_all_%j.log
#SBATCH --account=132757027032  

set -euo pipefail

# --------- EDIT THESE ---------
PROJECT_ROOT="/scratch/user/rujieyin/ST-PARM"   # project root
CODE_ROOT="${PROJECT_ROOT}/code"
CKPT_SUBDIR="ckpts_sele4"  ################                   
# ------------------------------

module load Anaconda3/2021.11
module load GCC/12.3.0 CUDA/12.9.0
module load WebProxy/0000
eval "$(conda shell.bash hook)"
conda activate parm

# --- Hugging Face auth (non-interactive) ---
export HF_TOKEN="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"     
python - <<'PY'
import os
tok = os.environ.get("HF_TOKEN")
if tok:
    from huggingface_hub import login
    login(token=tok, add_to_git_credential=False)
PY


# Make sure log dir exists (in case SLURM doesn't create parent)
mkdir -p "$(dirname /scratch/user/rujieyin/ST-PARM/job_out/eval_all_%j.log)"

echo "PROJECT_ROOT=$PROJECT_ROOT"
echo "CODE_ROOT=$CODE_ROOT"
echo "CKPT_SUBDIR=$CKPT_SUBDIR"

# ---- Sanity checks ----
if [[ ! -d "$CODE_ROOT" ]]; then
  echo "ERROR: CODE_ROOT not found: $CODE_ROOT" >&2
  exit 1
fi

if [[ ! -d "${CODE_ROOT}/${CKPT_SUBDIR}" ]]; then
  echo "ERROR: checkpoint subdir not found: ${CODE_ROOT}/${CKPT_SUBDIR}" >&2
  echo "Hint: set CKPT_SUBDIR to 'ckpts' or 'ckpts_selected' (or your folder name)." >&2
  exit 1
fi

# Optional: check the eval script exists
if [[ ! -f "${CODE_ROOT}/evaluation/eval_all_ckpts.sh" ]]; then
  echo "ERROR: eval_all_ckpts.sh not found under ${CODE_ROOT}/evaluation" >&2
  exit 1
fi

# 1) run all evaluations (generates generation.json / mean_result.json)
bash "${CODE_ROOT}/evaluation/eval_all_ckpts.sh" \
  --root "$CODE_ROOT" \
  --ckpt-subdir "$CKPT_SUBDIR"

# 2) aggregate HV / MIP across experiments
python "${CODE_ROOT}/evaluation/pareto_metrics.py" \
  --root "${CODE_ROOT}/${CKPT_SUBDIR}"
