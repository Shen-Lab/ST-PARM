#!/bin/bash
#SBATCH --job-name=parm-eval-all
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --output=./job_out/eval_all_loop_%j.log


# --------- EDIT THESE ---------
PROJECT_ROOT=   # project root [fill this]
CODE_ROOT="${PROJECT_ROOT}/code"
CKPT_SUBDIR= # [fill this]     

# --- Hugging Face auth (non-interactive) ---
export HF_TOKEN= # [fill this]     
python - <<'PY'
import os
tok = os.environ.get("HF_TOKEN")
if tok:
    from huggingface_hub import login
    login(token=tok, add_to_git_credential=False)
PY
# ------------------------------

eval "$(conda shell.bash hook)"
conda activate parm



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

# bash "${CODE_ROOT}/evaluation/eval_all_ckpts.sh" \
#   --root "$CODE_ROOT" \
#   --ckpt-subdir "$CKPT_SUBDIR"

if [ "$#" -eq 2 ]; then
    # If two arguments are provided, assign them to INDEX and LEN.
    INDEX="$1"
    LEN="$2"
    echo "Running evaluation with index: $INDEX and length: $LEN"
    
    # Execute the evaluation script with index and length parameters.
    bash "${CODE_ROOT}/evaluation/eval_all_ckpts.sh" \
      --root "$CODE_ROOT" \
      --ckpt-subdir "$CKPT_SUBDIR" \
      --index_alpha "$INDEX" \
      --len "$LEN"

elif [ "$#" -eq 0 ]; then
    # If no arguments are provided, run the default evaluation.
    echo "No arguments received. Running default evaluation for all alphas."
    
    # Execute the evaluation script without index and length parameters.
    bash "${CODE_ROOT}/evaluation/eval_all_ckpts.sh" \
      --root "$CODE_ROOT" \
      --ckpt-subdir "$CKPT_SUBDIR"

else
    # If the number of arguments is not 0 or 2, show an error and usage instructions.
    echo "Error: Incorrect number of arguments." >&2
    echo "Usage: $0 [INDEX LEN]" >&2
    exit 1
fi

# 2) aggregate HV / MIP across experiments
python "${CODE_ROOT}/evaluation/pareto_metrics.py" \
  --root "${CODE_ROOT}/${CKPT_SUBDIR}"
