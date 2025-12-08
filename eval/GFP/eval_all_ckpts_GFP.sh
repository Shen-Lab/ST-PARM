#!/bin/bash
#SBATCH --job-name=parm-eval-all-GFP
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --output=./job_out/eval_all_loop_GFP_%j.log


set -euo pipefail

# --------- EDIT THESE ---------
PROJECT_ROOT=   # project root [fill this]
CODE_ROOT="${PROJECT_ROOT}/code"
CKPT_SUBDIR= # [fill this]

POLICY_MODEL="$PWD/prollama-gfp/ProLLaMA-GFP-merged"   # base ProLLaMA HF path
# TEST_JSON="${CODE_ROOT}/data/test_superfamily_seqprefix.json"  # expects superfamily + seq_prefix
TEST_JSON="None"

OUT_PARENT="${CODE_ROOT}/eval_protein" 

W_REWARD=0.5  # weight for reward model in eval 

# --- Hugging Face auth (non-interactive) ---
export HF_TOKEN= # [your HF token here] [fill this]
python - <<'PY'
import os
tok = os.environ.get("HF_TOKEN")
if tok:
    from huggingface_hub import login
    login(token=tok, add_to_git_credential=False)
PY
# ------------------------------

export PYTHONPATH="${PYTHONPATH:-}:${PROJECT_ROOT}"

eval "$(conda shell.bash hook)"
conda activate parm

echo "PROJECT_ROOT=$PROJECT_ROOT"
echo "CODE_ROOT=$CODE_ROOT"
echo "CKPT_SUBDIR=$CKPT_SUBDIR"
echo "POLICY_MODEL=$POLICY_MODEL"
echo "TEST_JSON=$TEST_JSON"
echo "OUT_PARENT=$OUT_PARENT"
echo "W_REWARD=$W_REWARD"

# Sanity checks
if [[ ! -d "$CODE_ROOT" ]]; then
  echo "ERROR: CODE_ROOT not found: $CODE_ROOT" >&2; exit 1
fi
if [[ ! -d "${CODE_ROOT}/${CKPT_SUBDIR}" ]]; then
  echo "ERROR: checkpoint subdir not found: ${CODE_ROOT}/${CKPT_SUBDIR}" >&2; exit 1
fi
if [[ ! -f "${CODE_ROOT}/evaluation/eval_all_ckpts_GFP.sh" ]]; then
  echo "ERROR: eval_all_ckpts_GFP.sh not found under ${CODE_ROOT}/evaluation" >&2; exit 1
fi

# Run evaluations
if [ "$#" -eq 2 ]; then
    INDEX="$1"; LEN="$2"
    echo "Running evaluation with index: $INDEX and length: $LEN"
    bash "${CODE_ROOT}/evaluation/eval_all_ckpts_GFP.sh" \
      --root "$CODE_ROOT" \
      --ckpt-subdir "$CKPT_SUBDIR" \
      --policy_model "$POLICY_MODEL" \
      --test_json "$TEST_JSON" \
      --out_parent "$OUT_PARENT" \
      --index_alpha "$INDEX" \
      --len "$LEN" \
      --w_reward "$W_REWARD"
elif [ "$#" -eq 0 ]; then
    echo "No arguments received. Running default evaluation for all alphas."
    bash "${CODE_ROOT}/evaluation/eval_all_ckpts_GFP.sh" \
      --root "$CODE_ROOT" \
      --ckpt-subdir "$CKPT_SUBDIR" \
      --policy_model "$POLICY_MODEL" \
      --test_json "$TEST_JSON" \
      --out_parent "$OUT_PARENT" \
      --w_reward "$W_REWARD"
else
    echo "Error: Incorrect number of arguments." >&2
    echo "Usage: $0 [INDEX LEN]" >&2
    exit 1
fi

# (Optional) aggregate Pareto metrics if/when you add an evaluator for stability/solubility
# python "${CODE_ROOT}/evaluation/pareto_metrics.py" --root "${CODE_ROOT}/${CKPT_SUBDIR}"
