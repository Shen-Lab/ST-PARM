#!/bin/bash
#SBATCH --job-name=parm-eval-all
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --output=/scratch/user/rujieyin/ST-PARM/job_out/eval_all_loop_%j.log
#SBATCH --account=142757029272 #142757021353 #132757025377 grace

set -euo pipefail

# --------- EDIT THESE ---------
PROJECT_ROOT="/scratch/user/rujieyin/ST-PARM"   # project root
CODE_ROOT="${PROJECT_ROOT}/code"
CKPT_SUBDIR="ckpts_sele2"  ################                   
# ------------------------------

module load Anaconda3/2021.11
module load GCC/12.3.0 CUDA/12.9.0
module load WebProxy/0000


#!!!!!!!!!!!!!!!!!!!!#
# 0) See what WebProxy sets (purely informational)
module show WebProxy/0000 2>&1 | sed -n 's/.*export \(.*proxy=.*\)/\1/p'

# 1) Clear any existing proxy so we start clean
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ftp_proxy FTP_PROXY

# 2) Try the known HPRC proxies and stop on the first that works
for p in 10.73.132.63 10.73.132.64 10.72.8.25 10.71.8.1 10.72.10.1; do
  export http_proxy="http://$p:8080"
  export https_proxy="$http_proxy"
  export ftp_proxy="$http_proxy"
  export no_proxy="localhost,127.0.0.1,.tamu.edu"
  echo "Testing $http_proxy ..."
  if curl -sI --max-time 6 https://huggingface.co | head -1 | grep -qE 'HTTP/.* (200|301|302)'; then
    echo "✅ Using $http_proxy"
    break
  else
    echo "❌ $http_proxy failed"; unset http_proxy https_proxy ftp_proxy
  fi
done
#!!!!!!!!!!!!!!!!!!!!#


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
