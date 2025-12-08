#!/usr/bin/env bash
set -euo pipefail

# --- Defaults ---
INDEX_ALPHA=""
LEN=""
ROOT_DEFAULT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # .../code
CKPT_SUBDIR_DEFAULT="ckpts"
POLICY_MODEL_DEFAULT="$PWD/prollama-gfp/ProLLaMA-GFP-merged"
TEST_JSON_DEFAULT="None"
OUT_PARENT_DEFAULT="${ROOT_DEFAULT}/eval_protein"
W_REWARD_DEFAULT=1.0

ROOT="$ROOT_DEFAULT"
CKPT_SUBDIR="$CKPT_SUBDIR_DEFAULT"
POLICY_MODEL="$POLICY_MODEL_DEFAULT"
TEST_JSON="$TEST_JSON_DEFAULT"
OUT_PARENT="$OUT_PARENT_DEFAULT"
W_REWARD="$W_REWARD_DEFAULT"

print_help() {
  echo "Usage: $0 [--root PATH] [--ckpt-subdir DIR] [--policy_model HF_PATH] [--test_json FILE] [--out_parent DIR] [--index_alpha INT] [--len INT] [--w_reward FLOAT]"
  echo
  echo "Alpha grid is split by [index_alpha, len] like the original."
}

# -------- Arg parsing --------
while [[ $# -gt 0 ]]; do
  key="$1"
  case "$key" in
    --root) ROOT="$2"; shift 2 ;;
    --ckpt-subdir) CKPT_SUBDIR="$2"; shift 2 ;;
    --policy_model) POLICY_MODEL="$2"; shift 2 ;;
    --test_json) TEST_JSON="$2"; shift 2 ;;
    --out_parent) OUT_PARENT="$2"; shift 2 ;;
    --index_alpha) INDEX_ALPHA="$2"; shift 2 ;;
    --len) LEN="$2"; shift 2 ;;
    --w_reward) W_REWARD="$2"; shift 2 ;;
    -h|--help) print_help; exit 0 ;;
    *) echo "Unknown arg: $1"; print_help; exit 1 ;;
  esac
done

ROOT="$(cd "$ROOT" && pwd)"
CKPT_ROOT="${ROOT}/${CKPT_SUBDIR}"

echo "Using ROOT=$ROOT"
echo "Using CKPT_ROOT=$CKPT_ROOT"
echo "Using POLICY_MODEL=$POLICY_MODEL"
echo "Using TEST_JSON=$TEST_JSON"
echo "Using OUT_PARENT=$OUT_PARENT"
echo "Using W_REWARD=$W_REWARD"

# -------- Alpha grid (stability, GFP) --------
ALPHAS_all=("0.5,0.5" "0.6,0.4" "0.4,0.6" "0.7,0.3" "0.3,0.7" "0.8,0.2" "0.2,0.8" "0.9,0.1" "0.1,0.9" "1.0,0.0" "0.0,1.0")
ALPHAS=()

# -------- Slice subset if requested --------
if [[ -n "$INDEX_ALPHA" && -n "$LEN" ]]; then
    echo "Slicing alpha grid. Total chunks: $LEN, selected chunk index: $INDEX_ALPHA"
    total_alphas=${#ALPHAS_all[@]}
    chunk_size=$(( (total_alphas + LEN - 1) / LEN ))
    start_index=$(( (INDEX_ALPHA) * chunk_size ))
    ALPHAS=("${ALPHAS_all[@]:$start_index:$chunk_size}")
else
    echo "No index/length provided. Using all alphas."
    ALPHAS=("${ALPHAS_all[@]}")
fi

echo "Using alphas: ${ALPHAS[*]}"

# -------- Main loop --------
cd "${ROOT}/evaluation"

shopt -s nullglob
for EXP in "${CKPT_ROOT}"/* ; do
  FINAL="${EXP}/final_checkpoint"
  if [[ ! -d "$FINAL" ]]; then
    echo "Skip: no final_checkpoint in $EXP"
    continue
  fi

  echo
  echo "===== Evaluating (reward ckpt): $FINAL ====="
  EVAL_DIR="${EXP}/eval_protein"
  mkdir -p "$EVAL_DIR"

  
  

  for A in "${ALPHAS[@]}"; do
    AS="${A%,*}"     # stability alpha
    AL="${A#*,}"     # GFP alpha
    TAG="aStab${AS}_aGFP${AL}"
    OUT="${EVAL_DIR}/${TAG}"

    mkdir -p "${OUT}"
    echo "generate_outputs_GFP -> α_stab=$AS α_GFP=$AL"

    GEN_DIR="${OUT}/results/PROLLAMA_${AS}stab_${AL}GFP"
    GEN_JSON="${GEN_DIR}/generation_wReward${W_REWARD}.json"

    # generate only (no external evaluator stage for now)
    if [[ -f "$GEN_JSON" ]]; then
      echo "Skip generation: $GEN_JSON already exists."
    else
    (
      cd "${OUT}"
      python "${ROOT}/evaluation/generate_outputs_GFP.py" \
        --w_reward "${W_REWARD}" \
        --model_prollama_base_name_or_path "${POLICY_MODEL}" \
        --model_prollama_reward_name_or_path "${FINAL}" \
        --alpha_stability "${AS}" \
        --alpha_GFP "${AL}" \
        --datasets "${TEST_JSON}" \
        --batch_size 8 \
        --output_dir "${OUT}/results"
        2>&1 | tee gen_protein.log
    )
    fi
  done

  # conda deactivate 
  # conda activate eval_GFP

  cd "${ROOT}/.."

  for A in "${ALPHAS[@]}"; do
    AS="${A%,*}"     # stability alpha
    AL="${A#*,}"     # GFP alpha
    TAG="aStab${AS}_aGFP${AL}"
    OUT="${EVAL_DIR}/${TAG}"

    mkdir -p "${OUT}"
    echo "compute_reward_GFP -> α_stab=$AS α_GFP=$AL"

    GEN_DIR="${OUT}/results/PROLLAMA_${AS}stab_${AL}GFP"
    GEN_JSON="${GEN_DIR}/generation_wReward${W_REWARD}.json"
    MEAN_JSON="${GEN_DIR}/mean_wReward${W_REWARD}.json"

    # ---- Score with reward models ----
    if [[ -f "$MEAN_JSON" ]]; then
      echo "Skip reward scoring: $MEAN_JSON already exists."
    else
      python "${ROOT}/evaluation/compute_reward_GFP.py" \
        --path "$GEN_DIR" \
        --gen_json "${GEN_JSON}" \
        2>&1 | tee "${OUT}/reward.log"
    fi

  done


done

echo
echo "All protein evaluations finished."
