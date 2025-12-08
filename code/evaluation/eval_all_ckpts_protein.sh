#!/usr/bin/env bash
set -euo pipefail

# --- Defaults ---
INDEX_ALPHA=""
LEN=""
ROOT_DEFAULT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # .../code
CKPT_SUBDIR_DEFAULT="ckpts"
POLICY_MODEL_DEFAULT="GreatCaptainNemo/ProLLaMA"
TEST_JSON_DEFAULT="${ROOT_DEFAULT}/data/test_superfamily_seqprefix.json"
OUT_PARENT_DEFAULT="${ROOT_DEFAULT}/eval_protein"
W_REWARD_DEFAULT=1.0
LABEL_NUM_DEFAULT=2

ROOT="$ROOT_DEFAULT"
CKPT_SUBDIR="$CKPT_SUBDIR_DEFAULT"
POLICY_MODEL="$POLICY_MODEL_DEFAULT"
TEST_JSON="$TEST_JSON_DEFAULT"
OUT_PARENT="$OUT_PARENT_DEFAULT"
W_REWARD="$W_REWARD_DEFAULT"
LABEL_NUM="$LABEL_NUM_DEFAULT"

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
    --label_num) LABEL_NUM="$2"; shift 2 ;;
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
echo "Using LABEL_NUM=$LABEL_NUM"

# check if LABEL_NUM is 3, if yes, use (stability, solubility, affinity) grid
if [[ "$LABEL_NUM" -eq 3 ]]; then
    echo "LABEL_NUM is 3, using (stability, solubility, affinity) alpha grid."

    ALPHAS_all=()
    step=0.1

    for a in $(seq 0 $step 1); do
      # max b so that c = 1 - a - b stays >= 0
      max_b=$(printf "%.1f" "$(echo "1 - $a" | bc)")
      for b in $(seq 0 $step $max_b); do
        c=$(printf "%.1f" "$(echo "1 - $a - $b" | bc)")
        ALPHAS_all+=("$(printf "%.1f,%.1f,%.1f" "$a" "$b" "$c")")
      done
    done

    printf '%s\n' "${ALPHAS_all[@]}"

else
    echo "LABEL_NUM is not 3, using (stability, solubility) alpha grid."
    # -------- Alpha grid (stability, solubility) --------
    ALPHAS_all=("0.5,0.5" "0.6,0.4" "0.4,0.6" "0.7,0.3" "0.3,0.7" "0.8,0.2" "0.2,0.8" "0.9,0.1" "0.1,0.9" "1.0,0.0" "0.0,1.0")
fi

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

# if LABEL_NUM is 3, we need to handle 3-label case in the evaluation script
if [[ "$LABEL_NUM" -eq 3 ]]; then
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
      IFS=',' read -r AS AL AA <<< "$A"   # split into 3 values
      TAG="aStab${AS}_aSol${AL}_aAff${AA}"
      OUT="${EVAL_DIR}/${TAG}"

      mkdir -p "${OUT}"
      echo "generate_outputs_protein -> α_stab=$AS α_sol=$AL α_aff=$AA"

      # generate only (no external evaluator stage for now)
      (
        cd "${OUT}"
        python "${ROOT}/evaluation/generate_outputs_protein.py" \
          --w_reward "${W_REWARD}" \
          --model_prollama_base_name_or_path "${POLICY_MODEL}" \
          --model_prollama_reward_name_or_path "${FINAL}" \
          --label_num "${LABEL_NUM}" \
          --alpha_stability "${AS}" \
          --alpha_solubility "${AL}" \
          --alpha_affinity "${AA}" \
          --datasets "${TEST_JSON}" \
          --batch_size 8 \
          --output_dir "${OUT}/results"
          2>&1 | tee gen_protein.log
      )
    done
  done
else
    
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
      AL="${A#*,}"     # solubility alpha
      TAG="aStab${AS}_aSol${AL}"
      OUT="${EVAL_DIR}/${TAG}"

      mkdir -p "${OUT}"
      echo "generate_outputs_protein -> α_stab=$AS α_sol=$AL"

      # generate only (no external evaluator stage for now)
      (
        cd "${OUT}"
        python "${ROOT}/evaluation/generate_outputs_protein.py" \
          --w_reward "${W_REWARD}" \
          --model_prollama_base_name_or_path "${POLICY_MODEL}" \
          --model_prollama_reward_name_or_path "${FINAL}" \
          --alpha_stability "${AS}" \
          --alpha_solubility "${AL}" \
          --datasets "${TEST_JSON}" \
          --batch_size 8 \
          --output_dir "${OUT}/results"
          2>&1 | tee gen_protein.log
      )
    done
  done
fi

echo
echo "All protein evaluations finished."
