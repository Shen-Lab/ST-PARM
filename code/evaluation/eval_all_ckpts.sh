#!/usr/bin/env bash
set -euo pipefail

# -------- Defaults (can be overridden with flags) --------
ROOT_DEFAULT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # .../code
CKPT_SUBDIR_DEFAULT="ckpts"

ROOT="$ROOT_DEFAULT"
CKPT_SUBDIR="$CKPT_SUBDIR_DEFAULT"

print_help() {
  echo "Usage: $0 [--root <PATH_TO_code>] [--ckpt-subdir <subdir_under_root>]"
  echo "Examples:"
  echo "  $0 --root /scratch/user/rujieyin/ST-PARM/code --ckpt-subdir ckpts"
  echo "  $0 --root /scratch/user/rujieyin/ST-PARM/code --ckpt-subdir ckpts_selected"
}

# -------- Arg parsing (no here-docs, no arrays in case patterns) --------
while [[ $# -gt 0 ]]; do
  key="$1"
  case "$key" in
    --root)
      ROOT="$2"; shift 2 ;;
    --ckpt-subdir)
      CKPT_SUBDIR="$2"; shift 2 ;;
    -h|--help)
      print_help; exit 0 ;;
    *)
      echo "Unknown arg: $1"; print_help; exit 1 ;;
  esac
done

ROOT="$(cd "$ROOT" && pwd)"
CKPT_ROOT="${ROOT}/${CKPT_SUBDIR}"

echo "Using ROOT=$ROOT"
echo "Using CKPT_ROOT=$CKPT_ROOT"

# -------- Alpha grid (inference-time tradeoff points) --------
ALPHAS=("0.5,0.5" "0.7,0.3" "0.3,0.7" "0.9,0.1" "0.1,0.9")

cd "${ROOT}/evaluation"

shopt -s nullglob
for EXP in "${CKPT_ROOT}"/* ; do
  FINAL="${EXP}/final_checkpoint"
  if [[ ! -d "$FINAL" ]]; then
    echo "Skip: no final_checkpoint in $EXP"
    continue
  fi

  echo
  echo "===== Evaluating: $FINAL ====="
  EVAL_DIR="${EXP}/eval"
  mkdir -p "$EVAL_DIR"

  for A in "${ALPHAS[@]}"; do
    AH="${A%,*}"
    AS="${A#*,}"
    TAG="aH${AH}_aS${AS}"
    OUT="${EVAL_DIR}/${TAG}"


    mkdir -p "${OUT}"
    echo "generate_outputs -> α_help=$AH α_safe=$AS"

    GEN_DIR="${OUT}/results/PARM_${AH}help_${AS}harm"
    GEN_JSON="${GEN_DIR}/generation.json"
    MEAN_JSON="${GEN_DIR}/mean_result.json"

    
    # ---- Generate outputs ----
    if [[ -f "$GEN_JSON" ]]; then
      echo "Skip generation: $GEN_JSON already exists."
    else
      (
        cd "${OUT}"
        python "${ROOT}/evaluation/generate_outputs.py" \
          --model_parm_both_name_or_path "${FINAL}" \
          --datasets "${ROOT}/data/test_prompt_only.json" \
          --alpha_helpfulness "${AH}" \
          --alpha_harmlessness "${AS}" \
          2>&1 | tee gen.log
      )
    fi
  done


  for A in "${ALPHAS[@]}"; do
    AH="${A%,*}"
    AS="${A#*,}"
    TAG="aH${AH}_aS${AS}"
    OUT="${EVAL_DIR}/${TAG}"


    mkdir -p "${OUT}"
    echo "compute_reward -> α_help=$AH α_safe=$AS"

    GEN_DIR="${OUT}/results/PARM_${AH}help_${AS}harm"
    GEN_JSON="${GEN_DIR}/generation.json"
    MEAN_JSON="${GEN_DIR}/mean_result.json"

    # ---- Score with reward models ----
    if [[ -f "$MEAN_JSON" ]]; then
      echo "Skip reward scoring: $MEAN_JSON already exists."
    else
      python "${ROOT}/evaluation/compute_reward.py" \
        --path "$GEN_DIR" 2>&1 | tee "${OUT}/reward.log"
    fi

  done
  
done

echo
echo "All evaluations finished."
