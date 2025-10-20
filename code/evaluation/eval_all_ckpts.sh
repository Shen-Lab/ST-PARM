#!/usr/bin/env bash
set -euo pipefail


# --- Default values ---
INDEX_ALPHA=""
LEN=""
ROOT_DEFAULT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # .../code
CKPT_SUBDIR_DEFAULT="ckpts"

ROOT="$ROOT_DEFAULT"
CKPT_SUBDIR="$CKPT_SUBDIR_DEFAULT"

# --- Function to print help message ---
print_help() {
  echo "Usage: $0 [--root PATH] [--ckpt-subdir DIR] [--index_alpha INT] [--len INT]"
  echo
  echo "Options:"
  echo "  --root            Path to the code root directory."
  echo "  --ckpt-subdir     Subdirectory for the checkpoint."
  echo "  --index_alpha     The 1-based index of the alpha sub-array to process."
  echo "  --len             The total number of sub-arrays to divide the alphas into."
  echo "  -h, --help        Show this help message."
}

# -------- Arg parsing --------
while [[ $# -gt 0 ]]; do
  key="$1"
  case "$key" in
    --root)
      ROOT="$2"; shift 2 ;;
    --ckpt-subdir)
      CKPT_SUBDIR="$2"; shift 2 ;;
    --index_alpha)
      INDEX_ALPHA="$2"; shift 2 ;;
    --len)
      LEN="$2"; shift 2 ;;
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
ALPHAS_all=("0.5,0.5" "0.6,0.4" "0.4,0.6" "0.7,0.3" "0.3,0.7" "0.8,0.2" "0.2,0.8" "0.9,0.1" "0.1,0.9" "1.0,0.0" "0.0,1.0")
ALPHAS=()

# -------- Logic for selecting alpha subset --------
if [[ -n "$INDEX_ALPHA" && -n "$LEN" ]]; then
    echo "Slicing alpha grid. Total chunks: $LEN, selected chunk index: $INDEX_ALPHA"
    
    total_alphas=${#ALPHAS_all[@]}
    # Calculate chunk size using ceiling division
    chunk_size=$(( (total_alphas + LEN - 1) / LEN ))
    # Calculate the 0-based start index
    start_index=$(( (INDEX_ALPHA) * chunk_size ))
    
    # Slice the main array to get the desired sub-array
    ALPHAS=("${ALPHAS_all[@]:$start_index:$chunk_size}")
else
    echo "No index/length provided. Using all alphas."
    # If index and len are not provided, use the entire array
    ALPHAS=("${ALPHAS_all[@]}")
fi

echo "Using alphas: ${ALPHAS[*]}"


# # -------- Defaults (can be overridden with flags) --------
# ROOT_DEFAULT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # .../code
# CKPT_SUBDIR_DEFAULT="ckpts"

# ROOT="$ROOT_DEFAULT"
# CKPT_SUBDIR="$CKPT_SUBDIR_DEFAULT"

# print_help() {
#   echo "Usage: $0 [--root <PATH_TO_code>] [--ckpt-subdir <subdir_under_root>]"
#   echo "Examples:"
#   echo "  $0 --root /scratch/user/rujieyin/ST-PARM/code --ckpt-subdir ckpts"
#   echo "  $0 --root /scratch/user/rujieyin/ST-PARM/code --ckpt-subdir ckpts_selected"
# }

# # -------- Arg parsing (no here-docs, no arrays in case patterns) --------
# while [[ $# -gt 0 ]]; do
#   key="$1"
#   case "$key" in
#     --root)
#       ROOT="$2"; shift 2 ;;
#     --ckpt-subdir)
#       CKPT_SUBDIR="$2"; shift 2 ;;
#     -h|--help)
#       print_help; exit 0 ;;
#     *)
#       echo "Unknown arg: $1"; print_help; exit 1 ;;
#   esac
# done

# ROOT="$(cd "$ROOT" && pwd)"
# CKPT_ROOT="${ROOT}/${CKPT_SUBDIR}"

# echo "Using ROOT=$ROOT"
# echo "Using CKPT_ROOT=$CKPT_ROOT"

# # -------- Alpha grid (inference-time tradeoff points) --------
# ALPHAS=("0.5,0.5" "0.6,0.4" "0.4,0.6" "0.7,0.3" "0.3,0.7" "0.8,0.2" "0.2,0.8" "0.9,0.1" "0.1,0.9" "1.0,0.0" "0.0,1.0")



# -------- Main loop over experiments --------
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
          --batch_size 16 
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
