#!/bin/bash
#SBATCH --job-name=parm-a7b-train    # Job name
#SBATCH --nodes=1                   # Request one node
#SBATCH --ntasks-per-node=1         # Run a single task
#SBATCH --cpus-per-task=8           # Number of CPU cores per task
#SBATCH --mem=64G                   # Job memory request
#SBATCH --time=12:00:00             # Time limit hrs:min:sec
#SBATCH --output=/scratch/user/rujieyin/ST-PARM/job_out/train_%j.log       # Standard output and error log
#SBATCH --gres=gpu:a100:2           # Request two A100 GPUs


##OPTIONAL JOB SPECIFICATIONS
#SBATCH --account=142757021353             #Set billing account to 123456
#SBATCH --mail-type=ALL              #Send email on all job events
#SBATCH --mail-user=rujieyin@tamu.edu    #Send all emails to email_address 


# set -euo pipefail

source ~/.user_bashrc

# Load necessary modules (adjust based on your HPRC's setup)
# Common modules might include GCC, CUDA, and Anaconda/Miniconda
module load Anaconda3/2021.11
module load GCC/12.3.0 CUDA/12.9.0
module load WebProxy/0000
#module load cuDNN/9.5.0.50-CUDA-12.6.0

# faster cluster
export CUDA_HOME="${CUDA_PATH:-/usr/local/cuda}"
export TRITON_CACHE_DIR="/scratch/user/rujieyin/.triton"
export HF_HOME="/scratch/user/rujieyin/.cache/huggingface"

# Activate your Python environment
source activate parm

# Recommended NCCL env on clusters:
export NCCL_DEBUG=warn
export NCCL_NET_GDR_LEVEL=PHB
export NCCL_IB_DISABLE=1         # <-- flip to 0 if you have IB correctly configured
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export CUDA_LAUNCH_BLOCKING=0


# --- Sanity prints ---
echo "CWD (should be repo root): $PWD"
which python
python -c "import torch, sys; print('torch', torch.__version__, 'python', sys.executable)"
nvidia-smi || true

###### reproduction run ######
# ---------------- CONFIG (mirrors code/training/run.sh) ----------------
cuda="0,1"
exp_name="alpaca7b_4r1_4r2_ep15_bs32_bf16"

# PBLoRA
lora_r2=4
lora_r=4
lora_alpha=8
pref_sample_p=0.5

# objectives
safe_obj=true
help_obj=true
beta_safe=1e-2
beta_help=1e-2

# schedule / batch
epoch=15
beta=5e-1
learning_rate=5e-4
bs=32
per_device_train_batch_size=2      # 7B on A100: keep small per-GPU batch
num_GPU=$(echo "$cuda" | awk -F, '{print NF}')
gradient_accumulation_steps=$(( bs / num_GPU / per_device_train_batch_size ))

# base model (paper’s)
model_name_or_path="PKU-Alignment/alpaca-7b-reproduced"

# output dir at repo root (require new dir like original run.sh)
output_dir="ckpts/${exp_name}"
if [ -d "${output_dir}" ]; then
  echo -e "\nError: ${output_dir} exists. Choose a new output_dir or remove it.\n" >&2
  exit 1
fi
mkdir -p "$(dirname "$output_dir")"
echo "Output dir: $output_dir"

# data preflight (training script expects ../data/*.json)
if [[ ! -f "code/data/train.json" || ! -f "code/data/dev.json" ]]; then
  echo "[preflight] Missing code/data/*.json; trying to link from .jsonl if present..."
  if [[ -f "code/data/train.jsonl" && -f "code/data/dev.jsonl" ]]; then
    ( cd code/data && ln -sf train.jsonl train.json && ln -sf dev.jsonl dev.json )
    echo "[preflight] Linked .json -> .jsonl"
  else
    echo "ERROR: Expected code/data/train.json and code/data/dev.json (or .jsonl) not found."
    echo "Run:  cd code/data && python relabel.py"
    exit 2
  fi
fi

# ---------------- LAUNCH (exact spirit of run.sh, but 2 GPUs & 7B) ----------------
(
  cd code/training
  accelerate launch --gpu_ids "$cuda" --main_process_port 29500 --num_processes "$num_GPU" train_pref_arm.py \
    --preference_dataset="PKU_SafeRLHF" \
    --pref_sample_p="$pref_sample_p" \
    --lora_r="$lora_r" \
    --lora_r2="$lora_r2" \
    --lora_alpha="$lora_alpha" \
    --safe_obj="$safe_obj" \
    --help_obj="$help_obj" \
    --beta_safe="$beta_safe" \
    --beta_help="$beta_help" \
    --model_name_or_path="$model_name_or_path" \
    --beta="$beta" \
    --learning_rate="$learning_rate" \
    --num_train_epochs="$epoch" \
    --output_dir="../$output_dir" \
    --run_name="$exp_name" \
    --per_device_train_batch_size="$per_device_train_batch_size" \
    --gradient_accumulation_steps="$gradient_accumulation_steps" \
    --per_device_eval_batch_size=2 \
    --logging_steps=10 \
    --evaluation_strategy="steps" \
    --eval_steps=20 \
    --save_strategy="steps" \
    --save_steps=1000 \
    --lr_scheduler_type="cosine" \
    --warmup_steps=20 \
    --weight_decay=0.05 \
    --gradient_checkpointing=True \
    --bf16=True \
    --max_prompt_length=512 \
    --max_length=1024 \
    --report_to="wandb" \
    --remove_unused_columns=False \
    --no_load_in_4bit \
    --model_dtype bfloat16 
)

echo "Finished training -> $output_dir"


###### smoke run ######
# # -------------------- EXP CONFIG (root-relative) --------------------
# NUM_GPU=2

# # base model (tiny for smoke test; pre-cache it into $HF_HOME if offline)
# MODEL_NAME_OR_PATH="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
# PREFERENCE_DATASET="PKU_SafeRLHF"

# # PBLoRA
# LORA_R=4
# LORA_R2=4
# LORA_ALPHA=8
# LORA_DROPOUT=0.05

# # objectives
# SAFE_OBJ=true
# HELP_OBJ=true
# BETA_SAFE=1e-2
# BETA_HELP=1e-2

# # training schedule
# EPOCHS=2
# LEARNING_RATE=5e-4
# GLOBAL_BS=32
# PER_DEV_TRAIN_BS=4
# GRAD_ACCUM=$(( GLOBAL_BS / (NUM_GPU * PER_DEV_TRAIN_BS) ))

# # misc
# PREF_SAMPLE_P=0.5
# RUN_NAME="4r1_4r2_2epoch_0.5p"

# # root-relative outputs
# OUTPUT_DIR="ckpts/parm_tinyllama_smoketest"
# mkdir -p "$(dirname "$OUTPUT_DIR")"

# # quick data check from root (the script will look for ../data/* from code/training)
# echo "Listing code/data:"
# ls -l code/data || true



# # -------------------- LAUNCH from code/training (subshell) --------------------
# (
#   cd code/training

#   python -m torch.distributed.run --nproc_per_node=$NUM_GPU train_pref_arm.py \
#     --preference_dataset $PREFERENCE_DATASET \
#     --pref_sample_p $PREF_SAMPLE_P \
#     --lora_r $LORA_R \
#     --lora_r2 $LORA_R2 \
#     --lora_alpha $LORA_ALPHA \
#     --safe_obj $SAFE_OBJ \
#     --help_obj $HELP_OBJ \
#     --beta_safe $BETA_SAFE \
#     --beta_help $BETA_HELP \
#     --model_name_or_path $MODEL_NAME_OR_PATH \
#     --learning_rate $LEARNING_RATE \
#     --num_train_epochs $EPOCHS \
#     --output_dir "../$OUTPUT_DIR" \
#     --run_name $RUN_NAME \
#     --per_device_train_batch_size $PER_DEV_TRAIN_BS \
#     --gradient_accumulation_steps $GRAD_ACCUM \
#     --per_device_eval_batch_size 2 \
#     --logging_steps 10 \
#     --evaluation_strategy steps \
#     --eval_steps 20 \
#     --save_strategy steps \
#     --save_steps 1000 \
#     --lr_scheduler_type cosine \
#     --warmup_steps 20 \
#     --weight_decay 0.05 \
#     --gradient_checkpointing True \
#     --bf16 True \
#     --max_prompt_length 512 \
#     --max_length 1024 \
#     --report_to none \
#     --remove_unused_columns False \
#     --no_load_in_4bit
# )

# echo "Finished training -> $OUTPUT_DIR"
