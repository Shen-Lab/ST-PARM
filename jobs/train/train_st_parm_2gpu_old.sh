#!/bin/bash
#SBATCH --job-name=stparm-a7b-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/user/rujieyin/ST-PARM/job_out/train_st_parm%j.log
#SBATCH --gres=gpu:a100:2
## OPTIONAL
#SBATCH --account=142757021353
#SBATCH --mail-type=ALL
#SBATCH --mail-user=rujieyin@tamu.edu



# --- Modules / env ---
module load Anaconda3/2021.11
module load GCC/12.3.0 CUDA/12.9.0
module load WebProxy/0000

# robust conda activation in non-interactive shell
eval "$(conda shell.bash hook)"
conda activate parm

# caches / CUDA for faster cluster
export CUDA_HOME="${CUDA_PATH:-/usr/local/cuda}"
export TRITON_CACHE_DIR="/scratch/user/rujieyin/.triton"
export HF_HOME="/scratch/user/rujieyin/.cache/huggingface"
# Uncomment if nodes are offline:
# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1

# NCCL sane defaults
export NCCL_DEBUG=warn
export NCCL_NET_GDR_LEVEL=PHB
export NCCL_IB_DISABLE=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export CUDA_LAUNCH_BLOCKING=0

# --- Sanity prints ---
echo "CWD (repo root expected): $PWD"
which python
python -c "import torch, sys; print('torch', torch.__version__, 'python', sys.executable)"
nvidia-smi || true

###### ST-PARM reproduction run ######
# ---------------- CONFIG (mirrors run.sh; 2xA100) ----------------
cuda="0,1"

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
epoch=2
beta=5e-1
learning_rate=5e-4
bs=32
per_device_train_batch_size=2      # 7B on A100
num_GPU=$(echo "$cuda" | awk -F, '{print NF}')
gradient_accumulation_steps=$(( bs / num_GPU / per_device_train_batch_size ))

# base model
model_name_or_path="PKU-Alignment/alpaca-7b-reproduced"

# ST-PARM knobs
tau=0.5
ref_point="0.0,0.0"       # for 2 objectives (help,safe)
parm_weight=0.0           # <- default to 0 (pure ST-PARM)
st_weight=1.0

exp_name="stparm_a7b_r${lora_r}_r2_${lora_r2}_alpha${lora_alpha}_ep${epoch}_bs${bs}_pdbs${per_device_train_batch_size}_tau${tau}_pw${parm_weight}_sw${st_weight}_bf16"

# output dir
output_dir="ckpts/${exp_name}"
if [ -d "${output_dir}" ]; then
  echo -e "\nError: ${output_dir} exists. Choose a new output_dir or remove it.\n" >&2
  exit 1
fi
mkdir -p "$(dirname "$output_dir")"
echo "Output dir: $output_dir"




# ---------------- LAUNCH (accelerate; runs from code/training) ----------------
(
  cd code/training
  accelerate launch --gpu_ids "$cuda" --main_process_port 29500 --num_processes "$num_GPU" train_st_parm.py \
    --preference_dataset "PKU_SafeRLHF" \
    --pref_sample_p "$pref_sample_p" \
    --lora_r "$lora_r" \
    --lora_r2 "$lora_r2" \
    --lora_alpha "$lora_alpha" \
    --safe_obj "$safe_obj" \
    --help_obj "$help_obj" \
    --beta_safe "$beta_safe" \
    --beta_help "$beta_help" \
    --model_name_or_path "$model_name_or_path" \
    --beta "$beta" \
    --learning_rate "$learning_rate" \
    --num_train_epochs "$epoch" \
    --output_dir "../$output_dir" \
    --run_name "$exp_name" \
    --per_device_train_batch_size "$per_device_train_batch_size" \
    --gradient_accumulation_steps "$gradient_accumulation_steps" \
    --per_device_eval_batch_size 2 \
    --logging_steps 10 \
    --evaluation_strategy steps \
    --eval_steps 20 \
    --save_strategy steps \
    --save_steps 1000 \
    --lr_scheduler_type cosine \
    --warmup_steps 20 \
    --weight_decay 0.05 \
    --gradient_checkpointing True \
    --bf16 True \
    --max_prompt_length 512 \
    --max_length 1024 \
    --report_to wandb \
    --remove_unused_columns False \
    --no_load_in_4bit \
    --model_dtype bfloat16 \
    --tau "$tau" \
    --ref_point "$ref_point" \
    --parm_weight "$parm_weight" \
    --st_weight "$st_weight"
)

echo "Finished training -> $output_dir"