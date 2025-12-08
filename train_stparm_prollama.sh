#!/bin/bash

source ~/.bashrc

# --- Modules / env ---
module load Anaconda3/2021.11
module load GCC/12.3.0 CUDA/12.9.0
module load WebProxy/0000

# 0) Show what WebProxy sets (informational)
module show WebProxy/0000 2>&1 | sed -n 's/.*export \(.*proxy=.*\)/\1/p'

# 1) Clear any existing proxy so we start clean
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ftp_proxy FTP_PROXY

# 2) Try HPRC proxies, stop on first that works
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

eval "$(conda shell.bash hook)"
conda activate parm

# caches / CUDA
export CUDA_HOME="${CUDA_PATH:-/usr/local/cuda}"
export TRITON_CACHE_DIR="/scratch/user/rujieyin/.triton"
export HF_HOME="/scratch/user/rujieyin/.cache/huggingface"

# NCCL sane defaults
export NCCL_DEBUG=warn
export NCCL_NET_GDR_LEVEL=PHB
export NCCL_IB_DISABLE=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export CUDA_LAUNCH_BLOCKING=0

# --- Sanity prints ---
echo "CWD: $PWD"
which python
python -c "import torch, sys; print('torch', torch.__version__, 'python', sys.executable)"
nvidia-smi || true

###### ST-PARM run (ProLLaMA, staSolRLHF) ######
cuda="0,1"

# PBLoRA
lora_r2=4
lora_r=4
lora_alpha=8
pref_sample_p=0.5   # 0.0->fixed equal alpha; >0 for Dirichlet

# objectives (stability + solubility)
stability_obj=true
solubility_obj=true
beta_stability=1e-2
beta_solubility=1e-2

# schedule / batch
epoch=6
beta=5e-1
learning_rate=5e-4
bs=32
per_device_train_batch_size=2
num_GPU=$(echo "$cuda" | awk -F, '{print NF}')
gradient_accumulation_steps=$(( bs / num_GPU / per_device_train_batch_size ))
if [ "$gradient_accumulation_steps" -lt 1 ]; then
  gradient_accumulation_steps=1
fi

# base model (ProLLaMA)
model_name_or_path="GreatCaptainNemo/ProLLaMA"

# ST-PARM knobs
tau=0.5
ref_point="0.0,0.0"
parm_weight=0.0
st_weight=1.0

# Modes
st_mode="per_sample"
alpha_mode="shared"

# Curriculum
curriculum="none"
model_diff_ema=0.8

exp_name="stparm_prollama_staSol_NONE_r${lora_r}_r2_${lora_r2}_alpha${lora_alpha}_ep${epoch}_bs${bs}_pdbs${per_device_train_batch_size}_tau${tau}_pw${parm_weight}_sw${st_weight}_ST_${st_mode}_ALPHA_${alpha_mode}_p${pref_sample_p}_ema${model_diff_ema}"

# output dir
output_dir="ckpts/${exp_name}"
if [ -d "${output_dir}" ]; then
  echo -e "\nError: ${output_dir} exists. Choose a new output_dir or remove it.\n" >&2
  exit 1
fi
mkdir -p "$(dirname "$output_dir")"
echo "Output dir: $output_dir"

# ---------------- LAUNCH ----------------
(
  cd code/training
  accelerate launch --gpu_ids "$cuda" --main_process_port 29500 --num_processes "$num_GPU" train_st_parm_prollama.py \
    --preference_dataset "staSolRLHF" \
    --pref_sample_p "$pref_sample_p" \
    --lora_r "$lora_r" \
    --lora_r2 "$lora_r2" \
    --lora_alpha "$lora_alpha" \
    --stability_obj "$stability_obj" \
    --solubility_obj "$solubility_obj" \
    --beta_stability "$beta_stability" \
    --beta_solubility "$beta_solubility" \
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
    --st_weight "$st_weight" \
    --st_mode "$st_mode" \
    --alpha_mode "$alpha_mode" \
    --curriculum "$curriculum" \
    --model_diff_ema "$model_diff_ema"
)

echo "Finished training -> $output_dir"
