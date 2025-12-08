#!/bin/bash
#SBATCH --job-name=stparm-reg-prollama-GFP
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1          # 1 launcher task per node
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:2            # 2 GPUs per node
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=./ST-PARM/job_out/stparm_prollama_GFP_reg_%j.log


CONDA_ENV=parm
CONDA_PYTHON=    #{ROOT}/.conda/envs/parm/bin/python

#################### TRAINING CONFIG ####################
NUM_NODES=${SLURM_NNODES}        # 4
GPUS_PER_NODE=2                  # 2 GPUs per node
WORLD_SIZE=$(( NUM_NODES * GPUS_PER_NODE ))   # 8 total ranks

# global batch math
bs=32
per_device_train_batch_size=2
gradient_accumulation_steps=$(( bs / WORLD_SIZE / per_device_train_batch_size ))
if [ "$gradient_accumulation_steps" -lt 1 ]; then
  gradient_accumulation_steps=1
fi

# experiment knobs
lora_r2=4
lora_r=4
lora_alpha=8
pref_sample_p=0.5 #########0.5

stability_obj=true
GFP_obj=true
beta_stability=1e-2
beta_GFP=1e-2


score_regularization=true
lambda_score_reg=-1 # -1 is no normalization (default)

epoch=2 ###########2
beta=5e-1
learning_rate=5e-5 ######5e-4

model_name_or_path="$PWD/prollama-gfp/ProLLaMA-GFP-merged"

tau=0.5
ref_point="0.0,0.0"
parm_weight=0.0
st_weight=1.0
st_mode="per_sample"
alpha_mode="shared"

curriculum="none"
model_diff_ema=0.8

exp_name="stparm_prollama_GFP_NONE_r${lora_r}_r2_${lora_r2}_alpha${lora_alpha}_ep${epoch}_bs${bs}_learning_rate${learning_rate}_pdbs${per_device_train_batch_size}_tau${tau}_pw${parm_weight}_sw${st_weight}_ST_${st_mode}_ALPHA_${alpha_mode}_p${pref_sample_p}_ema${model_diff_ema}_crossCluster_reg_${lambda_score_reg}"

output_dir="ckpts/${exp_name}"

# create/check output dir only once (node 0)
if [ "${SLURM_NODEID}" = "0" ]; then
  if [ -d "${output_dir}" ]; then
    echo -e "\nError: ${output_dir} exists. Choose a new output_dir or remove it.\n" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$output_dir")"
  echo "Output dir: $output_dir"
fi

#################### DISTRIBUTED ENV ####################
# MASTER_ADDR = first host in the allocation
MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
MASTER_PORT=29500

export NCCL_DEBUG=warn
export NCCL_NET_GDR_LEVEL=PHB
export NCCL_IB_DISABLE=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export CUDA_LAUNCH_BLOCKING=0

echo "SLURM_JOBID: $SLURM_JOB_ID"
echo "SLURM_NODEID: $SLURM_NODEID / (this node_rank)"
echo "SLURM_NNODES: $SLURM_NNODES"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "CWD: $PWD"
echo "Using conda env: $CONDA_ENV ($CONDA_PYTHON)"

nvidia-smi || true

#################### LAUNCH VIA SRUN ####################
# Key trick:
# - We call srun again with *the same allocation*, but now tell it to spawn one task per node (which we already asked for),
#   and inside each task we run torchrun WITH VARIABLES EVALUATED PER NODE.
#
# - We use single quotes 'EOF' style around the bash -c payload, but we re-export the variables we want INSIDE that block
#   so each node sees its correct SLURM_NODEID, etc.

srun --ntasks=${NUM_NODES} --ntasks-per-node=1 bash -c '
  set -euo pipefail

  echo "[Node ${SLURM_NODEID}] launching torchrun with node_rank=${SLURM_NODEID}"

  cd /scratch/user/rujieyin/ST-PARM/code/training

  conda run -n '"$CONDA_ENV"' torchrun \
    --nnodes '"$NUM_NODES"' \
    --nproc_per_node '"$GPUS_PER_NODE"' \
    --node_rank ${SLURM_NODEID} \
    --master_addr '"$MASTER_ADDR"' \
    --master_port '"$MASTER_PORT"' \
    train_st_parm_prollama.py \
      --preference_dataset GFP_RLHF \
      --pref_sample_p '"$pref_sample_p"' \
      --lora_r '"$lora_r"' \
      --lora_r2 '"$lora_r2"' \
      --lora_alpha '"$lora_alpha"' \
      --stability_obj '"$stability_obj"' \
      --GFP_obj '"$GFP_obj"' \
      --beta_stability '"$beta_stability"' \
      --beta_GFP '"$beta_GFP"' \
      --model_name_or_path '"$model_name_or_path"' \
      --beta '"$beta"' \
      --learning_rate '"$learning_rate"' \
      --num_train_epochs '"$epoch"' \
      --output_dir ../'"$output_dir"' \
      --run_name '"$exp_name"' \
      --per_device_train_batch_size '"$per_device_train_batch_size"' \
      --gradient_accumulation_steps '"$gradient_accumulation_steps"' \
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
      --tau '"$tau"' \
      --ref_point '"$ref_point"' \
      --parm_weight '"$parm_weight"' \
      --st_weight '"$st_weight"' \
      --st_mode '"$st_mode"' \
      --alpha_mode '"$alpha_mode"' \
      --curriculum '"$curriculum"' \
      --model_diff_ema '"$model_diff_ema"' \
      --score_regularization '"$score_regularization"' \
      --lambda_score_reg '"$lambda_score_reg"'
'

echo "Job done: $output_dir"
