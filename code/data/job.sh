#!/bin/bash

#------------------------------------------------------------------
# SLURM Directives
#------------------------------------------------------------------
#SBATCH --job-name=score_dataset    # Job name
#SBATCH --nodes=1                   # Request one node
#SBATCH --ntasks-per-node=1         # Run a single task
#SBATCH --cpus-per-task=8           # Number of CPU cores per task
#SBATCH --mem=64G                   # Job memory request
#SBATCH --time=02:00:00             # Time limit hrs:min:sec
#SBATCH --output=/scratch/user/rujieyin/ST-PARM/code/data/score_%j.log       # Standard output and error log
#SBATCH --gres=gpu:a100:2           # Request two A100 GPUs


##OPTIONAL JOB SPECIFICATIONS
#SBATCH --account=132757027032             #Set billing account to 123456
#SBATCH --mail-type=ALL              #Send email on all job events
#SBATCH --mail-user=rujieyin@tamu.edu    #Send all emails to email_address 

#------------------------------------------------------------------
# Job Execution
#------------------------------------------------------------------


source ~/.user_bashrc

# Load necessary modules (adjust based on your HPRC's setup)
# Common modules might include GCC, CUDA, and Anaconda/Miniconda
module load Anaconda3/2021.11
module load GCC/12.3.0 CUDA/12.9.0
module load WebProxy/0000
# module load cuDNN/9.5.0.50-CUDA-12.6.0

# Activate your Python environment
# Replace 'your_env_name' with the actual name of your conda environment
source activate parm

echo "Starting dataset scoring..."

# Run the parallelized Python script
python /scratch/user/rujieyin/ST-PARM/code/data/score_dataset_parallel.py

echo "Job finished."
