#!/bin/bash

fld=ckpts_sele3
# ckpts_dir=stparm_prollama_GFP_NONE_r4_r2_4_alpha8_ep2_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_reg_-1
# ckpts_dir=stparm_prollama_GFP_NONE_r4_r2_4_alpha8_ep2_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_inCluster_reg_-1
# ckpts_dir=stparm_prollama_GFP_NONE_r4_r2_4_alpha8_ep2_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_inCluster
# ckpts_dir=stparm_prollama_GFP_NONE_r4_r2_4_alpha8_ep2_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_random_reg_-1
# ckpts_dir=stparm_prollama_GFP_NONE_r4_r2_4_alpha8_ep2_bs32_learning_rate5e-5_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_crossCluster_reg_-1

# ckpts_dir=parm_prollama_GFP_r4_r2_4_alpha8_ep2_bs32_pdbs2_p0.5_inCluster

ckpts_dir=stparm_prollama_staSolAff_NONE_r4_r2_4_alpha8_ep3_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_reg_-1

# remove the file link in the folder; not the folder itself
rm code/$fld/*

# create a symbolic link to the checkpoint directory
ln -s /scratch/user/rujieyin/ST-PARM/code/ckpts/$ckpts_dir /scratch/user/rujieyin/ST-PARM/code/$fld/

# find the line in file /scratch/user/rujieyin/ST-PARM/jobs/test/GFP/eval_all_ckpts_GFP.sh containing CKPT_SUBDIR="ckpts_sele and replace it to CKPT_SUBDIR="$fld"
# sed -i "/CKPT_SUBDIR=\"ckpts_sele/c\CKPT_SUBDIR=\"${fld}\"" /scratch/user/rujieyin/ST-PARM/jobs/test/GFP/eval_all_ckpts_GFP.sh
sed -i "/CKPT_SUBDIR=\"ckpts_sele/c\CKPT_SUBDIR=\"${fld}\"" /scratch/user/rujieyin/ST-PARM/jobs/test/eval_all_ckpts_protein.sh
# sed -i "/CKPT_SUBDIR=\"ckpts_sele/c\CKPT_SUBDIR=\"${fld}\"" /scratch/user/rujieyin/ST-PARM/jobs/test/eval_all_ckpts.sh