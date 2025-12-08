# code/training/train_st_parm_prollama.py
'''
adapted from trl/examples/research_projects/stack_llama_2/scripts/dpo_llama2.py

'''
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, List
import torch
from accelerate import Accelerator
from datasets import Dataset, load_dataset
from peft import PBLoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOTrainer, DPOConfig
from trl.commands.cli_utils import TrlParser


# This ensures we get the same fields the base trainer expects.
from train_pref_arm import ARMConfig as PrefARMConfig  # <-- critical change

# ST-PARM trainer
from st_parm_trainer import STParmTrainer


#from curriculum import AlternatingBatchSampler, compute_data_ranking

from curriculum import (
    # ProgressiveBinnedAlternatingBatchSampler,
    GaussianBinnedAlternatingBatchSampler,
    DistributedAlternatingBatchSampler,   # used internally by trainer
    compute_data_ranking
)



import wandb
# wandb.init(mode="disabled")



@dataclass
class ScriptArguments:
    """
    The arguments for the DPO/ARM training script.

    NOTE: other training arguments, such as learning rate and beta, should be set in the command line.
    They are included in DPOConfig, not here. ScriptArguments below are arguments that are not included in DPOConfig.
    """
    # used by DPO or ARM
    # algorithm: Optional[str] = field(default="arm", metadata={"help": "algorithm to use [dpo, arm]"})
    # [!!!]
    score_regularization: Optional[bool] = field(
        default=False, metadata={"help": "whether to use score regularization"})

    lambda_score_reg: Optional[float] = field(default=-1, metadata={"help": "the lambda for score regularization; if -1, use no normalization"})
    
    
    model_name_or_path: Optional[str] = field(
        default="GreatCaptainNemo/ProLLaMA",   # [CHANGED] default to ProLLaMA
        metadata={"help": "HF model name or path (e.g., GreatCaptainNemo/ProLLaMA)"},
    )
    
    
    # dataset
    preference_dataset: Optional[str] = field(
        default="staSolRLHF", metadata={"help": "choose preference dataset [staSolRLHF, staSolAffRLHF, GFP_RLHF]"},
    )

    # training
    optimizer_type: Optional[str] = field(default="paged_adamw_32bit", metadata={"help": "the optimizer type"})

    # model
    lora_alpha: Optional[float] = field(default=16, metadata={"help": "the lora alpha parameter"})
    lora_dropout: Optional[float] = field(default=0.05, metadata={"help": "the lora dropout parameter"})
    lora_r: Optional[int] = field(default=8, metadata={"help": "the lora r parameter"})
    lora_r2: Optional[int] = field(default=8, metadata={"help": "for mixlora only"})

    load_in_4bit: Optional[bool] = field(default=True, metadata={"help": "whether to load the model in 4bit"})
    model_dtype: Optional[str] = field(
        default="float16", metadata={"help": "model_dtype[float16, bfloat16, float] for loading."}
    )

    # others
    sanity_check: Optional[bool] = field(default=False, metadata={"help": "only train on 1000 samples"})
    ignore_bias_buffers: Optional[bool] = field(
        default=False,
        metadata={
            "help": "fix for DDP issues with LM bias/mask buffers - invalid scalar type,`inplace operation. See"
            "https://github.com/huggingface/transformers/issues/22482#issuecomment-1595790992"
        },
    )

    data_choice: Optional[str] = field(default="crossCluster", metadata={"help": "which data to use [crossCluster, inCluster, synthetic, random]"})

    # # synthetic dataset usage
    # synthetic_data: Optional[bool] = field(default=False, metadata={"help": "whether to use synthetic dataset."})

    
    # tasks
    stability_obj: Optional[bool] = field(default=True, metadata={"help": ""})
    solubility_obj: Optional[bool] = field(default=True, metadata={"help": ""})
    affinity_obj: Optional[bool] = field(default=False, metadata={"help": ""})
    GFP_obj: Optional[bool] = field(default=False, metadata={"help": ""})
    
    # beta in loss
    beta_stability: Optional[float] = field(default=0.5, metadata={"help": ""})
    beta_solubility: Optional[float] = field(default=0.5, metadata={"help": ""})
    beta_affinity: Optional[float] = field(default=0.5, metadata={"help": ""})
    beta_GFP: Optional[float] = field(default=0.5, metadata={"help": ""})
    
    #
    pref_sample_p: Optional[float] = field(default=1.0, metadata={"help": ""})
    
    curriculum: Optional[str] = field(default="none", metadata={"help": "none | data | model | both"})
    model_diff_ema: Optional[float] = field(default=0.8, metadata={"help": "EMA factor for model difficulty [0..1]."})

# [!!!]
# def get_staSolRLHF(
#     dataset_name: str,
#     sanity_check: bool = False,
#     num_proc=4,
#     obj_key=None,
#     synthetic_data=False
# ):
#     if synthetic_data:
#         train_dataset = load_dataset("json", data_files='../data/train_staSol_synth.json', 
#                 split='train', num_proc=num_proc)
#         test_dataset = load_dataset("json", data_files='../data/dev_staSol_synth.json', 
#                 split='train', num_proc=num_proc)
#     else:
#         train_dataset = load_dataset("json", data_files='../data/train_staSol.json', 
#                 split='train', num_proc=num_proc)
#         test_dataset = load_dataset("json", data_files='../data/dev_staSol.json', 
#                 split='train', num_proc=num_proc)
#     original_columns = train_dataset.column_names

#     if sanity_check:
#         train_dataset = train_dataset.select(range(min(len(train_dataset), 1000)))
        
#     def make_prompt(superfamily: str) -> str:
#         sf = str(superfamily) if superfamily is not None else "Unknown"
#         return f"[Generate by superfamily] Superfamily=<{sf}>"
    
    
#     def wrap_seq(s: str) -> str:
#         # ProLLaMA expects the continuation field as "Seq=<...>"
#         return f"Seq=<{str(s)}>"

    
#     def _to_float(x):
#         # tolerate int/str; cast to float
#         return float(x)
        
#     def build_row(sample, obj_key) -> Dict[str, object]:
#         s1 = sample.get("seq0", "")
#         s2 = sample.get("seq1", "")
#         superfamily = sample.get("Superfamily", "Unknown")

#         # Preferred index per objective (0 or 1)
#         stab_best = int(sample.get("stabler_seq_id"))
#         solu_best = int(sample.get("solubler_seq_id"))

#         # Multi-objective labels (filtered by obj_key if provided)
#         all_labels = {
#             "stability": stab_best,
#             "solubility": solu_best,
#         }
#         labels = {k: all_labels[k] for k in obj_key}

#         # Scores for each candidate
#         stability_score_0 = _to_float(sample.get("stability_score_0"))
#         stability_score_1 = _to_float(sample.get("stability_score_1"))
#         solubility_score_0 = _to_float(sample.get("solubility_score_0"))
#         solubility_score_1 = _to_float(sample.get("solubility_score_1"))

#         return {
#             "prompt": make_prompt(superfamily),
#             "chosen": wrap_seq(s1),
#             "rejected": wrap_seq(s2),
#             "labels": labels,
#             "stability_score_0": stability_score_0,
#             "stability_score_1": stability_score_1,
#             "solubility_score_0": solubility_score_0,
#             "solubility_score_1": solubility_score_1,
#         }

#     map_fn = lambda x: build_row(x, obj_key)
    
    
    
#     # need to set batched=False because map_fn can only be applied to a single sample
#     return train_dataset.map(
#         map_fn,
#         batched=False, 
#         num_proc=num_proc,
#         remove_columns=original_columns,
#     ), test_dataset.map(
#         map_fn,
#         batched=False,
#         num_proc=num_proc,
#         remove_columns=original_columns,
#     )


def get_staSolRLHF(
    dataset_name: str,
    sanity_check: bool = False,
    num_proc=4,
    obj_key=None,
    data_choice='crossCluster',
    normalize=-1,
):
    # --- Load the datasets ---
    if data_choice == 'synthetic':
        train_dataset = load_dataset(
            "json", data_files="../data/train_staSol_synth.json",
            split="train", num_proc=num_proc
        )
        test_dataset = load_dataset(
            "json", data_files="../data/dev_staSol_synth.json",
            split="train", num_proc=num_proc
        )
    elif data_choice == 'crossCluster':
        train_dataset = load_dataset(
            "json", data_files="../data/train_staSol.json",
            split="train", num_proc=num_proc
        )
        test_dataset = load_dataset(
            "json", data_files="../data/dev_staSol.json",
            split="train", num_proc=num_proc
        )
    elif data_choice == 'inCluster':
        train_dataset = load_dataset(
            "json", data_files="../data/train_staSol_insideCluster.json",
            split="train", num_proc=num_proc
        )
        test_dataset = load_dataset(
            "json", data_files="../data/dev_staSol.json",
            split="train", num_proc=num_proc
        )

    original_columns = train_dataset.column_names

    if sanity_check:
        train_dataset = train_dataset.select(range(min(len(train_dataset), 1000)))

    # --- Helper functions ---
    def make_prompt(superfamily: str) -> str:
        sf = str(superfamily) if superfamily is not None else "Unknown"
        return f"[Generate by superfamily] Superfamily=<{sf}>"

    def wrap_seq(s: str) -> str:
        return f"Seq=<{str(s)}>"

    def _to_float(x):
        return float(x)

    # --- Construct a single formatted row ---
    def build_row(sample, obj_key) -> Dict[str, object]:
        s1 = sample.get("seq0", "")
        s2 = sample.get("seq1", "")
        superfamily = sample.get("Superfamily", "Unknown")

        stab_best = int(sample.get("stabler_seq_id"))
        solu_best = int(sample.get("solubler_seq_id"))

        all_labels = {
            "stability": stab_best,
            "solubility": solu_best,
        }
        labels = {k: all_labels[k] for k in obj_key}

        stability_score_0 = _to_float(sample.get("stability_score_0"))
        stability_score_1 = _to_float(sample.get("stability_score_1"))
        solubility_score_0 = _to_float(sample.get("solubility_score_0"))
        solubility_score_1 = _to_float(sample.get("solubility_score_1"))

        return {
            "prompt": make_prompt(superfamily),
            "chosen": wrap_seq(s1),
            "rejected": wrap_seq(s2),
            "labels": labels,
            "stability_score_0": stability_score_0,
            "stability_score_1": stability_score_1,
            "solubility_score_0": solubility_score_0,
            "solubility_score_1": solubility_score_1,
        }
    

    # --- Map raw scores first ---
    mapped_train = train_dataset.map(
        lambda x: build_row(x, obj_key),
        batched=False,
        num_proc=num_proc,
        remove_columns=original_columns,
    )
    mapped_test = test_dataset.map(
        lambda x: build_row(x, obj_key),
        batched=False,
        num_proc=num_proc,
        remove_columns=original_columns,
    )

    if normalize < 0:
        return mapped_train, mapped_test

    # --- Compute global min & max for each objective ---
    all_stability_scores = (
        mapped_train["stability_score_0"] + mapped_train["stability_score_1"] +
        mapped_test["stability_score_0"] + mapped_test["stability_score_1"]
    )
    all_solubility_scores = (
        mapped_train["solubility_score_0"] + mapped_train["solubility_score_1"] +
        mapped_test["solubility_score_0"] + mapped_test["solubility_score_1"]
    )

    min_stab, max_stab = min(all_stability_scores), max(all_stability_scores)
    min_solu, max_solu = min(all_solubility_scores), max(all_solubility_scores)

    # --- Normalize each sample ---
    def normalize_scores(sample):
        def norm(x, min_v, max_v):
            return (x - min_v) / (max_v - min_v) if max_v != min_v else 0.0

        sample["stability_score_0"] = norm(sample["stability_score_0"], min_stab, max_stab)
        sample["stability_score_1"] = norm(sample["stability_score_1"], min_stab, max_stab)
        sample["solubility_score_0"] = norm(sample["solubility_score_0"], min_solu, max_solu)
        sample["solubility_score_1"] = norm(sample["solubility_score_1"], min_solu, max_solu)
        return sample

    mapped_train = mapped_train.map(normalize_scores, batched=False, num_proc=num_proc)
    mapped_test = mapped_test.map(normalize_scores, batched=False, num_proc=num_proc)

    return mapped_train, mapped_test

def get_staSolAffRLHF(
    dataset_name: str,
    sanity_check: bool = False,
    num_proc=4,
    obj_key=None,
    data_choice='crossCluster',
    normalize=-1,
):
    # --- Load the datasets ---
    if data_choice == 'crossCluster':
        train_dataset = load_dataset(
            "json", data_files="../data/train_staSolAff.json",
            split="train", num_proc=num_proc
        )
        test_dataset = load_dataset(
            "json", data_files="../data/dev_staSolAff.json",
            split="train", num_proc=num_proc
        )
    else:
        raise ValueError(f"Invalid data_choice: {data_choice}")

    original_columns = train_dataset.column_names

    if sanity_check:
        train_dataset = train_dataset.select(range(min(len(train_dataset), 1000)))

    # --- Helper functions ---
    def make_prompt(superfamily: str) -> str:
        sf = str(superfamily) if superfamily is not None else "Unknown"
        return f"[Generate by superfamily] Superfamily=<{sf}>"

    def wrap_seq(s: str) -> str:
        return f"Seq=<{str(s)}>"

    def _to_float(x):
        return float(x)

    # --- Construct a single formatted row ---
    def build_row(sample, obj_key) -> Dict[str, object]:
        s1 = sample.get("seq0", "")
        s2 = sample.get("seq1", "")
        superfamily = sample.get("Superfamily", "Unknown")

        stab_best = int(sample.get("stabler_seq_id"))
        solu_best = int(sample.get("solubler_seq_id"))
        aff_best = int(sample.get("affinity_better_seq_id"))

        all_labels = {
            "stability": stab_best,
            "solubility": solu_best,
            "affinity": aff_best,
        }
        labels = {k: all_labels[k] for k in obj_key}

        stability_score_0 = _to_float(sample.get("stability_score_0"))
        stability_score_1 = _to_float(sample.get("stability_score_1"))
        solubility_score_0 = _to_float(sample.get("solubility_score_0"))
        solubility_score_1 = _to_float(sample.get("solubility_score_1"))
        affinity_score_0 = _to_float(sample.get("affinity_score_0"))
        affinity_score_1 = _to_float(sample.get("affinity_score_1"))

        return {
            "prompt": make_prompt(superfamily),
            "chosen": wrap_seq(s1),
            "rejected": wrap_seq(s2),
            "labels": labels,
            "stability_score_0": stability_score_0,
            "stability_score_1": stability_score_1,
            "solubility_score_0": solubility_score_0,
            "solubility_score_1": solubility_score_1,
            "affinity_score_0": affinity_score_0,
            "affinity_score_1": affinity_score_1,
        }
    

    # --- Map raw scores first ---
    mapped_train = train_dataset.map(
        lambda x: build_row(x, obj_key),
        batched=False,
        num_proc=num_proc,
        remove_columns=original_columns,
    )
    mapped_test = test_dataset.map(
        lambda x: build_row(x, obj_key),
        batched=False,
        num_proc=num_proc,
        remove_columns=original_columns,
    )

    if normalize < 0:
        return mapped_train, mapped_test

    # --- Compute global min & max for each objective ---
    all_stability_scores = (
        mapped_train["stability_score_0"] + mapped_train["stability_score_1"] +
        mapped_test["stability_score_0"] + mapped_test["stability_score_1"]
    )
    all_solubility_scores = (
        mapped_train["solubility_score_0"] + mapped_train["solubility_score_1"] +
        mapped_test["solubility_score_0"] + mapped_test["solubility_score_1"]
    )
    all_affinity_scores = (
        mapped_train["affinity_score_0"] + mapped_train["affinity_score_1"] +
        mapped_test["affinity_score_0"] + mapped_test["affinity_score_1"]
    )

    min_stab, max_stab = min(all_stability_scores), max(all_stability_scores)
    min_solu, max_solu = min(all_solubility_scores), max(all_solubility_scores)
    min_aff, max_aff = min(all_affinity_scores), max(all_affinity_scores)

    # --- Normalize each sample ---
    def normalize_scores(sample):
        def norm(x, min_v, max_v):
            return (x - min_v) / (max_v - min_v) if max_v != min_v else 0.0

        sample["stability_score_0"] = norm(sample["stability_score_0"], min_stab, max_stab)
        sample["stability_score_1"] = norm(sample["stability_score_1"], min_stab, max_stab)
        sample["solubility_score_0"] = norm(sample["solubility_score_0"], min_solu, max_solu)
        sample["solubility_score_1"] = norm(sample["solubility_score_1"], min_solu, max_solu)
        sample["affinity_score_0"] = norm(sample["affinity_score_0"], min_aff, max_aff)
        sample["affinity_score_1"] = norm(sample["affinity_score_1"], min_aff, max_aff)
        return sample

    mapped_train = mapped_train.map(normalize_scores, batched=False, num_proc=num_proc)
    mapped_test = mapped_test.map(normalize_scores, batched=False, num_proc=num_proc)

    return mapped_train, mapped_test

def get_GFP_RLHF(
    dataset_name: str,
    sanity_check: bool = False,
    num_proc=4,
    obj_key=None,
    data_choice='crossCluster',
    normalize=-1,
):
    # --- Load the datasets ---
    if data_choice == 'crossCluster':
        train_dataset = load_dataset(
            "json", data_files="../data/train_GFP.json",
            split="train", num_proc=num_proc
        )
        test_dataset = load_dataset(
            "json", data_files="../data/dev_GFP.json",
            split="train", num_proc=num_proc
        )
    elif data_choice == 'inCluster':
        train_dataset = load_dataset(
            "json", data_files="../data/train_GFP_insideCluster.json",
            split="train", num_proc=num_proc
        )
        test_dataset = load_dataset(
            "json", data_files="../data/dev_GFP.json",
            split="train", num_proc=num_proc
        )
    elif data_choice == 'random':
        train_dataset = load_dataset(
            "json", data_files="../data/train_GFP_random.json",
            split="train", num_proc=num_proc
        )
        test_dataset = load_dataset(
            "json", data_files="../data/dev_GFP.json",
            split="train", num_proc=num_proc
        )

    original_columns = train_dataset.column_names

    if sanity_check:
        train_dataset = train_dataset.select(range(min(len(train_dataset), 1000)))

    # --- Helper functions ---
    def make_prompt(superfamily: str) -> str:
        sf = str(superfamily) if superfamily is not None else "Unknown"
        return f"[Generate by superfamily] Superfamily=<{sf}>"

    def wrap_seq(s: str) -> str:
        return f"Seq=<{str(s)}>"

    def _to_float(x):
        return float(x)

    # --- Construct a single formatted row ---
    def build_row(sample, obj_key) -> Dict[str, object]:
        s1 = sample.get("seq0", "")
        s2 = sample.get("seq1", "")
        superfamily = sample.get("Superfamily", "Unknown")

        stab_best = int(sample.get("stabler_seq_id"))
        GFP_best = int(sample.get("brighter_seq_id"))

        all_labels = {
            "stability": stab_best,
            "GFP": GFP_best,
        }
        labels = {k: all_labels[k] for k in obj_key}

        stability_score_0 = _to_float(sample.get("stability_score_0"))
        stability_score_1 = _to_float(sample.get("stability_score_1"))
        GFP_score_0 = _to_float(sample.get("GFP_score_0"))
        GFP_score_1 = _to_float(sample.get("GFP_score_1"))

        return {
            "prompt": make_prompt(superfamily),
            "chosen": wrap_seq(s1),
            "rejected": wrap_seq(s2),
            "labels": labels,
            "stability_score_0": stability_score_0,
            "stability_score_1": stability_score_1,
            "GFP_score_0": GFP_score_0,
            "GFP_score_1": GFP_score_1,
        }

    # --- Map raw scores first ---
    mapped_train = train_dataset.map(
        lambda x: build_row(x, obj_key),
        batched=False,
        num_proc=num_proc,
        remove_columns=original_columns,
    )
    mapped_test = test_dataset.map(
        lambda x: build_row(x, obj_key),
        batched=False,
        num_proc=num_proc,
        remove_columns=original_columns,
    )

    if normalize < 0:
        return mapped_train, mapped_test
    
    # --- Compute global min & max for each objective ---
    all_stability_scores = (
        mapped_train["stability_score_0"] + mapped_train["stability_score_1"] +
        mapped_test["stability_score_0"] + mapped_test["stability_score_1"]
    )
    all_GFP_scores = (
        mapped_train["GFP_score_0"] + mapped_train["GFP_score_1"] +
        mapped_test["GFP_score_0"] + mapped_test["GFP_score_1"]
    )

    min_stab, max_stab = min(all_stability_scores), max(all_stability_scores)
    min_GFP, max_GFP = min(all_GFP_scores), max(all_GFP_scores)

    # --- Normalize each sample ---
    def normalize_scores(sample):
        def norm(x, min_v, max_v):
            return (x - min_v) / (max_v - min_v) if max_v != min_v else 0.0

        sample["stability_score_0"] = norm(sample["stability_score_0"], min_stab, max_stab)
        sample["stability_score_1"] = norm(sample["stability_score_1"], min_stab, max_stab)
        sample["GFP_score_0"] = norm(sample["GFP_score_0"], min_GFP, max_GFP)
        sample["GFP_score_1"] = norm(sample["GFP_score_1"], min_GFP, max_GFP)
        return sample

    mapped_train = mapped_train.map(normalize_scores, batched=False, num_proc=num_proc)
    mapped_test = mapped_test.map(normalize_scores, batched=False, num_proc=num_proc)

    return mapped_train, mapped_test

@dataclass
class STArgs:
    tau: float = field(default=0.5, metadata={"help": "Smoothing τ for Smooth Tchebycheff."})
    ref_point: Optional[str] = field(default=None, metadata={"help": "Comma-separated z vector, e.g. '0.0,0.0'."})
    parm_weight: float = field(default=0.0, metadata={"help": "Weight on original PARM (linear) loss."})
    st_weight: float = field(default=1.0, metadata={"help": "Weight on ST-PARM loss."})
    st_mode: str = field(default="batch", metadata={"help": "ST aggregation mode: 'batch' (aggregate then ST) or 'per_sample' (ST per sample then mean)."})
    alpha_mode: str = field(default="shared", metadata={"help": "Alpha sampling: 'shared' (one α for batch) or 'per_sample' (one α per sample)."})


if __name__ == "__main__":

    parser = TrlParser((ScriptArguments, PrefARMConfig, STArgs))
    script_args, training_args, st_args = parser.parse_args_and_config()

    # initialize wandb
    global_rank = int(os.environ.get("RANK", "0"))

    if global_rank == 0:
        wandb.init(project="parm", name=training_args.run_name, mode="online") #mode="offline") #############
    else:
        os.environ["WANDB_MODE"] = "disabled"

    print(f'\nPreference dataset: {script_args.preference_dataset}\n')

    training_args.gradient_checkpointing_kwargs={"use_reentrant": False} # this is necessary due to https://github.com/huggingface/trl/issues/480

    # assert script_args.algorithm in ["dpo", "arm"], "algorithm must be either dpo or arm"
    if training_args.gamma > 0:
        assert training_args.loss_type == "sigmoid", "gamma (the target_reward_margin) is only supported for sigmoid loss."

    set_seed(training_args.seed)

    # 1. Load the preference dataset
    if script_args.preference_dataset in ["staSolRLHF"]:
        training_args.obj_key, training_args.beta_obj = [], []
        if script_args.stability_obj:
            training_args.obj_key.append('stability')
            training_args.beta_obj.append(script_args.beta_stability)
        if script_args.solubility_obj:
            training_args.obj_key.append('solubility')
            training_args.beta_obj.append(script_args.beta_solubility)
        train_dataset, eval_dataset = get_staSolRLHF(dataset_name=script_args.preference_dataset, sanity_check=script_args.sanity_check, obj_key=training_args.obj_key, data_choice=script_args.data_choice, normalize=script_args.lambda_score_reg)
    
    elif script_args.preference_dataset in ["staSolAffRLHF"]:
        training_args.obj_key, training_args.beta_obj = [], []
        if script_args.stability_obj:
            training_args.obj_key.append('stability')
            training_args.beta_obj.append(script_args.beta_stability)
        if script_args.solubility_obj:
            training_args.obj_key.append('solubility')
            training_args.beta_obj.append(script_args.beta_solubility)
        if script_args.affinity_obj:
            training_args.obj_key.append('affinity')
            training_args.beta_obj.append(script_args.beta_affinity)
        train_dataset, eval_dataset = get_staSolAffRLHF(dataset_name=script_args.preference_dataset, sanity_check=script_args.sanity_check, obj_key=training_args.obj_key, data_choice=script_args.data_choice, normalize=script_args.lambda_score_reg)

    elif script_args.preference_dataset in ["GFP_RLHF"]:
        training_args.obj_key, training_args.beta_obj = [], []
        if script_args.stability_obj:
            training_args.obj_key.append('stability')
            training_args.beta_obj.append(script_args.beta_stability)
        if script_args.GFP_obj:
            training_args.obj_key.append('GFP')
            training_args.beta_obj.append(script_args.beta_GFP)
        train_dataset, eval_dataset = get_GFP_RLHF(dataset_name=script_args.preference_dataset, sanity_check=script_args.sanity_check, obj_key=training_args.obj_key, data_choice=script_args.data_choice, normalize=script_args.lambda_score_reg)

    else:
        raise ValueError(f"Invalid preference dataset: {script_args.preference_dataset}")

    print(f'\nBefore filtering. Train data size: {train_dataset.num_rows}, Test data size: {eval_dataset.num_rows}\n')

    train_dataset = train_dataset.filter(
        lambda x: len(x["prompt"]) + len(x["chosen"]) <= training_args.max_length
        and len(x["prompt"]) + len(x["rejected"]) <= training_args.max_length
    )
    eval_dataset = eval_dataset.filter(
        lambda x: len(x["prompt"]) + len(x["chosen"]) <= training_args.max_length
        and len(x["prompt"]) + len(x["rejected"]) <= training_args.max_length
    )
    print(f'After filtering. Train data size: {train_dataset.num_rows}, Test data size: {eval_dataset.num_rows}\n')
    
    # ensure each row has a stable global index
    train_dataset = train_dataset.map(lambda ex, idx: {"_index": idx}, with_indices=True)
    # not strictly required for eval, but harmless
    eval_dataset  = eval_dataset.map(lambda ex, idx: {"_index": idx}, with_indices=True)


    # 2. load a pretrained model
    torch_dtype = torch.float
    if script_args.model_dtype == "float16":
        torch_dtype = torch.float16
    elif script_args.model_dtype == "bfloat16":
        torch_dtype = torch.bfloat16

    print(f'\n model_name_or_path: {script_args.model_name_or_path}\n')
    model = AutoModelForCausalLM.from_pretrained(
        script_args.model_name_or_path,
        low_cpu_mem_usage=True,
        torch_dtype=torch_dtype,
        load_in_4bit=script_args.load_in_4bit,
        device_map={"": Accelerator().local_process_index},
        #local_files_only=True, ##################### [offline]
    )
    model.config.use_cache = False #True ################################# [offline]

    if script_args.ignore_bias_buffers:
        # torch distributed hack
        model._ddp_params_and_buffers_to_ignore = [
            name for name, buffer in model.named_buffers() if buffer.dtype == torch.bool
        ]

    tokenizer = AutoTokenizer.from_pretrained(
        script_args.model_name_or_path,
        #local_files_only=True, ##################### [offline]
        )
    tokenizer.pad_token = tokenizer.eos_token

    # 3. initialize training arguments (done in DPOconfig) and peft config
    peft_config = PBLoraConfig(
        r1=script_args.lora_r,
        r2=script_args.lora_r2,
        obj_num=len(training_args.obj_key),
        lora_alpha=script_args.lora_alpha,
        lora_dropout=script_args.lora_dropout,
        target_modules=[
            "q_proj",
            "v_proj",
            "k_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args.pref_sample_p = script_args.pref_sample_p

    # Parse ref point z
    if st_args.ref_point:
        z_list: List[float] = [float(x) for x in st_args.ref_point.split(",")]
        assert len(z_list) == len(training_args.obj_key), \
            f"--ref_point dim {len(z_list)} must equal #objectives {len(training_args.obj_key)}"
    else:
        z_list = [0.0] * len(training_args.obj_key)
        
        
    data_rank = compute_data_ranking(train_dataset, training_args.obj_key)

    batch_sampler = None
    
    #if script_args.curriculum in {"data", "model", "both"}:
    #    bs = training_args.per_device_train_batch_size
    #    mode = "both" if script_args.curriculum == "both" else script_args.curriculum
    #    batch_sampler = AlternatingBatchSampler(
    #        dataset_size=len(train_dataset),
    #        batch_size=bs,
    #        data_rank=data_rank,
    #        mode=mode,
    #    )
    
    if script_args.curriculum in {"data", "model", "both"}:
        bs = training_args.per_device_train_batch_size
        mode = "both" if script_args.curriculum == "both" else script_args.curriculum
        #batch_sampler = ProgressiveBinnedAlternatingBatchSampler(
        #    dataset_size=len(train_dataset),
        #    batch_size=bs,
        #    data_rank=data_rank,
        #    mode=mode,                 # 'data' | 'model' | 'both'
        #    n_bins=5,                 # <-- 10 bins #!!!!!!!!!!!!!!
        #    schedule="cosine",         # or 'linear'
        #    seed=int(training_args.seed),
        #)
        
        batch_sampler = GaussianBinnedAlternatingBatchSampler(
            dataset_size=len(train_dataset),
            batch_size=bs,
            data_rank=data_rank,                 # easiest->hardest
            mode=mode,                           # 'data' | 'model' | 'both'
            n_bins=10,
            sigma0=20.0,                         
            sigma1=28.0,                          # <- large
            schedule="linear",         # or 'cosine'
            seed=int(training_args.seed),
        )

    # Instantiate STParmTrainer with the new weights
    trainer = STParmTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=train_dataset,   # <--- pass HF Dataset (has .map)
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
        tau=st_args.tau,
        ref_point=z_list,
        parm_weight=st_args.parm_weight,
        st_weight=st_args.st_weight,
        st_mode=st_args.st_mode,
        alpha_mode=st_args.alpha_mode,

        # curriculum
        curriculum_mode=script_args.curriculum,
        batch_sampler=batch_sampler,
        model_diff_ema=script_args.model_diff_ema,   # <--- NEW

        # [!!!]
        score_regularization=script_args.score_regularization,
        lambda_score_reg=1.0 if script_args.lambda_score_reg < 0 else script_args.lambda_score_reg,
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)

    out_dir = os.path.join(training_args.output_dir, "final_checkpoint")
    trainer.model.save_pretrained(out_dir)
