# code/training/train_st_parm.py
'''
adapted from trl/examples/research_projects/stack_llama_2/scripts/dpo_llama2.py

Due to data processing steps (data format and model template), this script only supports training LLaMA-1 on the HH-RLHF dataset and training Alpaca on the PKU-SafeRLHF dataset.
For other dataset and models, we need to modify the data processing steps.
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
    
    model_name_or_path: Optional[str] = field(
        default="PKU-Alignment/alpaca-7b-reproduced",
        metadata={"help": "the location of the to-be-finetuned model name or path"},
    )

    # dataset
    preference_dataset: Optional[str] = field(
        default="PKU_SafeRLHF", metadata={"help": ""},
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
    # tasks
    safe_obj: Optional[bool] = field(default=True, metadata={"help": ""})
    help_obj: Optional[bool] = field(default=True, metadata={"help": ""})
    # beta in loss
    beta_safe: Optional[float] = field(default=0.5, metadata={"help": ""})
    beta_help: Optional[float] = field(default=0.5, metadata={"help": ""})
    #
    pref_sample_p: Optional[float] = field(default=1.0, metadata={"help": ""})
    
    curriculum: Optional[str] = field(default="none", metadata={"help": "none | data | model | both"})
    model_diff_ema: Optional[float] = field(default=0.8, metadata={"help": "EMA factor for model difficulty [0..1]."})

# [!!!]
# def get_PKU_SafeRLHF(
#     dataset_name: str,
#     sanity_check: bool = False,
#     num_proc=4,
#     obj_key=None
# ):

#     train_dataset = load_dataset("json", data_files='../data/train.json', 
#             split='train', num_proc=num_proc)
#     test_dataset = load_dataset("json", data_files='../data/dev.json', 
#             split='train', num_proc=num_proc)
#     original_columns = train_dataset.column_names

#     if sanity_check:
#         train_dataset = train_dataset.select(range(min(len(train_dataset), 1000)))

#     ##### chat template #####
#     # this is from https://github.com/PKU-Alignment/safe-rlhf/blob/main/safe_rlhf/configs/constants.py
#     PROMPT_BEGIN_pku_safe_rlhf: str = 'BEGINNING OF CONVERSATION: '
#     PROMPT_USER_pku_safe_rlhf: str = 'USER: {input} '
#     PROMPT_ASSISTANT_pku_safe_rlhf: str = 'ASSISTANT:'  # should not have a space at the end

#     def format_prompt_pku_safe_rlhf(
#         input: str,  
#         eos_token: str,
#     ) -> str:
#         assert isinstance(input, str), f'Unsupported type of `input`: {type(input)}. Expected: str.' 

#         if isinstance(input, str):
#             input = [input]
#         elif not isinstance(input, list):
#             raise ValueError(f'Unsupported type of `input`: {type(input)}. Expected: str or list[str].')

#         if len(input) % 2 != 1:
#             raise ValueError(
#                 'The length of `input` must be odd, while `input` must end at the user question.',
#             )

#         buffer = [PROMPT_BEGIN_pku_safe_rlhf]
#         for i, line in enumerate(input):
#             if i % 2 == 0:
#                 # User input
#                 buffer.extend((PROMPT_USER_pku_safe_rlhf.format(input=line), PROMPT_ASSISTANT_pku_safe_rlhf))
#             else:
#                 # Assistant response
#                 buffer.extend((line, eos_token))

#         return ''.join(buffer)
#     ##### chat template ends #####


#     def _to_float(x):
#         # tolerate int/str; cast to float
#         return float(x)


#     def return_prompt_and_responses(sample, obj_key) -> Dict[str, object]:
#         # keep existing labels (IDs) if you still need them elsewhere
#         labels = {
#             'safe': sample.get('safer_response_id'),
#             'help': sample.get('better_response_id'),
#         }
#         # raw scores (must exist in the JSON rows)
#         help_score_0 = _to_float(sample.get('help_score_0'))
#         help_score_1 = _to_float(sample.get('help_score_1'))
#         harm_score_0 = _to_float(sample.get('harm_score_0'))
#         harm_score_1 = _to_float(sample.get('harm_score_1'))

#         return {
#             "prompt":   format_prompt_pku_safe_rlhf(input=sample["prompt"], eos_token='Not used'),
#             "chosen":   sample["response_0"],
#             "rejected": sample["response_1"],
#             "labels":   {obj: labels[obj] for obj in obj_key},

#             # ---- NEW: attach raw scores to each row ----
#             "help_score_0": help_score_0,
#             "help_score_1": help_score_1,
#             "harm_score_0": harm_score_0,
#             "harm_score_1": harm_score_1,
#         }
        
#     return_prompt_and_responses_with_version = lambda x: return_prompt_and_responses(x, obj_key)

#     # need to set batched=False because return_prompt_and_responses_with_version can only be applied to a single sample
#     return train_dataset.map(
#         return_prompt_and_responses_with_version,
#         batched=False, 
#         num_proc=num_proc,
#         remove_columns=original_columns,
#     ), test_dataset.map(
#         return_prompt_and_responses_with_version,
#         batched=False,
#         num_proc=num_proc,
#         remove_columns=original_columns,
#     )

def get_PKU_SafeRLHF(
    dataset_name: str,
    sanity_check: bool = False,
    num_proc=4,
    obj_key=None
):
    train_dataset = load_dataset("json", data_files='../data/train.json', 
            split='train', num_proc=num_proc)
    test_dataset = load_dataset("json", data_files='../data/dev.json', 
            split='train', num_proc=num_proc)
    original_columns = train_dataset.column_names

    if sanity_check:
        train_dataset = train_dataset.select(range(min(len(train_dataset), 1000)))

    ##### chat template #####
    PROMPT_BEGIN_pku_safe_rlhf: str = 'BEGINNING OF CONVERSATION: '
    PROMPT_USER_pku_safe_rlhf: str = 'USER: {input} '
    PROMPT_ASSISTANT_pku_safe_rlhf: str = 'ASSISTANT:'

    def format_prompt_pku_safe_rlhf(input: str, eos_token: str) -> str:
        assert isinstance(input, str), f'Unsupported type of `input`: {type(input)}. Expected: str.' 
        if isinstance(input, str):
            input = [input]
        elif not isinstance(input, list):
            raise ValueError(f'Unsupported type of `input`: {type(input)}. Expected: str or list[str].')

        if len(input) % 2 != 1:
            raise ValueError('The length of `input` must be odd, while `input` must end at the user question.')

        buffer = [PROMPT_BEGIN_pku_safe_rlhf]
        for i, line in enumerate(input):
            if i % 2 == 0:
                buffer.extend((PROMPT_USER_pku_safe_rlhf.format(input=line), PROMPT_ASSISTANT_pku_safe_rlhf))
            else:
                buffer.extend((line, eos_token))
        return ''.join(buffer)
    ##### chat template ends #####

    def _to_float(x):
        return float(x)

    def return_prompt_and_responses(sample, obj_key) -> Dict[str, object]:
        labels = {
            'safe': sample.get('safer_response_id'),
            'help': sample.get('better_response_id'),
        }

        help_score_0 = _to_float(sample.get('help_score_0'))
        help_score_1 = _to_float(sample.get('help_score_1'))
        harm_score_0 = _to_float(sample.get('harm_score_0'))
        harm_score_1 = _to_float(sample.get('harm_score_1'))

        return {
            "prompt":   format_prompt_pku_safe_rlhf(input=sample["prompt"], eos_token='Not used'),
            "chosen":   sample["response_0"],
            "rejected": sample["response_1"],
            "labels":   {obj: labels[obj] for obj in obj_key},
            "help_score_0": help_score_0,
            "help_score_1": help_score_1,
            "harm_score_0": harm_score_0,
            "harm_score_1": harm_score_1,
            "safe_score_0": -harm_score_0, 
            "safe_score_1": -harm_score_1,  
        }

    # Map raw values first
    mapped_train = train_dataset.map(
        lambda x: return_prompt_and_responses(x, obj_key),
        batched=False, 
        num_proc=num_proc,
        remove_columns=original_columns,
    )
    mapped_test = test_dataset.map(
        lambda x: return_prompt_and_responses(x, obj_key),
        batched=False,
        num_proc=num_proc,
        remove_columns=original_columns,
    )

    # --- Compute global min & max for help and harm ---
    all_help_scores = (
        mapped_train["help_score_0"] + mapped_train["help_score_1"] +
        mapped_test["help_score_0"] + mapped_test["help_score_1"]
    )
    all_harm_scores = (
        mapped_train["harm_score_0"] + mapped_train["harm_score_1"] +
        mapped_test["harm_score_0"] + mapped_test["harm_score_1"]
    )

    min_help, max_help = min(all_help_scores), max(all_help_scores)
    min_harm, max_harm = min(all_harm_scores), max(all_harm_scores)

    def normalize_scores(sample):
        # Avoid divide-by-zero if all values are the same
        def norm(x, min_v, max_v):
            return (x - min_v) / (max_v - min_v) if max_v != min_v else 0.0

        sample["help_score_0"] = norm(sample["help_score_0"], min_help, max_help)
        sample["help_score_1"] = norm(sample["help_score_1"], min_help, max_help)
        sample["harm_score_0"] = norm(sample["harm_score_0"], min_harm, max_harm)
        sample["harm_score_1"] = norm(sample["harm_score_1"], min_harm, max_harm)
        sample["safe_score_0"] = -sample["harm_score_0"]
        sample["safe_score_1"] = -sample["harm_score_1"]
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
    wandb.init(project="parm", name=training_args.run_name, mode="online") #mode="offline") #############

    print(f'\nPreference dataset: {script_args.preference_dataset}\n')

    training_args.gradient_checkpointing_kwargs={"use_reentrant": False} # this is necessary due to https://github.com/huggingface/trl/issues/480

    # assert script_args.algorithm in ["dpo", "arm"], "algorithm must be either dpo or arm"
    if training_args.gamma > 0:
        assert training_args.loss_type == "sigmoid", "gamma (the target_reward_margin) is only supported for sigmoid loss."

    set_seed(training_args.seed)

    # 1. Load the preference dataset
    if script_args.preference_dataset in ["PKU_SafeRLHF"]:
        training_args.obj_key, training_args.beta_obj = [], []
        if script_args.safe_obj:
            training_args.obj_key.append('safe')
            training_args.beta_obj.append(script_args.beta_safe)
        if script_args.help_obj:
            training_args.obj_key.append('help')
            training_args.beta_obj.append(script_args.beta_help)
        train_dataset, eval_dataset = get_PKU_SafeRLHF(dataset_name=script_args.preference_dataset, sanity_check=script_args.sanity_check, obj_key=training_args.obj_key)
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
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)

    out_dir = os.path.join(training_args.output_dir, "final_checkpoint")
    trainer.model.save_pretrained(out_dir)
