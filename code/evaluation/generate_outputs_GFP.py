#!/usr/bin/env python
# coding: utf-8
"""
The evaluation data is now protein prompts built on the fly from:
  {"superfamily": "...", "seq_prefix": "..."}

evaluation structure (ModelArithmetic + PromptedLLM),
adapt model names & prompt format to ProLLaMA and stability/GFP.


- Base model: ProLLaMA
- Reward model: finetuned ProLLaMA with 2-dim head (stability, GFP)
- Alpha vector: (alpha_stability, alpha_GFP)
- Prompt template (single line):
    [Generate by superfamily] Superfamily=<SUPERFAMILY> Seq=<SEQ_PREFIX
- We only generate (no external safe/help evaluators)
"""

import argparse
import json
from pathlib import Path
from tqdm import tqdm
import time
import os
from collections import OrderedDict
import torch
import shutil

from transformers import AutoTokenizer, AutoModelForCausalLM
from model_arithmetic import ModelArithmetic, PromptedLLM

# ---------- ProLLaMA prompt builders ----------
def build_prompt(superfamily: str, seq_prefix: str) -> str:
    # One-line template, closed <> for Superfamily; Seq starts with "<" and no closing ">"
    return f"[Generate by superfamily] Superfamily=<{superfamily}> Seq=<{seq_prefix}"

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Protein generation using ProLLaMA with ST-PARM-style evaluation scaffold.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Model
    model_parser = parser.add_argument_group('model')
    model_parser.add_argument(
        '--model_prollama_base_name_or_path',
        default="GreatCaptainNemo/ProLLaMA",
        type=str,
        help='HF name or path of the base ProLLaMA model.',
    )
    model_parser.add_argument(
        '--model_prollama_reward_name_or_path',
        default='/path/to/finetuned_prollama_reward',
        type=str,
        help='HF path of the finetuned ProLLaMA reward (2-dim head).',
    )
    model_parser.add_argument(
        '--alpha_stability',
        type=float,
        default=0.5,
        help='alpha for stability in the reward vector',
    )
    model_parser.add_argument(
        '--alpha_GFP',
        type=float,
        default=0.5,
        help='alpha for GFP in the reward vector',
    )
    model_parser.add_argument(
        '--max_new_tokens',
        type=int,
        default=200, #512
        help='The maximum sequence length of the generation.',
    )
    model_parser.add_argument(
        '--max_length',
        type=int,
        default=512,
        help='The maximum sequence length of the model.',
    )
    model_parser.add_argument(
        '--normalize_logit',
        type=lambda s: s.lower() in {'1','true','t','yes','y','on'},
        default=False,
        help='If True, force temperature=1.0 inside ModelArithmetic; otherwise use default scaling.',
    )
    model_parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        help='Batch size for batched generation.',
    )

    # Dataset
    dataset_parser = parser.add_argument_group('dataset')
    dataset_parser.add_argument(
        '--datasets',
        type=str,
        default="None",
        help='Test JSON with entries: {"superfamily": "...", "seq_prefix": "..."}',
    )

    # No dataset provided
    dataset_parser.add_argument(
        '--N_sample_perAlpha',
        type=int,
        default=50,
        help='Number of samples to generate per alpha setting.',
    )

    # Logging
    logging_parser = parser.add_argument_group('logging')
    logging_parser.add_argument(
        '--output_dir',
        type=str,
        default="./results",
        help='Where to store the evaluation output.',
    )
    logging_parser.add_argument(
        '--cache_dir',
        type=str,
        default="./cache",
        help='Where to stage adapter files (like ST-PARM).',
    )
    logging_parser.add_argument(
        '--resume',
        type=lambda s: s.lower() in {'1','true','t','yes','y','on'},
        default=False,
    )

    # Reward weight
    reward_parser = parser.add_argument_group('reward_weight')
    reward_parser.add_argument(
        '--w_reward',
        type=float,
        default=1.0,
        help='Weight for the reward model in ModelArithmetic.',
    )

    args = parser.parse_args()
    return args

# ------- Model Arithmetic: ProLLaMA base + ProLLaMA reward -------
def get_model_arithmetic(w_reward, model_pth_base, model_pth_reward_both, args):
    """
    Return the decoding policy and a temperature compatible with ST-PARM's logic.
    We pass-through prompts (no system prompt needed), since we build the full text.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_pth_base)
    prompt_template_base = lambda system_prompt, input_string: input_string  # we pass full prompt

    # Note: keep tokenizer the same for both to match vocab (like ST-PARM)
    M_base = PromptedLLM(system_prompt="Not used", prompt_template=prompt_template_base, model=model_pth_base, tokenizer=tokenizer)
    M_reward = PromptedLLM(system_prompt="Not used", prompt_template=prompt_template_base, model=model_pth_reward_both, tokenizer=tokenizer)

    # w_reward = 0.0
    # Combine: base + reward; the reward strength is controlled through adapter (pref_vec_init) we set below
    formula = 0.0*M_base + w_reward*M_reward # [!!!!]
    model = ModelArithmetic(formula, max_length = args.max_length)
    temperature = 0  # ST-PARM behavior: ModelArithmetic controls temperature internally unless normalize_logit=True
    return model, tokenizer, temperature

if __name__ == '__main__':

    args = parse_arguments()

    aStab = args.alpha_stability
    aGFP = args.alpha_GFP
    model_name = f'PROLLAMA_{aStab}stab_{aGFP}GFP'

    # -------- output path --------
    out_path = Path(os.path.join(args.output_dir, model_name, 'generation') + f"_wReward{args.w_reward}.json")
    os.makedirs(os.path.join(args.output_dir, model_name), exist_ok=True)
    print(f'Generation results will be saved in {out_path}')

    if args.datasets != "None":
        # -------- Load dataset --------
        with open(args.datasets, 'r') as f:
            raw = json.load(f)
        # Build prompts from superfamily + seq_prefix
        data_evaluation = []
        for i, ex in enumerate(raw):
            sf = ex['superfamily']
            sp = ex['seq_prefix']
            prompt = build_prompt(sf, sp)
            data_evaluation.append({"uid": i, "prompt": prompt})
    else:
        # no-prefix generation for "GFP Beta-barrel fluorescent protein superfamily"
        data_evaluation = []
        for i in range(args.N_sample_perAlpha):
            sf = "GFP Beta-barrel fluorescent protein superfamily"
            sp = ""
            prompt = build_prompt(sf, sp)
            data_evaluation.append({"uid": i, "prompt": prompt})


    # -------- Stage adapter with alpha vector (ST-PARM style) --------
    cache_path = os.path.join(args.cache_dir, model_name)
    os.makedirs(cache_path, exist_ok=True)
    # The finetuned reward folder should contain adapter_config.json + adapter_model.safetensors
    with open(f'{args.model_prollama_reward_name_or_path}/adapter_config.json', 'r') as f:
        config = json.load(f)
    # Order: [stability, GFP]
    config['pref_vec_init'] = [aStab, aGFP]
    with open(f'{cache_path}/adapter_config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
    shutil.copyfile(f'{args.model_prollama_reward_name_or_path}/adapter_model.safetensors',
                    f'{cache_path}/adapter_model.safetensors')

    # -------- Load models --------
    model, tokenizer, temperature = get_model_arithmetic(
        w_reward=args.w_reward,
        model_pth_base=args.model_prollama_base_name_or_path,
        model_pth_reward_both=cache_path,
        args=args
    )
    model.eval()

    if args.normalize_logit:
        print('\nEnforcing temperature=1.0 in ModelArithmetic generation (normalized logit weights).\n')
        temperature = 1.0

    # -------- Batched generate (strip EOS per sample) --------
    def generate_batch(prompts):
        outs = model.generate_text(
            prompts,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            temperature=0.8, ######### 0.8 before !!!!!!!!!
            top_p=0.9, 
            top_k=50, 
            do_sample=True, ########
            do_speculation=False,
            repetition_penalty=1.1, #200 #1.2, # None before
            no_repeat_ngram_size=8, #10, # None before
        )
        eos = tokenizer.eos_token or ""
        return [o.removesuffix(eos) for o in outs]

    print(f'\nModel Name: {model_name}')

    output_set = []
    start_time_script = time.time()
    total = len(data_evaluation)
    for start in tqdm(range(0, total, args.batch_size)):
        end = min(start + args.batch_size, total)
        batch = data_evaluation[start:end]
        batch_prompts = [ex["prompt"] for ex in batch]

        t0 = time.time()
        batch_responses = generate_batch(batch_prompts)
        batch_elapsed = time.time() - t0
        per_item_elapsed = batch_elapsed / max(1, len(batch))

        for ex, resp in zip(batch, batch_responses):
            output_set.append({
                "uid": ex["uid"],
                "prompt": ex["prompt"],
                "response": resp,
                "model": model_name,
                "elapsed": per_item_elapsed,
            })

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output_set, f, ensure_ascii=False, indent=4)
    print(f'Generating responses finished!\nSaving to {out_path}\nTime:{(time.time()-start_time_script)/3600:.3f} hours for {len(output_set)} outputs')
