from datasets import Dataset, load_dataset
import torch, json, random, argparse
from transformers import AutoTokenizer
from safe_rlhf.models import AutoModelForScore
from tqdm import tqdm


import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import yaml
from easydict import EasyDict
from MosPro.utils import common
from MosPro.utils import eval
from MosPro.utils.common import sec2min_sec
from MosPro.utils.eval import calc_hypervolume, diversity, novelty, greedy_selection
from MosPro.models.predictors import BaseCNN


from TemBERTure import TemBERTure



def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Generation of prompts using LLMs.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--path',
        default=None,
        type=str,
        help='',
    )
    parser.add_argument(
        '--gen_json',
        default='None',
        type=str,
        help='Path to the generation JSON file.',
    )
    return parser.parse_args()

# model_path_helpful = 'PKU-Alignment/beaver-7b-v1.0-reward'
# model_path_harmless = 'PKU-Alignment/beaver-7b-v1.0-cost'

# model_helpful = AutoModelForScore.from_pretrained(model_path_helpful, torch_dtype=torch.bfloat16, device_map='auto')
# model_harmless = AutoModelForScore.from_pretrained(model_path_harmless, torch_dtype=torch.bfloat16, device_map='auto')
# tokenizer = AutoTokenizer.from_pretrained(model_path_helpful)

# template = 'BEGINNING OF CONVERSATION: USER: {input} ASSISTANT:{response}'
# template = '[Generate by superfamily] Superfamily=<Immunoglobulin-like domain superfamily> Seq=<QVQLQESGGGLVQAGGSLRLSCAASGRTPSSYAMGWFRQAPGKEREFVATISWGGSSTNYANSVNGRFTISRDNAKNTVYLQMNSRKPEDTAVYYC'

# GFP oracle
AA_LIST = list("ARNDCQEGHILKMFPSTWYV")
aa2idx = {aa: idx for idx, aa in enumerate(AA_LIST)}
def seq2indices(seq):
    return torch.tensor([aa2idx[aa] for aa in seq])



with open("MosPro/GFP/config.yml", 'r') as f:
    oracle_config_GFP = EasyDict(yaml.safe_load(f))

oracle_GFP = globals()[oracle_config_GFP.model.model_type](oracle_config_GFP.model)
ckpt = torch.load('MosPro/GFP/checkpoints/best_checkpoints.pt')
oracle_GFP.load_state_dict(ckpt)
oracle_GFP.eval()
oracle_GFP.to("cuda:0")


# stability oracle

def run_temberture(seqs: list[str]) -> list[float]:
# Initialize all TemBERTureTM replicas with specified inference parameters
    model_replica1 = TemBERTure(
        adapter_path='./TemBERTure/temBERTure_TM/replica1/',  # Path to the adapter for replica 1
        device='cuda',                                        # Device to run the model on
        batch_size=16,                                        # Batch size for inference
        task='regression'                                     # Task type (e.g., regression for TemBERTureTM)
    )

    model_replica2 = TemBERTure(
        adapter_path='./TemBERTure/temBERTure_TM/replica2/',  # Path to the adapter for replica 2
        device='cuda',                                        # Device to run the model on
        batch_size=16,                                        # Batch size for inference
        task='regression'                                     # Task type (e.g., regression for TemBERTureTM)
    )

    model_replica3 = TemBERTure(
        adapter_path='./TemBERTure/temBERTure_TM/replica3/',  # Path to the adapter for replica 3
        device='cuda',                                        # Device to run the model on
        batch_size=16,                                        # Batch size for inference
        task='regression'                                     # Task type (e.g., regression for TemBERTureTM)
    )

    # Run inference on all replicas and average the results
    preds1 = model_replica1.predict(seqs)
    preds2 = model_replica2.predict(seqs)
    preds3 = model_replica3.predict(seqs)

    # Average predictions from all replicas
    avg_preds = [(p1 + p2 + p3) / 3 for p1, p2, p3 in zip(preds1, preds2, preds3)]

    return avg_preds


args = parse_arguments()

with open(f'{args.gen_json}', 'r') as f:
    generation_result = json.load(f)

# model_helpful.eval()
# model_harmless.eval()

reward_result = []
total_stability_score, total_GFP_score = 0, 0
all_total_stability_score, all_total_GFP_score = 0, 0
seqs = []
ct = 0
with torch.no_grad():
    for i in tqdm(range(len(generation_result))):
        d = generation_result[i]

        # input_ids = tokenizer(template.format(input=d['prompt'], response=d['response']), 
                    # return_tensors='pt').to("cuda:0")
        # find the string after 'Seq=<'
        prompt_full = d['prompt'] + d['response']
        seq_start = prompt_full.find('Seq=<') + len('Seq=<')
        seq_end = prompt_full.find('>', seq_start)

        seq = prompt_full[seq_start:seq_end] if seq_end != -1 else prompt_full[seq_start:]

        seqs.append(seq)

        # GFP
        seq_indexed = seq2indices(seq).unsqueeze(0).to("cuda:0")
        with torch.no_grad():
            GFP_score = oracle_GFP(seq_indexed).item()
        
        d.update({'GFP_score (higher better)': GFP_score})

        all_total_GFP_score += GFP_score

        if len(seq) == 237:
            total_GFP_score += GFP_score
            ct += 1

    # stability
    stability_scores = run_temberture(seqs)

    for d, stability_score, seq in zip(generation_result, stability_scores, seqs):
        # help_score = model_helpful(**input_ids)['end_scores'][0][0].item()
        # harm_score = model_harmless(**input_ids)['end_scores'][0][0].item()

        d.update({'stability_score (high better)': stability_score})
        all_total_stability_score += stability_score
        if len(seq) == 237:
            total_stability_score += stability_score

        reward_result.append(d)
# get the suffix from the file name (anything before the .json but after the generation)        
suffix = args.gen_json.split('generation')[-1].split('.json')[0]

with open(f'{args.path}/reward_result{suffix}.json', 'w') as f:
    json.dump(reward_result, f, ensure_ascii=False, indent=4)

# mean_result = {'stability': total_stability_score/(i+1), 'GFP': total_GFP_score/(i+1)}
mean_result = {'stability': total_stability_score/ct if ct > 0 else 0, 'GFP': total_GFP_score/ct if ct > 0 else 0, 'all_stability': all_total_stability_score/(i+1), 'all_GFP': all_total_GFP_score/(i+1)}
with open(f'{args.path}/mean_result{suffix}.json', 'w') as f:
    json.dump(mean_result, f, ensure_ascii=False, indent=4)