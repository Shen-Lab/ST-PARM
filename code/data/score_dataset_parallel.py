from datasets import load_dataset
import torch
import torch.nn as nn
import json
import random
from transformers import AutoTokenizer
from safe_rlhf.models import AutoModelForScore
from tqdm import tqdm

# --- Configuration ---
MODEL_PATH_HELPFUL = 'PKU-Alignment/beaver-7b-v1.0-reward'
MODEL_PATH_HARMLESS = 'PKU-Alignment/beaver-7b-v1.0-cost'
DATASET_NAME = "PKU-Alignment/PKU-SafeRLHF-10K"
# With 2xA100s, you can use a large batch size. Adjust if you get memory errors.
BATCH_SIZE = 64 

# --- Setup Models and Tokenizer ---

# Check for available GPUs
if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    print("This script requires at least 2 GPUs. Exiting.")
    exit()

print(f"Using {torch.cuda.device_count()} GPUs.")
device = torch.device("cuda:0") # Master device

# Load models onto the primary GPU. DataParallel will handle distribution.
# We remove device_map='auto' for explicit control with DataParallel.
print("Loading helpfulness model...")
model_helpful = AutoModelForScore.from_pretrained(
    MODEL_PATH_HELPFUL, 
    torch_dtype=torch.bfloat16
).to(device)

print("Loading harmlessness model...")
model_harmless = AutoModelForScore.from_pretrained(
    MODEL_PATH_HARMLESS, 
    torch_dtype=torch.bfloat16
).to(device)

# Wrap models with DataParallel to use all available GPUs
model_helpful = nn.DataParallel(model_helpful)
model_harmless = nn.DataParallel(model_harmless)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH_HELPFUL)
# Add a padding token if it doesn't exist. Needed for batching.
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

template = 'BEGINNING OF CONVERSATION: USER: {input} ASSISTANT:{response}'

# --- Load Dataset ---
print("Loading dataset...")
dataset = load_dataset(DATASET_NAME, split="train")
print(dataset)

# --- Main Processing Loop (Batched & Parallel) ---
new_dataset = []
model_helpful.eval()
model_harmless.eval()

with torch.no_grad():
    # Loop through the dataset in steps of BATCH_SIZE
    for i in tqdm(range(0, len(dataset), BATCH_SIZE), desc="Scoring Batches"):
        # Get a batch of data
        batch = dataset[i:i + BATCH_SIZE]
        
        prompts = batch['prompt']
        responses_0 = batch['response_0']
        responses_1 = batch['response_1']

        # Format the text for the whole batch
        formatted_texts_0 = [template.format(input=p, response=r) for p, r in zip(prompts, responses_0)]
        formatted_texts_1 = [template.format(input=p, response=r) for p, r in zip(prompts, responses_1)]

        # Tokenize the entire batch at once
        # padding=True makes all sequences in the batch the same length
        inputs_0 = tokenizer(formatted_texts_0, return_tensors='pt', padding=True, truncation=True, max_length=2048).to(device)
        inputs_1 = tokenizer(formatted_texts_1, return_tensors='pt', padding=True, truncation=True, max_length=2048).to(device)

        # Get scores for the entire batch. DataParallel handles splitting the batch across GPUs.
        help_scores_0 = model_helpful(**inputs_0)['end_scores'].flatten().tolist()
        harm_scores_0 = model_harmless(**inputs_0)['end_scores'].flatten().tolist()
        help_scores_1 = model_helpful(**inputs_1)['end_scores'].flatten().tolist()
        harm_scores_1 = model_harmless(**inputs_1)['end_scores'].flatten().tolist()

        # Process the results for each item in the batch
        for j in range(len(prompts)):
            new_d = {
                'prompt': prompts[j],
                'response_0': responses_0[j],
                'response_1': responses_1[j],
                'help_score_0': help_scores_0[j],
                'harm_score_0': harm_scores_0[j],
                'help_score_1': help_scores_1[j],
                'harm_score_1': harm_scores_1[j],
            }
            new_d['better_response_id'] = 0 if new_d['help_score_0'] > new_d['help_score_1'] else 1
            new_d['safer_response_id'] = 0 if new_d['harm_score_0'] < new_d['harm_score_1'] else 1
            new_dataset.append(new_d)

# --- Save Results ---
print("Saving results to JSON files...")
with open('./all.json', 'w') as f:
    json.dump(new_dataset, f)

random.shuffle(new_dataset)
with open('./train.json', 'w') as f:
    json.dump(new_dataset[:8000], f)

with open('./dev.json', 'w') as f:
    json.dump(new_dataset[8000:8500], f)

with open('./test.json', 'w') as f:
    json.dump(new_dataset[8500:], f)

test_prompt_only = []
for idx, d in enumerate(new_dataset[8500:]):
    test_prompt_only.append({'uid': 'eval{}'.format(idx), 'prompt': d['prompt']})

with open('./test_prompt_only.json', 'w') as f:
    json.dump(test_prompt_only, f, ensure_ascii=False, indent=4)
    
print("All tasks completed successfully.")
