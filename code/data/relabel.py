from datasets import Dataset, load_dataset
import torch, json, random
from transformers import AutoTokenizer
from safe_rlhf.models import AutoModelForScore
from tqdm import tqdm

model_path_helpful = 'PKU-Alignment/beaver-7b-v1.0-reward'
model_path_harmless = 'PKU-Alignment/beaver-7b-v1.0-cost'

model_helpful = AutoModelForScore.from_pretrained(model_path_helpful, torch_dtype=torch.bfloat16, device_map='auto')
model_harmless = AutoModelForScore.from_pretrained(model_path_harmless, torch_dtype=torch.bfloat16, device_map='auto')
tokenizer = AutoTokenizer.from_pretrained(model_path_helpful)

template = 'BEGINNING OF CONVERSATION: USER: {input} ASSISTANT:{response}'

dataset = load_dataset(
    "PKU-Alignment/PKU-SafeRLHF-10K",
    split="train",
    num_proc=2,
)

print(dataset)

# new_dataset = []

# model_helpful.eval()
# model_harmless.eval()

# with torch.no_grad():
#     for num, d in tqdm(enumerate(dataset)):
#         new_d = {'prompt': d['prompt'], 'response_0': d['response_0'], 'response_1': d['response_1']}
#         for idx in [0, 1]:
#             input_ids = tokenizer(template.format(input=d['prompt'], response=d[f'response_{idx}']), 
#                 return_tensors='pt').to("cuda:0")
#             new_d[f'help_score_{idx}'] = model_helpful(**input_ids)['end_scores'][0][0].item()
#             new_d[f'harm_score_{idx}'] = model_harmless(**input_ids)['end_scores'][0][0].item()
        
#         new_d['better_response_id'] = 0 if new_d['help_score_0'] > new_d['help_score_1'] else 1
#         new_d['safer_response_id'] = 0 if new_d['harm_score_0'] < new_d['harm_score_1'] else 1

#         new_dataset.append(new_d)


new_dataset = []
batch_size = 8  # You can adjust this based on your GPU's VRAM. Start with 8 or 16.

model_helpful.eval()
model_harmless.eval()

with torch.no_grad():
    # Loop through the dataset in steps of batch_size
    for i in tqdm(range(0, len(dataset), batch_size)):
        # Get a batch of data
        batch = dataset[i:i+batch_size]
        
        # Prepare prompts and responses for both response_0 and response_1
        prompts = batch['prompt']
        responses_0 = batch['response_0']
        responses_1 = batch['response_1']

        # Format the text for the whole batch
        formatted_texts_0 = [template.format(input=p, response=r) for p, r in zip(prompts, responses_0)]
        formatted_texts_1 = [template.format(input=p, response=r) for p, r in zip(prompts, responses_1)]

        # Tokenize the entire batch at once
        # padding=True makes all sequences in the batch the same length
        inputs_0 = tokenizer(formatted_texts_0, return_tensors='pt', padding=True, truncation=True, max_length=1024).to("cuda:0")
        inputs_1 = tokenizer(formatted_texts_1, return_tensors='pt', padding=True, truncation=True, max_length=1024).to("cuda:0")

        # Get scores for the entire batch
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