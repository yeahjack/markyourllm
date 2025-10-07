
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, AutoModel
import safetensors.torch as st
import torch
from openai_util import OpenAIAPI
import json
from sklearn.metrics import roc_auc_score
import numpy as np
from safetensors.torch import load_file as safe_load_file
import os
from transformers import pipeline
import torch.nn as nn
import argparse
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import torch
import torch.nn as nn

class RewardModel(nn.Module):
    def __init__(self, base_model, tokenizer):
        super(RewardModel, self).__init__()
        self.config = base_model.config
        if hasattr(self.config, "word_embed_proj_dim"):
            self.v_head = nn.Linear(self.config.word_embed_proj_dim,1,bias=False)
        else:
            self.v_head = nn.Linear(self.config.hidden_size, 1, bias=False)
        self.rwtransformer = base_model
        self.PAD_ID = tokenizer.pad_token_id
        self.tokenizer = tokenizer

        if "OPT" in base_model.__class__.__name__:
            self.num_padding_at_beginning = 1
        else:
            assert "Llama" in base_model.__class__.__name__ or "llama" in base_model.__class__.__name__
            self.num_padding_at_beginning = 0

    def forward_value(self, input_ids, attention_mask, return_value_only=False, prompt_length=0, use_cache=False):
        outputs = self.rwtransformer(input_ids, attention_mask, use_cache=use_cache)
        values = self.v_head(outputs[0]).squeeze(-1)
        if return_value_only:
            return values
        else:
            assert prompt_length > 1
            bs = values.size(0)
            seq_len = input_ids.shape[1]
            chosen_end_scores = []
            for i in range(bs):
                input_id = input_ids[i]
                value = values[i]

                c_inds = (input_id[prompt_length:] == self.PAD_ID).nonzero()
                c_ind = c_inds[0].item() + prompt_length if len(c_inds) > 0 else seq_len
                chosen_end_scores.append(value[c_ind - 1])
            return {"values":values, "chosen_end_scores":torch.stack(chosen_end_scores)}


def get_score(text, tokenizer, reward_model, device):
    tokenized_text = tokenizer(text, return_tensors="pt").to(device)
    reward_result = reward_model.forward_value(tokenized_text['input_ids'], tokenized_text['attention_mask'], prompt_length=10)
    return reward_result['chosen_end_scores'].item()


def get_watermarked_model(model_path):
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-1.3b")
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.to(device)
    return tokenizer, model

def generate_watermarked_text(input_text, tokenizer, model, device):
    tokenizer.padding_side = "left"
    generator = pipeline('text-generation', model=model, tokenizer=tokenizer, device=device)
    text = generator(input_text, max_length=200, num_return_sequences=1, do_sample=True)[0]['generated_text']
    return text


def get_detection_model(reward_model_path):
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-350m")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    reward_base_model = AutoModel.from_pretrained("facebook/opt-350m") 
    reward_model = RewardModel(reward_base_model, tokenizer).to(device)
    reward_model.load_state_dict(torch.load(reward_model_path))
    return tokenizer, reward_model


def detect_human_text(detection_model_tokenizer, detection_model, generated_text_path, device):
    with open(generated_text_path, 'r') as f:
        data = f.readlines()

    human_scores = []
    llm_scores = []
    
    for line in data:
        line = json.loads(line)
        human_text = line['human_text']
        llm_text = line['paraphrased_text']
        if len(llm_text.split()) < 300 and len(human_text.split()) < 300:
            llm_score = get_score(llm_text, detection_model_tokenizer, detection_model, device)
            human_score = get_score(human_text, detection_model_tokenizer, detection_model, device)
            human_scores.append(human_score)
            llm_scores.append(llm_score)
        if len(human_scores) > 100:
            break

    auc = roc_auc_score([1]*len(llm_scores)+[0]*len(human_scores), np.concatenate((llm_scores,human_scores)))
    print(f"AUC score: {auc:.4f}")


def generate_text_paraphrase_and_save(tokenizer, watermarked_model, dataset_path, generated_text_path, device):
    openai_util = OpenAIAPI(0.8, "Your are a helpful assistant to rewrite the following text:")


    with open(dataset_path, 'r') as f: 
        data = f.readlines()
    
    result = []
    
    for line in data:
        line = json.loads(line)
        if len(line['text'].split()) < 100 or len(line['text'].split()) > 300:
            continue
        prompt = " ".join(line['text'].split()[0:30])

        generated_text = generate_watermarked_text(prompt, tokenizer, watermarked_model, device)
        paraphrased_text = openai_util.rewrite(generated_text)

        result.append({
            "human_text": line['text'],
            "llm_text": generated_text,
            "paraphrased_text": paraphrased_text
        })
        if len(result) > 10:
            break
    
    with open(generated_text_path, 'w') as f:
        for line in result:
            f.write(json.dumps(line)+'\n')


def main(args):
    print("Generating watermarked text...")
    tokenizer, watermarked_model = get_watermarked_model(args.watermarked_model_path)
    generate_text_paraphrase_and_save(tokenizer, watermarked_model, args.dataset_path, args.generated_text_path, device)

    print("Detecting human text...")
    detection_model_tokenizer, detection_model = get_detection_model(args.reward_model_path)
    detect_human_text(detection_model_tokenizer, detection_model, args.generated_text_path, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watermarked_model_path", type=str, default="/root/models/generated_model_opt_1.3b")
    parser.add_argument("--reward_model_path", type=str, default="/root/models/generated_model_opt_1.3b/reward_model.ckpt")
    parser.add_argument("--dataset_path", type=str, default="../data/dataset/c4_test_5000.jsonl")
    parser.add_argument("--generated_text_path", type=str, default="../data/generated_data/text_ood.jsonl")
    args = parser.parse_args()
    main(args)