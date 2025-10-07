from transformers import GPT2LMHeadModel, AutoModelForCausalLM, AutoTokenizer
import torch


def load_model_and_tokenizer(model_path):
    if "gpt2" in model_path:
        model = GPT2LMHeadModel.from_pretrained(model_path, torch_dtype=torch.bfloat16)
        # tokenizer = AutoTokenizer.from_pretrained(model_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        )
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=model_path, use_fast=True
        )
    except BaseException:
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=model_path
        )
    if "opt" in model_path.lower():
        tokenizer.padding_side = "left"
    if "gpt2" in model_path.lower():
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
    elif "llama" in model_path.lower():
        tokenizer.padding_side = "left"
        tokenizer.pad_token = "[PAD]"
    elif "pythia" in model_path.lower():
        tokenizer.pad_token = "<pad>"
        tokenizer.padding_side = "left"
    return model, tokenizer
