from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from utils.load_model import load_model_and_tokenizer

class TextQualityEvaluator:

    def __init__(self, evaluation_config, device):
        # self.device = torch.device(
        #     "cuda:1" if torch.cuda.is_available() else "cpu")
        # self.model_path = evaluation_config.model_path
        # if not tokenizer:
        #     self.tokenizer = tokenizer
        # else:
        #     self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        # if "gpt2" in self.model_path:
        #     self.model = GPT2LMHeadModel.from_pretrained(self.model_path)
        # else:
        #     self.model = AutoModelForCausalLM.from_pretrained(self.model_path)
        self.evaluation_type = evaluation_config.evaluation_type
        # self.model.to(self.device)
        # self.model.eval()

        self.device = device
        self.model, self.tokenizer = load_model_and_tokenizer(evaluation_config.model_path)
        self.model_path = evaluation_config.model_path
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
        ).to(self.device)
        # self.model = model

    def calculate_perplexity(self, text):
        encodings = self.tokenizer(text, return_tensors="pt")
        encodings = {key: value.to(self.device) for key, value in encodings.items()}

        with torch.no_grad():
            outputs = self.model(**encodings, labels=encodings["input_ids"])
            log_likelihood = outputs.loss * encodings["input_ids"].shape[1]

        perplexity = torch.exp(log_likelihood / encodings["input_ids"].shape[1])
        return perplexity.item()

    def evaluate(self, data, data_key):
        if self.evaluation_type == "ppl":
            for item in data:
                item[f"{data_key}_perplexity"] = self.calculate_perplexity(
                    item[data_key]
                )