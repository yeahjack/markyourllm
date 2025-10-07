# This file is for hard learning (directly learn watermarks from watermarked texts rather than logits)
# python text-training.py

from arrow import get
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    AdamW,
    AutoTokenizer,
    AutoModelForCausalLM,
)
import json
from torch.nn import functional as F
import numpy as np
from torch.optim import SGD, Adam
import argparse
import wandb
from omegaconf import OmegaConf
from datetime import datetime
import os
from tqdm import tqdm
import itertools
import time
from transformers import LogitsProcessorList
import hydra
from omegaconf import DictConfig
from watermark import WatermarkLogitsProcessor, WatermarkWindow
import sys
from utils.tq_evaluator import TextQualityEvaluator
from utils.watermark import WatermarkedTextGenerator
from utils.dataset import C4Dataset


def getWatermarker(watermark_config, tokenizer, device):
    if watermark_config.watermark_type == "kgw":
        from LLM_Watermark.kgw import KGWWatermark

        return KGWWatermark(
            hashing_key=watermark_config.hash_key,
            delta=watermark_config.delta,
            window_size=watermark_config.window_size,
            tokenizer=tokenizer,
            device=device,
        )
    elif watermark_config.watermark_type == "aar":
        from LLM_Watermark.aar import AarWatermark

        return AarWatermark(vocab_size=tokenizer.vocab_size, k=watermark_config.k, tokenizer=tokenizer, device=device)
    elif watermark_config.watermark_type == "kth":
        from LLM_Watermark.kth import KTHWatermark

        return KTHWatermark(
            vocab_size=tokenizer.vocab_size,
            key_len=watermark_config.key_len,
            device=device,
            random_shift=watermark_config.random_shift,
            num_shifts=watermark_config.num_shifts,
            tokenizer=tokenizer,
        )
    else:
        raise NotImplementedError(f"Watermark type {watermark_config.watermark_type} not implemented")


def getWatermarkrConfigs(watermark_config):
    if watermark_config.watermark_type == "kgw":
        return f"kgw_hashKey_{watermark_config.hash_key}_delta_{watermark_config.delta}_gamma_{watermark_config.gamma}_windowSize_{watermark_config.window_size}"
    elif watermark_config.watermark_type == "aar":
        return f"aar_k_{watermark_config.k}"
    elif watermark_config.watermark_type == "kth":
        return f"kth_keyLen_{watermark_config.key_len}_randomShift_{watermark_config.random_shift}_numShifts_{watermark_config.num_shifts}"
    else:
        raise NotImplementedError(f"Watermark type {watermark_config.watermark_type} not implemented")


class C4Dataset(Dataset):
    def __init__(
        self,
        file_path,
        tokenizer,
        fine_tuning_data=False,
        model=None,
        config=None,
        device=None,
        watermark_batch_size=10,
        max_length=512,
    ):
        self.tokenizer = tokenizer
        self.samples = []
        self.max_length = max_length
        self.fine_tuning_data = fine_tuning_data
        hard_learning_filename = f"data/WMText_{config.train_data_path.split('/')[-1].split('.')[0]}_{getWatermarkrConfigs(config.watermark)}.pt"
        if not (os.path.exists(hard_learning_filename)):
            with open(file_path, "r", encoding="utf-8") as file:
                for line in file:
                    data = json.loads(line)
                    self.samples.append(data["text"])

        if os.path.exists(hard_learning_filename):
            self.samples = torch.load(hard_learning_filename)
        else:
            for text in self.samples:
                words = text.split()
                if len(words) < config.watermark.max_new_tokens or len(words) > 2 * config.watermark.max_new_tokens:
                    continue
                words = words[: config.watermark.prompt_length]
                text = " ".join(words)
            watermark_text_generator = WatermarkedTextGenerator(
                config.watermark, config.model_path, config, tokenizer=tokenizer
            )
            generation_config = watermark_text_generator.get_base_generation_config()
            watermarker = getWatermarker(config.watermark, tokenizer, device)
            generation_config["logits_processor"] = LogitsProcessorList([WatermarkLogitsProcessor(watermarker)])
            for i in tqdm(range(0, len(self.samples), watermark_batch_size), desc="Watermarking the dataset: "):
                batch_indices = range(i, min(i + watermark_batch_size, len(self.samples)))
                prompts = [self.samples[j] for j in batch_indices]
                inputs = tokenizer(
                    prompts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length
                ).to(device)
                with torch.no_grad():
                    outputs = model.generate(**inputs, **generation_config)
                generated_texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                for batch_idx, generated_text in enumerate(generated_texts):
                    self.samples[i + batch_idx] = generated_text
            torch.save(self.samples, hard_learning_filename)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            self.samples[idx],
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
        )
        labels = encoded.input_ids.clone()
        labels[:, :-1] = encoded.input_ids[:, 1:]
        labels[:, -1] = -100  # Ignore index (PyTorch convention)
        return encoded.input_ids[0], encoded.attention_mask[0], labels[0]


class WatermarkedTextGenerator:
    def __init__(self, watermark_config, model_path, config, tokenizer=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not tokenizer:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            if "gpt2" in model_path:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.padding_side = "left"
        self.watermark_model = getWatermarker(watermark_config, self.tokenizer, self.device)
        # self.watermark_model = WatermarkWindow(
        #     self.device,
        #     watermark_config.window_size,
        #     self.tokenizer,
        #     watermark_config.gamma,
        #     watermark_config.delta,
        #     watermark_config.hash_key,
        # )
        self.logits_processor = WatermarkLogitsProcessor(self.watermark_model)
        self.watermark_config = watermark_config
        self.config = config

    def get_base_generation_config(self):
        generation_config = {
            "max_new_tokens": self.watermark_config.max_new_tokens,
            "no_repeat_ngram_size": 4,
            "use_cache": True,
        }
        if self.watermark_config.decode_method == "sample":
            generation_config["do_sample"] = True
        else:
            generation_config["do_sample"] = False
            generation_config["num_beams"] = self.watermark_config.beam_size

        if "gpt2" in self.config.proxy_model_path:
            generation_config["pad_token_id"] = self.tokenizer.eos_token_id

        return generation_config

    def get_input_data(self, mode="test"):
        # path = self.watermark_config.data_path OR self.config.train_data_path
        input_data = []
        if mode == "test":
            path = self.watermark_config.data_path
        elif mode == "train":
            path = self.config.train_data_path
        else:
            raise NotImplementedError("Not implemented mode, please retry.")
        with open(path, "r") as f:
            lines = f.readlines()
        for line in lines:
            data = json.loads(line)
            text = data["text"]
            words = text.split()
            if (
                len(words) < self.watermark_config.max_new_tokens
                or len(words) > 2 * self.watermark_config.max_new_tokens
            ):
                continue
            words = words[: self.watermark_config.prompt_length]
            begin_text = " ".join(words)
            if mode == "test":
                input_data.append({"prompt": begin_text, "test_origin_text": text})
            elif mode == "train":
                input_data.append({"prompt": begin_text, "train_origin_text": text})
            if len(input_data) >= self.watermark_config.generation_number:
                break
        return input_data

    def preprocess_data(self, text_quality_evaluator, model):
        self.input_data = self.get_input_data(mode="test")
        text_quality_evaluator.evaluate(self.input_data, "test_origin_text")
        self.input_data = self.generate_text(model, mode="test", with_watermark=True, new_key="test_origin_watermark")
        text_quality_evaluator.evaluate(self.input_data, "test_origin_watermark_text")
        if self.config.test_text_from_training:
            self.input_data_train = self.get_input_data(mode="train")
            text_quality_evaluator.evaluate(self.input_data_train, "train_origin_text")
            self.input_data_train = self.generate_text(
                model, mode="train", with_watermark=True, new_key="train_origin_watermark"
            )
            text_quality_evaluator.evaluate(self.input_data_train, "train_origin_watermark_text")

    def generate_text(self, model, mode="test", with_watermark=False, new_key="test_generated", batch_size=200):
        generation_config = self.get_base_generation_config()
        if with_watermark:
            generation_config["logits_processor"] = LogitsProcessorList([self.logits_processor])
        if mode == "test":
            input_data = self.input_data
        elif mode == "train":
            input_data = self.input_data_train
        else:
            raise NotImplementedError("Not implemented mode, please retry.")

        for i in range(0, len(input_data), batch_size):
            batch_indices = range(i, min(i + batch_size, len(input_data)))
            prompts = [input_data[j]["prompt"] for j in batch_indices]
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)

            with torch.no_grad():
                outputs = model.generate(**inputs, **generation_config)

            for batch_idx, output in enumerate(outputs):
                generated_text = self.tokenizer.decode(output, skip_special_tokens=True)
                detector_score_generated = self.watermark_model.detect(generated_text)
                if mode == "test":
                    detector_score_origin = self.watermark_model.detect(input_data[i + batch_idx]["test_origin_text"])
                elif mode == "train":
                    detector_score_origin = self.watermark_model.detect(input_data[i + batch_idx]["train_origin_text"])

                input_data[i + batch_idx][f"{new_key}_text"] = generated_text
                input_data[i + batch_idx][f"detector_score_{new_key}"] = detector_score_generated
                input_data[i + batch_idx]["detector_score_origin"] = detector_score_origin
        return input_data


class TextQualityEvaluator:
    def __init__(self, evaluation_config, tokenizer=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = evaluation_config.model_path
        if not tokenizer:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if "gpt2" in self.model_path:
            self.model = GPT2LMHeadModel.from_pretrained(self.model_path)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path)
        self.evaluation_type = evaluation_config.evaluation_type
        self.model.to(self.device)
        self.model.eval()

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
                item[f"{data_key}_perplexity"] = self.calculate_perplexity(item[data_key])


def custom_loss(output, target, pos_weight=1.0, neg_weight=1.0):
    """
    Custom loss function that applies different weights to positive and negative errors.

    Parameters:
    - output: the predicted values
    - target: the ground truth values
    - pos_weight: the weight to apply to positive errors (output > target)
    - neg_weight: the weight to apply to negative errors (output < target)

    Returns:
    - loss: the computed loss value
    """
    error = output - target
    pos_error = torch.where(error > 0, error, torch.zeros_like(error))
    neg_error = torch.where(
        error < 0, -error, torch.zeros_like(error)
    )  # Make negative errors positive for calculation

    loss = pos_weight * pos_error.mean() + neg_weight * neg_error.mean()
    return loss


class WatermarkTrainer:
    def __init__(self, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GPT2LMHeadModel.from_pretrained(config.model_path)
        self.proxy_model = GPT2LMHeadModel.from_pretrained(config.proxy_model_path)
        if config.remove_dropout:
            self.model.eval()  # ! Set the model to evaluation mode to avoid the dropout layer
        else:
            self.model.train()
        self.proxy_model.eval()

        self.model.to(self.device)
        self.proxy_model.to(self.device)

        self.optimizer = AdamW(self.model.parameters(), lr=config.lr)

        self.tokenizer = GPT2Tokenizer.from_pretrained(config.model_path)
        if "gpt2" in config.model_path:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"

        self.train_dataset = C4Dataset(
            config.train_data_path,
            self.tokenizer,
            model=self.proxy_model,
            config=config,
            device=self.device,
            watermark_batch_size=config.watermark.watermark_batch_size,
        )

        self.train_loader = DataLoader(self.train_dataset, batch_size=config.batch_size, shuffle=True)
        self.eval_dataset = C4Dataset(config.eval_data_path, self.tokenizer, config=config)
        self.eval_loader = DataLoader(self.eval_dataset, batch_size=config.batch_size, shuffle=False)
        if config.further_fine_tuning:
            self.fine_tuning_dataset = C4Dataset(
                config.fine_tuning_path, self.tokenizer, fine_tuning_data=True, config=config
            )
            self.fine_tuning_loader = DataLoader(self.fine_tuning_dataset, batch_size=config.batch_size, shuffle=True)

        self.config = config
        if config.watermark.watermark_type == "kgw":
            self.window_size = config.watermark.window_size

        self.watermarker = getWatermarker(config.watermark, self.tokenizer, self.device)

        self.batch_size = config.batch_size

        self.base_log_dir = config.base_log_dir
        self.log_dir = self.get_log_dir()

        self.watermark_text_generator = WatermarkedTextGenerator(
            config.watermark, config.model_path, config, tokenizer=self.tokenizer
        )

        self.text_quality_evaluator = TextQualityEvaluator(config.evaluation, tokenizer=self.tokenizer)

        self.watermark_text_generator.preprocess_data(self.text_quality_evaluator, self.proxy_model)
        # ! construct wandb name using batch_size, lr, delta, loss_type, hash_key and delta_type
        if config.use_wandb:
            # wandb_name = f"batch_size_{config.batch_size}_lr_{config.lr}_delta_{config.delta}_loss_type_{config.loss_type}_hash_key_{config.watermark.hash_key}_delta_type_{config.delta_type}_steps_{config.max_training_steps}"
            if self.config.further_fine_tuning:
                if self.config.perturbation_aware:
                    wandb_name = f"tr_{config.train_data_path[16:18]}_ev_{config.eval_data_path[16:18]}_ff_{config.fine_tuning_path[16:18]}_perturb_{getWatermarkrConfigs(config.watermark)}"
                else:
                    wandb_name = f"tr_{config.train_data_path[16:18]}_ev_{config.eval_data_path[16:18]}_ff_{config.fine_tuning_path[16:18]}_{getWatermarkrConfigs(config.watermark)}"
            else:
                if self.config.perturbation_aware:
                    wandb_name = f"tr_{config.train_data_path[16:18]}_ev_{config.eval_data_path[16:18]}_perturb_{getWatermarkrConfigs(config.watermark)}"
                else:
                    wandb_name = f"tr_{config.train_data_path[16:18]}_ev_{config.eval_data_path[16:18]}_{getWatermarkrConfigs(config.watermark)}"
            wandb.init(project=config.wandb_project, name=wandb_name, dir=self.log_dir)

        ## ! save config into self.log_dir
        with open(f"{self.log_dir}/config.yaml", "w") as f:
            OmegaConf.save(config, f)

        if config.loss_type == "kld":
            self.loss_fct = torch.nn.KLDivLoss(reduction="batchmean", log_target=True)

        # Perturbation-aware methods
        if config.perturbation_aware:
            self.hidden_states = {}
            self.rho = config.perturbation_rho

    def perturb_method(self, inputs, masks, proxy_logits):
        self.model.zero_grad()
        self.hidden_states = {}

        def save_hidden_states_hook(module, input, output):
            self.hidden_states[module] = output

        handles = []
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Linear):
                handle = module.register_forward_hook(save_hidden_states_hook)
                handles.append(handle)

        outputs = self.model(input_ids=inputs, attention_mask=masks)
        logits = outputs.logits

        for handle in handles:
            handle.remove()

        if self.config.loss_type == "kld":
            loss = self.get_kld_loss(logits, proxy_logits, inputs)
        else:
            target_difference = torch.zeros_like(logits)
            target_difference = self.get_target_differece(target_difference, inputs)

            actual_difference = logits - proxy_logits
            if self.config.loss_type == "mse":
                loss = F.mse_loss(actual_difference, target_difference, reduction="mean")
            # elif self.config.loss_type == "custom":
            #     loss = custom_loss(actual_difference,
            #                        target_difference,
            #                        pos_weight=1.0,
            #                        neg_weight=1.0)
            elif self.config.loss_type == "abs":
                loss = F.l1_loss(actual_difference, target_difference, reduction="mean")

        hidden_grads = torch.autograd.grad(loss, self.hidden_states.values(), retain_graph=True, allow_unused=True)
        hidden_grads = {module: grad for module, grad in zip(self.hidden_states.keys(), hidden_grads)}
        grad_norm = torch.norm(torch.stack([grad.norm() for grad in hidden_grads.values()]), p=2)
        perturbations = {
            module: (self.rho * grad / grad_norm if grad is not None else torch.zeros_like(self.hidden_states[module]))
            for module, grad in hidden_grads.items()
        }

        def perturb_hidden_states_hook(module, input, output):
            return output + perturbations[module]

        handles = []
        for module in self.hidden_states.keys():
            handle = module.register_forward_hook(perturb_hidden_states_hook)
            handles.append(handle)

        outputs = self.model(input_ids=inputs, attention_mask=masks)

        for handle in handles:
            handle.remove()

        return outputs

    def get_log_dir(self):
        time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if self.config.watermark.watermark_type == "kgw":
            log_dir_name = f"batch_size_{self.config.batch_size}_lr_{self.config.lr}_delta_{self.config.delta}_loss_type_{self.config.loss_type}_hash_key_{self.config.watermark.hash_key}_delta_type_{self.config.delta_type}_{time_str}"
        elif self.config.watermark.watermark_type == "aar":
            log_dir_name = f"batch_size_{self.config.batch_size}_lr_{self.config.lr}_loss_type_{self.config.loss_type}_k_{self.config.watermark.k}_{time_str}"
        elif self.config.watermark.watermark_type == "kth":
            log_dir_name = f"batch_size_{self.config.batch_size}_lr_{self.config.lr}_loss_type_{self.config.loss_type}_keyLen_{self.config.watermark.key_len}_randomShift_{self.config.watermark.random_shift}_numShifts_{self.config.watermark.num_shifts}_{time_str}"
        full_log_dir = f"{self.base_log_dir}/{log_dir_name}"
        os.makedirs(full_log_dir, exist_ok=True)
        return full_log_dir

    def get_kld_loss(self, logits, proxy_logits, input_ids):
        proxy_logits = self.watermarker.watermark_logits(input_ids, proxy_logits)
        # import ipdb; ipdb.set_trace()
        return (
            self.loss_fct(
                torch.nn.functional.log_softmax(logits, dim=-1),
                torch.nn.functional.log_softmax(proxy_logits, dim=-1),
            )
            / logits.shape[1]
        )

    def compute_layer_output_differences(self, model_outputs, proxy_model_outputs):
        kl_divs = []
        mses = []

        for model_hidden, proxy_hidden in zip(model_outputs.hidden_states, proxy_model_outputs.hidden_states):
            kl_div = F.kl_div(
                F.log_softmax(model_hidden, dim=-1),
                F.softmax(proxy_hidden, dim=-1),
                reduction="batchmean",
            )
            mse = F.mse_loss(model_hidden, proxy_hidden)

            kl_divs.append(kl_div.item())
            mses.append(mse.item())

        return kl_divs, mses

    # model merging
    def compute_layer_param_differences(self, model, proxy_model):
        kl_divs = {}
        mses = {}
        for (name, model_param), (_, proxy_param) in zip(model.named_parameters(), proxy_model.named_parameters()):
            if name.startswith("transformer."):
                name = name[12:]
            kl_div = F.kl_div(
                F.log_softmax(model_param, dim=-1),
                F.softmax(proxy_param, dim=-1),
                reduction="batchmean",
            )
            mse = F.mse_loss(model_param, proxy_param)

            kl_divs[name] = kl_div.item()
            mses[name] = mse.item()
        return kl_divs, mses

    def further_fine_tuning(self):
        self.model.train()
        device = self.device

        for step, batch in enumerate(self.fine_tuning_dataset):
            inputs, masks, labels = batch
            inputs, masks, labels = (
                inputs.to(device),
                masks.to(device),
                labels.to(device),
            )

            outputs = self.model(inputs, attention_mask=masks, labels=inputs)
            loss = outputs.loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if step % 100 == 0:
                tqdm.write(f"Step {step}, Loss: {loss.item()}")
                self.test_generate_text(step, "f_", mode="test")

                self.model.eval()
                with torch.no_grad():
                    model_outputs = self.model(
                        input_ids=inputs,
                        attention_mask=masks,
                        output_hidden_states=True,
                    )
                    proxy_model_outputs = self.proxy_model(
                        input_ids=inputs,
                        attention_mask=masks,
                        output_hidden_states=True,
                    )
                    if self.config.ft_layer_output_differences:
                        output_kl_divs, output_mses = self.compute_layer_output_differences(
                            model_outputs, proxy_model_outputs
                        )
                    if self.config.ft_layer_param_differences:
                        param_kl_divs, param_mses = self.compute_layer_param_differences(self.model, self.proxy_model)
                if self.config.use_wandb:
                    if self.config.ft_layer_output_differences:
                        wandb.log(
                            {f"ft_output_kl_div_layer_{i}": kl_div for i, kl_div in enumerate(output_kl_divs)},
                            step=step,
                        )
                        wandb.log(
                            {f"ft_output_mse_layer_{i}": mse for i, mse in enumerate(output_mses)},
                            step=step,
                        )
                    if self.config.ft_layer_param_differences:
                        wandb.log(
                            {f"ft_param_kld_{key}": value for key, value in param_kl_divs.items()},
                            step=step,
                        )
                        wandb.log(
                            {f"ft_param_mse_{key}": value for key, value in param_mses.items()},
                            step=step,
                        )

                self.model.train()

    def train_model(self):
        self.model.train()
        device = self.device

        for step, batch in tqdm(
            enumerate(self.train_loader), total=len(self.train_loader), desc="Hard Learning Progress:"
        ):
            inputs, masks, labels = batch
            inputs, masks, labels = inputs.to(device), masks.to(device), labels.to(device)
            outputs = self.model(inputs, attention_mask=masks, labels=inputs)
            loss = outputs.loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if step % 100 == 0:
                self.test_model()
                tqdm.write(f"Step {step}, Loss: {loss.item()}")
                if self.config.use_wandb:
                    wandb.log({"loss": loss.item(), "step": step})
            if step % 1000 == 0:
                self.test_generate_text(step, mode="test")
            if step > self.config.max_training_steps:
                tqdm.write("Training Complete.")
                break

        if self.config.test_text_from_training:
            self.test_generate_text(mode="train", step=None)

    def save_model(self, step):
        model_save_path = os.path.join(self.log_dir, "model_step_{}.pth".format(step))
        torch.save(self.model.state_dict(), model_save_path)

    def _compute_differences(self, logits, proxy_logits, ids):
        return (logits[:, :, ids] - proxy_logits[:, :, ids]).view(-1)

    def test_model(self, max_batches=8):
        pass

    def test_generate_text(self, step, prefix="", mode="test"):
        self.model.eval()
        if mode == "test":
            data = self.watermark_text_generator.generate_text(
                self.model, with_watermark=False, mode="test", new_key="test_generated"
            )
        elif mode == "train":
            data = self.watermark_text_generator.generate_text(
                self.model, with_watermark=False, mode="train", new_key="train_generated"
            )
        self.model.train()
        # import ipdb; ipdb.set_trace()
        self.text_quality_evaluator.evaluate(data, f"{mode}_generated_text")
        ## calculate mean and std of detector_score_origin and detector_score_generated and origin_watermark_text
        # import ipdb; ipdb.set_trace()
        detector_score_origin = [item["detector_score_origin"] for item in data]
        detector_score_generated = [item[f"detector_score_{mode}_generated"] for item in data]
        detector_score_origin_watermark = [item[f"detector_score_{mode}_origin_watermark"] for item in data]
        mean_detector_score_origin = np.mean(detector_score_origin)
        mean_detector_score_generated = np.mean(detector_score_generated)
        std_detector_score_origin = np.std(detector_score_origin)
        std_detector_score_generated = np.std(detector_score_generated)
        mean_detector_score_origin_watermark = np.mean(detector_score_origin_watermark)
        std_detector_score_origin_watermark = np.std(detector_score_origin_watermark)

        ppl_origin = [item[f"{mode}_origin_text_perplexity"] for item in data]
        ppl_origin_watermark = [item[f"{mode}_origin_watermark_text_perplexity"] for item in data]
        ppl_generated = [item[f"{mode}_generated_text_perplexity"] for item in data]

        if self.config.use_wandb:
            wandb.log(
                {
                    prefix + "mean_detector_score_origin": mean_detector_score_origin,
                    prefix + "mean_detector_score_generated": mean_detector_score_generated,
                    prefix + "mean_detector_score_minus_origin": mean_detector_score_generated
                    - mean_detector_score_origin,
                    prefix + "std_detector_score_origin": std_detector_score_origin,
                    prefix + "std_detector_score_generated": std_detector_score_generated,
                    prefix + "mean_detector_score_origin_watermark": mean_detector_score_origin_watermark,
                    prefix + "std_detector_score_origin_watermark": std_detector_score_origin_watermark,
                    prefix + "mean_ppl_origin": np.mean(ppl_origin),
                    prefix + "mean_ppl_origin_watermark": np.mean(ppl_origin_watermark),
                    prefix + "mean_ppl_generated": np.mean(ppl_generated),
                }
            )
        if step != None:
            tqdm.write(
                f"Step {step}, Mean Detect Score Origin: {mean_detector_score_origin}, Mean Detect Score Generated: {mean_detector_score_generated}"
            )
            tqdm.write(
                f"Step {step}, Std Detect Score Origin: {std_detector_score_origin}, Std Detect Score Generated: {std_detector_score_generated}"
            )
            tqdm.write(
                f"Step {step}, Mean Detect Score Origin Watermark: {mean_detector_score_origin_watermark}, Std Detect Score Origin Watermark: {std_detector_score_origin_watermark}"
            )
            tqdm.write(
                f"Step {step}, Mean PPL Origin: {np.mean(ppl_origin)}, Mean PPL Origin Watermark: {np.mean(ppl_origin_watermark)}, Mean PPL Generated: {np.mean(ppl_generated)}"
            )

            ### save the generated data
            with open(f"{self.log_dir}/generated_data_step_{step}.json", "w") as f:
                json.dump(data, f, indent=2)

        return (
            mean_detector_score_origin,
            mean_detector_score_generated,
            std_detector_score_origin,
            std_detector_score_generated,
        )


@hydra.main(version_base=None, config_path="config", config_name="config_text_learning")
def main(cfg: DictConfig) -> None:
    trainer = WatermarkTrainer(cfg)
    trainer.train_model()
    if cfg.further_fine_tuning:
        trainer.further_fine_tuning()


if __name__ == "__main__":
    main()
