# python logits-training.py
from arrow import get
import torch

from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    AdamW,
    AutoTokenizer,
    AutoModelForCausalLM,
    OPTForCausalLM,
    LlamaForCausalLM,
    LlamaTokenizer,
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
import sys
from utils.dataset import C4Dataset
from utils.tq_evaluator import TextQualityEvaluator
from utils.watermark import getWatermarker, getWatermarkerConfigs, WatermarkedTextGenerator
from utils.load_model import load_model_and_tokenizer
from torch.utils.data import Dataset, DataLoader


class WatermarkTrainer:
    def __init__(self, config):
        tqdm.write(str(config))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config

        self.model, self.tokenizer = load_model_and_tokenizer(self.config.model_path)
        self.proxy_model, self.proxy_tokenizer = load_model_and_tokenizer(self.config.proxy_model_path)

        if config.remove_dropout:
            self.model.eval()
        else:
            self.model.train()
        self.proxy_model.eval()

        self.optimizer = AdamW(self.model.parameters(), lr=config.lr)

        # if config.hard_learning:
        #     self.train_dataset = C4Dataset(
        #         config.train_data_path,
        #         self.tokenizer,
        #         # model=self.proxy_model,
        #         config=config,
        #         # device=self.device,
        #         # watermark_batch_size=config.watermark.watermark_batch_size,
        #     )
        # else:
        # self.train_dataset = C4Dataset(config.train_data_path, self.tokenizer)

        # self.train_loader = DataLoader(self.train_dataset,
        #                                batch_size=config.batch_size,
        #                                shuffle=True)
        # self.eval_dataset = C4Dataset(config.eval_data_path,
        #                               self.tokenizer,)
        # self.eval_loader = DataLoader(self.eval_dataset,
        #                               batch_size=config.batch_size,
        #                               shuffle=False)

        if config.hard_learning:
            self.hard_learning_loader = self.get_data_loader(
                data_path=config.train_data_path,
                tokenizer=self.tokenizer,
                batch_size=config.batch_size,
                shuffle=True,
                name="generated_text",
            )
        else:
            self.train_loader = self.get_data_loader(
                config.train_data_path, self.tokenizer, config.batch_size, shuffle=True
            )

        self.eval_loader = self.get_data_loader(
            config.eval_data_path, self.tokenizer, config.batch_size, shuffle=False
        )

        if config.further_fine_tuning:
            self.fine_tuning_loader = self.get_data_loader(
                config.fine_tuning_path, self.tokenizer, config.batch_size, shuffle=True
            )
            # self.fine_tuning_dataset = C4Dataset(
            #     config.fine_tuning_path,
            #     self.tokenizer,
            #     # fine_tuning_data=True,
            # )
            # self.fine_tuning_loader = DataLoader(self.fine_tuning_dataset,
            #                                      batch_size=config.batch_size,
            #                                      shuffle=True)

        # if config.watermark.watermark_type == "kgw":
        #     self.window_size = config.watermark.window_size

        self.watermarker = getWatermarker(config.watermark, self.tokenizer, self.device, model=self.model)
        self.batch_size = config.batch_size

        self.base_log_dir = config.base_log_dir
        self.log_dir = self.get_log_dir()

        self.watermark_text_generator = WatermarkedTextGenerator(
            config=self.config,
            device=self.device,
            model=self.proxy_model,
            tokenizer=self.tokenizer,
        )

        self.text_quality_evaluator = TextQualityEvaluator(
            evaluation_config=config.evaluation,
            device=self.device,
        )
        self.watermark_text_generator.preprocess_data(self.text_quality_evaluator, self.proxy_model)

        if config.use_wandb:
            if self.config.further_fine_tuning:
                if self.config.perturbation_aware:
                    wandb_name = f"tr_{config.train_data_path[16:18]}_ev_{config.eval_data_path[16:18]}_ff_{config.fine_tuning_path[16:18]}_perturb_{getWatermarkerConfigs(config.watermark)}"
                else:
                    wandb_name = f"tr_{config.train_data_path[16:18]}_ev_{config.eval_data_path[16:18]}_ff_{config.fine_tuning_path[16:18]}_{getWatermarkerConfigs(config.watermark)}"
            else:
                if self.config.perturbation_aware:
                    wandb_name = f"tr_{config.train_data_path[16:18]}_ev_{config.eval_data_path[16:18]}_perturb_{getWatermarkerConfigs(config.watermark)}"
                else:
                    wandb_name = f"tr_{config.train_data_path[16:18]}_ev_{config.eval_data_path[16:18]}_{getWatermarkerConfigs(config.watermark)}"
            wandb.init(project=config.wandb_project, name=wandb_name, dir=self.log_dir)

        self.loss_fct = torch.nn.KLDivLoss(reduction="batchmean", log_target=True)

        if config.perturbation_aware:
            self.hidden_states = {}
            self.rho = config.perturbation_rho

    def get_data_loader(self, data_path, tokenizer, batch_size, shuffle=True, name="text"):
        datset_set = C4Dataset(data_path, tokenizer, name=name)
        data_loader = DataLoader(datset_set, batch_size=batch_size, shuffle=shuffle)
        return data_loader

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
            # elif self.config.loss_type == "abs":
            #     loss = F.l1_loss(actual_difference,
            #                      target_difference,
            #                      reduction="mean")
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
            log_dir_name = f"kgw/{self.config.model_path.split('/')[1]}/batch_size_{self.config.batch_size}_lr_{self.config.lr}_delta_{self.config.delta}_loss_type_{self.config.loss_type}_hash_key_{self.config.watermark.hash_key}_delta_type_{self.config.delta_type}_{time_str}"
        elif self.config.watermark.watermark_type == "aar":
            log_dir_name = f"aar/{self.config.model_path.split('/')[1]}/batch_size_{self.config.batch_size}_lr_{self.config.lr}_loss_type_{self.config.loss_type}_k_{self.config.watermark.k}_{time_str}"
        elif self.config.watermark.watermark_type == "kth":
            log_dir_name = f"kth/{self.config.model_path.split('/')[1]}/batch_size_{self.config.batch_size}_lr_{self.config.lr}_loss_type_{self.config.loss_type}_keyLen_{self.config.watermark.key_len}_randomShift_{self.config.watermark.random_shift}_numShifts_{self.config.watermark.num_shifts}_{time_str}"
        full_log_dir = f"{self.base_log_dir}/{log_dir_name}"
        os.makedirs(full_log_dir, exist_ok=True)
        return full_log_dir

    def get_kld_loss(self, logits, proxy_logits, input_ids):
        proxy_logits = self.watermarker.watermark_logits(input_ids, proxy_logits)
        return self.loss_fct(
            torch.nn.functional.log_softmax(logits, dim=-1), torch.nn.functional.log_softmax(proxy_logits, dim=-1)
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
        self.fine_tuning_optimizer = Adam(self.model.parameters(), lr=self.config.finetuning_lr)
        device = self.device

        for step, batch in tqdm(
            enumerate(self.fine_tuning_loader),
            total=len(self.fine_tuning_loader),
            desc="Further Fine-tuning:",
        ):
            inputs, masks = batch
            inputs, masks = (inputs.to(device), masks.to(device))
            outputs = self.model(inputs, attention_mask=masks, labels=inputs)
            loss = outputs.loss

            self.fine_tuning_optimizer.zero_grad()
            loss.backward()
            self.fine_tuning_optimizer.step()
            if step % 100 == 0:
                tqdm.write(f"Step {step}, Loss: {loss.item()}")
                self.test_generate_text(step, "f_")

                self.model.eval()
                if self.config.ft_layer_output_differences or self.config.ft_layer_param_differences:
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
                            param_kl_divs, param_mses = self.compute_layer_param_differences(
                                self.model, self.proxy_model
                            )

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
            if step % 1000 == 0:
                self.save_pretrained_model(step=step, name="further_finetuned_model")
        self.save_pretrained_model(step=None, name="further_finetuned_model")

    def train_model(self):
        for step, batch in tqdm(
            enumerate(self.train_loader),
            total=len(self.train_loader),
            desc="Training Progress",
        ):
            inputs, masks = batch
            inputs = inputs.to(self.device)
            masks = masks.to(self.device)

            proxy_logits = self.proxy_model(input_ids=inputs, attention_mask=masks).logits.to(self.device)

            self.optimizer.zero_grad()
            if self.config.perturbation_aware:
                outputs = self.perturb_method(inputs, masks, proxy_logits)
            else:
                outputs = self.model(input_ids=inputs.to(self.device), attention_mask=masks.to(self.device))
            logits = outputs.logits

            assert proxy_logits.size() == logits.size()

            loss = self.get_kld_loss(logits, proxy_logits, inputs)

            loss.backward()
            self.optimizer.step()
            if step % 100 == 0:
                tqdm.write(f"Step {step}, Loss: {loss.item()}")
                if self.config.use_wandb:
                    wandb.log({"loss": loss.item(), "step": step})

                self.model.eval()
                if self.config.t_layer_output_differences or self.config.t_layer_param_differences:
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
                        if self.config.t_layer_output_differences:
                            output_kl_divs, output_mses = self.compute_layer_output_differences(
                                model_outputs, proxy_model_outputs
                            )
                        if self.config.t_layer_param_differences:
                            param_kl_divs, param_mses = self.compute_layer_param_differences(
                                self.model, self.proxy_model
                            )
                    if self.config.use_wandb:
                        if self.config.t_layer_output_differences:
                            wandb.log(
                                {f"kl_div_layer_{i}": kl_div for i, kl_div in enumerate(output_kl_divs)},
                                step=step,
                            )
                            wandb.log(
                                {f"mse_layer_{i}": mse for i, mse in enumerate(output_mses)},
                                step=step,
                            )
                        if self.config.t_layer_param_differences:
                            wandb.log(
                                {f"param_kld_{key}": value for key, value in param_kl_divs.items()},
                                step=step,
                            )
                            wandb.log(
                                {f"param_mse_{key}": value for key, value in param_mses.items()},
                                step=step,
                            )

                self.model.train()

            if step % 100 == 0:
                self.test_generate_text(step, prefix="t_")
            if step % 1000 == 0:
                self.save_pretrained_model(step=step, name="trained_model")
            if step > self.config.max_training_steps:
                break

        self.save_pretrained_model(step=None, name="trained_model")

    def hard_learning(self):
        self.model.train()
        self.hard_learning_optimizer = Adam(self.model.parameters(), lr=self.config.lr)
        device = self.device

        for step, batch in tqdm(
            enumerate(self.hard_learning_loader),
            total=len(self.hard_learning_loader),
            desc="Hard Learning Progress:",
        ):
            inputs, masks = batch
            inputs, masks = (
                inputs.to(device),
                masks.to(device),
            )
            outputs = self.model(inputs, attention_mask=masks, labels=inputs)
            loss = outputs.loss

            self.hard_learning_optimizer.zero_grad()
            loss.backward()
            self.hard_learning_optimizer.step()
            if step % 100 == 0:
                tqdm.write(f"Step {step}, Loss: {loss.item()}")
                if self.config.use_wandb:
                    wandb.log({"loss": loss.item(), "step": step})
            if step % 1000 == 0:
                self.test_generate_text(step)
                self.save_pretrained_model(step=step, name="hard_learning_model")
            if step > self.config.max_training_steps:
                break
        self.save_pretrained_model(step=None, name="hard_learning_model")

    def save_model(self, step=None, name="model"):
        if step == None:
            model_save_path = os.path.join(self.log_dir, f"{name}.pth")
        else:
            model_save_path = os.path.join(self.log_dir, f"{name}_step_{step}.pth")
        torch.save(self.model.state_dict(), model_save_path)

    def save_pretrained_model(self, step=None, dir=None, name="model"):
        if dir == None:
            dir = self.log_dir
        if step == None:
            model_save_path = os.path.join(dir, f"{name}")
        else:
            model_save_path = os.path.join(dir, f"{name}_step_{step}")
        self.model.save_pretrained(model_save_path)

    def _compute_differences(self, logits, proxy_logits, ids):
        return (logits[:, :, ids] - proxy_logits[:, :, ids]).view(-1)

    def test_generate_text(self, step, prefix=""):
        self.model.eval()
        data = self.watermark_text_generator.generate_text(self.model, with_watermark=False)
        self.model.train()

        self.text_quality_evaluator.evaluate(data, "generated_text")
        ## calculate mean and std of detector_score_origin and detector_score_generated and origin_watermark_text
        detector_score_origin = [item["detector_score_origin"] for item in data]
        detector_score_generated = [item["detector_score_generated"] for item in data]
        detector_score_origin_watermark = [item["detector_score_origin_watermark"] for item in data]
        mean_detector_score_origin = np.mean(detector_score_origin)
        mean_detector_score_generated = np.mean(detector_score_generated)
        std_detector_score_origin = np.std(detector_score_origin)
        std_detector_score_generated = np.std(detector_score_generated)
        mean_detector_score_origin_watermark = np.mean(detector_score_origin_watermark)
        std_detector_score_origin_watermark = np.std(detector_score_origin_watermark)

        ppl_origin = [item["origin_text_perplexity"] for item in data]
        ppl_origin_watermark = [item["origin_watermark_text_perplexity"] for item in data]
        ppl_generated = [item["generated_text_perplexity"] for item in data]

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


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: DictConfig) -> None:
    trainer = WatermarkTrainer(cfg)
    if cfg.hard_learning:
        trainer.hard_learning()
    else:
        if cfg.watermark_training:
            trainer.train_model()
    if cfg.further_fine_tuning:
        tqdm.write("Starting Further Fine-tuning!")
        trainer.further_fine_tuning()


if __name__ == "__main__":
    main()
