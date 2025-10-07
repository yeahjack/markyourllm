from __future__ import annotations
from math import sqrt
import scipy.stats
import numpy as np
import torch
from transformers import LogitsProcessor
from transformers import BertModel, AutoTokenizer

import random
import os
import json


class WatermarkBase:
    def __init__(
        self,
        gamma: float,
        delta: float,
        target_tokenizer,
        model=None,
    ):
        self.target_tokenizer = target_tokenizer
        self.vocab_size = model.config.vocab_size
        self.gamma = gamma
        self.delta = delta

    def _get_greenlist_ids(self, input_ids: torch.LongTensor):
        pass

    def _compute_z_score(self, observed_count, T):
        expected_count = self.gamma
        numer = observed_count - expected_count * T
        denom = sqrt(T * expected_count * (1 - expected_count))
        z = numer / denom
        return z

    def _compute_p_value(self, z):
        p_value = scipy.stats.norm.sf(z)
        return p_value

    def detect(self, text):
        pass

    def _get_bias(self, input_ids: torch.LongTensor) -> list[int]:
        green_list_ids = self._get_greenlist_ids(input_ids).cpu().numpy()
        bias = np.zeros(self.vocab_size, dtype=int)
        bias[green_list_ids] = 1
        return bias


class WatermarkWindow(WatermarkBase):
    def __init__(
        self,
        device,
        window_size,
        target_tokenizer,
        gamma: float = 0.5,
        delta: float = 2.0,
        hash_key: int = 15485865,
        model=None,
    ):
        super().__init__(gamma, delta, target_tokenizer, model=model)
        self.device = device
        self.rng = torch.Generator(device=device)
        self.hash_key = hash_key
        self.window_size = window_size

    def detect(self, text: str = None):
        input_ids = self.target_tokenizer.encode(text, add_special_tokens=False)
        count, total = 0, 0
        for i in range(self.window_size, len(input_ids)):
            greenlist_ids = self._get_greenlist_ids(torch.tensor(input_ids[:i]))
            if input_ids[i] in greenlist_ids:
                count += 1
            total += 1
        return self._compute_z_score(count, total)

    def _seed_rng(self, input_ids: torch.LongTensor):
        if self.window_size == 0:
            seed = self.hash_key
        else:
            tokens = input_ids[-self.window_size :]
            seed = self.hash_key * torch.prod(tokens).item()
            seed = seed % (2**32 - 1)
        self.rng.manual_seed(int(seed))

    def _get_greenlist_ids(self, input_ids: torch.LongTensor) -> list[int]:
        self._seed_rng(input_ids)
        greenlist_size = int(self.vocab_size * self.gamma)
        vocab_permutation = torch.randperm(
            self.vocab_size, device=self.device, generator=self.rng
        )
        greenlist_ids = vocab_permutation[:greenlist_size]
        return greenlist_ids


class WatermarkLogitsProcessor(LogitsProcessor):
    def __init__(self, watermark_model , *args, **kwargs):
        self.watermark_model = watermark_model

    def _bias_logits(
        self, scores: torch.Tensor, batched_bias: torch.Tensor, greenlist_bias: float
    ) -> torch.Tensor:
        batched_bias_np = np.array(batched_bias)
        batched_bias_tensor = torch.Tensor(batched_bias_np).to(
            self.watermark_model.device
        )
        scores = scores + batched_bias_tensor * greenlist_bias
        return scores
    
    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        # if self.watermark_model is AarWatermark or KTHWatermark
        from LLM_Watermark.aar import AarWatermark
        from LLM_Watermark.kth import KTHWatermark
        if isinstance(self.watermark_model, AarWatermark) or isinstance(self.watermark_model, KTHWatermark):
            return self.watermark_model(input_ids, scores)
        else:
            batched_bias = [None for _ in range(input_ids.shape[0])]

            for b_idx in range(input_ids.shape[0]):
                current_bias = self.watermark_model._get_bias(input_ids[b_idx])
                batched_bias[b_idx] = current_bias
            scores = self._bias_logits(
                scores=scores,
                batched_bias=batched_bias,
                greenlist_bias=self.watermark_model.delta,
            )
            return scores
        
    