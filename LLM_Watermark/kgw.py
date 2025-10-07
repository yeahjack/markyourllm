from typing import Optional

import torch
from transformers import AutoTokenizer
from math import sqrt
import scipy.stats
import numpy as np
import torch
from transformers import LogitsProcessor
from transformers import BertModel, AutoTokenizer, AutoModelForCausalLM
from utils.base_watermark import WatermarkWindow
import random
import os
import json
from tqdm import tqdm


class WatermarkLogitsGenerator:

    def __init__(
        self,
        target_tokenizer,
        hash_key: int,
        window_size: int,
        device: torch.device,
        model=None,
    ):
        self.hash_key = hash_key
        self.rng = torch.Generator(device=device)
        self.target_tokenizer = target_tokenizer
        # self.vocab_size = len(self.target_tokenizer)
        self.vocab_size = model.config.vocab_size
        # self.vocab = list(range(self.vocab_size))
        self.vocab = target_tokenizer.get_vocab()
        self.device = device
        self.window_size = window_size

    def _seed_rng(self, input_ids: torch.LongTensor):
        if self.window_size == 0:
            seed = self.hash_key
        else:
            tokens = input_ids[-self.window_size:]
            seed = self.hash_key * torch.prod(tokens).item()
            seed = seed % (2**32 - 1)
        self.rng.manual_seed(int(seed))

    def _get_greenlist_ids(self,
                           input_ids: torch.LongTensor = None) -> list[int]:
        self._seed_rng(input_ids)
        greenlist_size = int(self.vocab_size * 0.5)
        vocab_permutation = torch.randperm(self.vocab_size,
                                           device=self.device,
                                           generator=self.rng)
        greenlist_ids = vocab_permutation[:greenlist_size]
        return greenlist_ids


class KGWWatermark(WatermarkWindow):

    def __init__(
        self,
        hashing_key: int = 12131,
        gamma: float = 0.5,
        delta: float = 2.0,
        window_size: int = 1,
        tokenizer: AutoTokenizer = None,
        model: AutoModelForCausalLM = None,
        device: Optional[str] = None,
    ):
        super().__init__(
            device=device,
            window_size=window_size,
            target_tokenizer=tokenizer,
            gamma=gamma,
            delta=delta,
            hash_key=hashing_key,
            model=model,
        )
        assert window_size == 0 or window_size == 1

        self.watermark_logits_generator = WatermarkLogitsGenerator(
            target_tokenizer=tokenizer,
            hash_key=hashing_key,
            window_size=window_size,
            device=device,
            model=model,
        )
        if window_size == 1:
            greenlist_masks_name = f"data/greenlist_masks/{model.config._name_or_path.split('/')[1]}_KGW_windowSize_1_greenlist_masks.pth"
            if os.path.exists(greenlist_masks_name):
                self.greenlist_masks = torch.load(greenlist_masks_name)
            else:
                self.greenlist_masks = torch.full(
                    (
                        self.watermark_logits_generator.vocab_size,
                        self.watermark_logits_generator.vocab_size,
                    ),
                    fill_value=False,
                    dtype=bool,
                )
                for i in tqdm(
                    self.watermark_logits_generator.vocab,
                    desc="Generating greenlist masks",
                ):
                    greenlist_ids = self.watermark_logits_generator._get_greenlist_ids(
                        torch.tensor([i], dtype=torch.long)
                    )
                    self.greenlist_masks[i, greenlist_ids] = True
                torch.save(self.greenlist_masks, greenlist_masks_name)

        else:
            # 1D greenlist mask
            self.greenlist_masks = torch.full(
                (
                    self.watermark_logits_generator.vocab_size,
                ),  # Notice the comma to create a single-element tuple
                fill_value=False,
                dtype=torch.bool,  # Use torch.bool instead of bool
            )
            greenlist_ids = self.watermark_logits_generator._get_greenlist_ids()
            self.greenlist_masks[greenlist_ids] = True

        self.greenlist_masks = self.greenlist_masks.to(device)
        self.vocab = self.watermark_logits_generator.vocab
        self.vocab_size = self.watermark_logits_generator.vocab_size
        self.delta = delta
        self.hash_key = self.watermark_logits_generator.hash_key
        self.window_size = window_size

        if tokenizer is not None and window_size == 1:
            # remove special tokens from greenlists
            if tokenizer.eos_token_id is not None:
                self.greenlist_masks[:, tokenizer.eos_token_id] = False
                self.greenlist_masks[tokenizer.eos_token_id, :] = False
            if tokenizer.bos_token_id is not None:
                self.greenlist_masks[:, tokenizer.bos_token_id] = False
                self.greenlist_masks[tokenizer.bos_token_id, :] = False
            if tokenizer.pad_token_id is not None:
                self.greenlist_masks[:, tokenizer.pad_token_id] = False
                self.greenlist_masks[tokenizer.pad_token_id, :] = False
            if tokenizer.unk_token_id is not None:
                self.greenlist_masks[:, tokenizer.unk_token_id] = False
                self.greenlist_masks[tokenizer.unk_token_id, :] = False

    def watermark_logits(
        self,
        input_ids: torch.LongTensor,  # (batch, seq_len)
        logits: torch.FloatTensor,  # (batch, seq_len, vocab_size)
    ) -> torch.FloatTensor:
        """Returns watermarked logits to be used as distillation target."""
        if self.window_size == 1:
            mask = self.greenlist_masks[input_ids]  # (batch, seq_len, vocab_size)
            logits[..., : mask.shape[-1]][mask] += self.delta
        elif self.window_size == 0:
            mask = self.greenlist_masks
            logits[:, :, mask] += self.delta

        return logits


if __name__ == "__main__":
    model_name = "/root/models/gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    watermark = KGWWatermark(tokenizer=tokenizer, window_size=1)
