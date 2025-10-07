from utils.base_watermark import WatermarkLogitsProcessor
from transformers import LogitsProcessorList
import json
import torch

# from learnability code
from watermark_processor import WatermarkDetector


def getWatermarker(watermark_config, tokenizer, device, model):
    if watermark_config.watermark_type == "kgw":
        from LLM_Watermark.kgw import KGWWatermark

        return KGWWatermark(
            hashing_key=watermark_config.hash_key,
            delta=watermark_config.delta,
            window_size=watermark_config.window_size,
            tokenizer=tokenizer,
            device=device,
            model=model,
        )
    elif watermark_config.watermark_type == "aar":
        from LLM_Watermark.aar import AarWatermark

        return AarWatermark(
            vocab_size=tokenizer.vocab_size,
            k=watermark_config.k,
            tokenizer=tokenizer,
            device=device,
        )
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


def getWatermarkerConfigs(watermark_config):
    if watermark_config.watermark_type == "kgw":
        return f"kgw_hashKey_{watermark_config.hash_key}_delta_{watermark_config.delta}_gamma_{watermark_config.gamma}_windowSize_{watermark_config.window_size}"
    elif watermark_config.watermark_type == "aar":
        return f"aar_k_{watermark_config.k}"
    elif watermark_config.watermark_type == "kth":
        return f"kth_keyLen_{watermark_config.key_len}_randomShift_{watermark_config.random_shift}_numShifts_{watermark_config.num_shifts}"
    else:
        raise NotImplementedError(f"Watermark type {watermark_config.watermark_type} not implemented")


class WatermarkedTextGenerator:
    def __init__(self, config, device, tokenizer=None, model=None):
        # self.device = torch.device(
        #    "cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model = model
        self.tokenizer = tokenizer
        self.watermark_model = getWatermarker(config.watermark, self.tokenizer, self.device, model=model)

        # From learnability paper, temporary for test
        if config.watermark.watermark_type == "kgw":
            self.watermark_model_from_learnability = WatermarkDetector(
                vocab=self.tokenizer,
                gamma=config.watermark.gamma,
                delta=config.watermark.delta,
                hash_key=config.watermark.hash_key,
                device=self.device,
                tokenizer=self.tokenizer,
            )
        # self.watermark_model = WatermarkWindow(
        #     self.device,
        #     watermark_config.window_size,
        #     self.tokenizer,
        #     watermark_config.gamma,
        #     watermark_config.delta,
        #     watermark_config.hash_key,
        # )
        self.logits_processor = WatermarkLogitsProcessor(self.watermark_model)
        self.watermark_config = config.watermark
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

    def get_input_data(self):
        input_data = []
        with open(self.watermark_config.data_path, "r") as f:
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
            input_data.append({"prompt": begin_text, "origin_text": text})
            if len(input_data) >= self.watermark_config.generation_number:
                break
        return input_data

    def preprocess_data(self, text_quality_evaluator, model):
        self.input_data = self.get_input_data()
        text_quality_evaluator.evaluate(self.input_data, "origin_text")
        self.input_data = self.generate_text(model, with_watermark=True, new_key="origin_watermark")
        text_quality_evaluator.evaluate(self.input_data, "origin_watermark_text")

    def generate_text(self, model, with_watermark=False, new_key="generated", batch_size=20):
        generation_config = self.get_base_generation_config()
        if with_watermark:
            generation_config["logits_processor"] = LogitsProcessorList([self.logits_processor])

        # for i in range(0, len(self.input_data), batch_size):
        #     batch_indices = range(i, min(i + batch_size, len(self.input_data)))
        #     prompts = [self.input_data[j]["prompt"] for j in batch_indices]
        #     inputs = self.tokenizer(
        #         prompts, return_tensors="pt", padding=True, truncation=True
        #     ).to(model.device)

        #     with torch.no_grad():
        #         outputs = model.generate(**inputs, **generation_config)

        #     for batch_idx, output in enumerate(outputs):
        #         generated_text = self.tokenizer.decode(output, skip_special_tokens=True)
        #         detector_score_generated = self.watermark_model.detect(generated_text)
        #         detector_score_origin = self.watermark_model.detect(
        #             self.input_data[i + batch_idx]["origin_text"]
        #         )

        #         self.input_data[i + batch_idx][f"{new_key}_text"] = generated_text
        #         self.input_data[i + batch_idx][
        #             f"detector_score_{new_key}"
        #         ] = detector_score_generated
        #         self.input_data[i + batch_idx][
        #             "detector_score_origin"
        #         ] = detector_score_origin

        with torch.no_grad():
            for i in range(0, len(self.input_data), batch_size):
                batch_indices = range(i, min(i + batch_size, len(self.input_data)))
                prompts = [self.input_data[j]["prompt"] for j in batch_indices]
                inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
                outputs = model.generate(**inputs, **generation_config)

                for batch_idx, output in enumerate(outputs):
                    generated_text = self.tokenizer.decode(output, skip_special_tokens=True)
                    if self.watermark_config.watermark_type == "kgw":
                        detector_score_generated = self.watermark_model_from_learnability.detect(generated_text)[
                            "z_score"
                        ]
                        detector_score_origin = self.watermark_model_from_learnability.detect(
                            self.input_data[i + batch_idx]["origin_text"]
                        )["z_score"]
                    else:
                        detector_score_generated = self.watermark_model.detect(generated_text)
                        detector_score_origin = self.watermark_model.detect(
                            self.input_data[i + batch_idx]["origin_text"]
                        )

                    self.input_data[i + batch_idx][f"{new_key}_text"] = generated_text
                    self.input_data[i + batch_idx][f"detector_score_{new_key}"] = detector_score_generated
                    self.input_data[i + batch_idx]["detector_score_origin"] = detector_score_origin

        return self.input_data
