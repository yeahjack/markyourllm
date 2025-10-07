# watermark_and_detect.py

import json
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from transformers import LogitsProcessorList
from watermark import WatermarkLogitsProcessor, WatermarkWindow
import argparse
import os
from transformers import LlamaTokenizer, AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_path = args.llm_path

    if args.base_model == "gpt2":
        model = GPT2LMHeadModel.from_pretrained(model_path).to(device)
        tokenizer = GPT2Tokenizer.from_pretrained(model_path, padding_side="left")
    elif args.base_model == "llama":
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
        tokenizer = LlamaTokenizer.from_pretrained(model_path)
    elif args.base_model == "opt13b" or args.base_model == "opt27b":
        model = AutoModelForCausalLM.from_pretrained(model_path).to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id

    if args.base_model == "gpt2" and args.data_parallel:
        if torch.cuda.device_count() > 1:
            tqdm.write(f"Using {torch.cuda.device_count()} GPUs with DataParallel!")
            model = torch.nn.DataParallel(model)

    watermark_model = WatermarkWindow(device, args.window_size, tokenizer)
    logits_processor = WatermarkLogitsProcessor(watermark_model)

    with open(args.data_path, "r") as f:
        lines = f.readlines()

    output = []
    torch.manual_seed(0)
    pbar = tqdm(total=args.generate_number, desc="Generate watermarked text")
    batch_size = args.batch_size
    num_batches = (len(lines) + batch_size - 1) // batch_size

    for i in range(num_batches):
        batch_lines = lines[i * batch_size : (i + 1) * batch_size]
        batch_texts = []
        batch_inputs = []

        for line in batch_lines:
            data = json.loads(line)
            text = data["text"]
            words = text.split()

            if len(words) < args.max_new_tokens or len(words) > 2 * args.max_new_tokens:
                continue

            words = words[: args.prompt_size]
            begin_text = " ".join(words)
            inputs = tokenizer(
                begin_text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_new_tokens,
            )
            batch_texts.append(text)
            batch_inputs.append(inputs)

        if not batch_inputs:
            continue

        # Padding inputs
        input_ids = [x["input_ids"].squeeze() for x in batch_inputs]
        attention_mask = [x["attention_mask"].squeeze() for x in batch_inputs]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            attention_mask, batch_first=True, padding_value=0
        )
        batch_inputs = {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
        }

        generation_config = {
            "max_length": args.max_new_tokens + 10,
            "no_repeat_ngram_size": 4,
        }
        if args.decode_method == "sample":
            generation_config["do_sample"] = True
        elif args.decode_method == "beam":
            generation_config["num_beams"] = args.beam_size
            generation_config["do_sample"] = False

        if watermark_model is not None:
            generation_config["logits_processor"] = LogitsProcessorList(
                [logits_processor]
            )

        with torch.no_grad():
            outputs = model.generate(**batch_inputs, **generation_config)
            generated_texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        for j in range(len(generated_texts)):
            generated_text = generated_texts[j]
            original_text = batch_texts[j]
            z_score_generated = (
                watermark_model.detect(generated_text) if watermark_model else 0
            )
            z_score_origin = (
                watermark_model.detect(original_text) if watermark_model else 0
            )

            if len(outputs[j]) > args.max_new_tokens:
                output.append(
                    {
                        "original_text": original_text,
                        "generated_text": generated_text,
                        "z_score_origin": z_score_origin,
                        "z_score_generated": z_score_generated,
                    }
                )
                pbar.update(1)
            if len(output) >= args.generate_number:
                break

        if len(output) >= args.generate_number:
            break

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text using with watermark")
    parser.add_argument("--base_model", type=str, default="gpt2")
    parser.add_argument("--llm_path", type=str, default="model/gpt2/")
    parser.add_argument("--window_size", type=int, default=1)
    parser.add_argument("--generate_number", type=int, default=200)
    parser.add_argument("--delta", type=float, default=2)
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument(
        "--data_path", type=str, default="dataset/c4_train_sample.jsonl"
    )
    parser.add_argument("--output_path", type=str, default="text_gpt2_top10.json")
    parser.add_argument("--decode_method", type=str, default="sample")
    parser.add_argument("--prompt_size", type=int, default=30)
    parser.add_argument("--beam_size", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--data_parallel", action="store_true", default=False)

    args = parser.parse_args()
    main(args)
