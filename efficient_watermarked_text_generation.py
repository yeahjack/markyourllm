from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json
from tqdm import tqdm
import argparse
import os
from watermark import WatermarkWindow, WatermarkLogitsProcessor
from transformers import LogitsProcessorList


def generate_data_without_watermark(batch, tokenizer, model, device):
    inputs = tokenizer(batch, padding=True, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs, max_new_tokens=200, do_sample=True, no_repeat_ngram_size=4
    )
    generated_texts = [
        tokenizer.decode(output, skip_special_tokens=True) for output in outputs
    ]
    return generated_texts, batch


def generate_data_with_watermark(batch, tokenizer, model, device, logits_processor):
    inputs = tokenizer(batch, padding=True, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        no_repeat_ngram_size=4,
        logits_processor=LogitsProcessorList([logits_processor])
    )
    generated_texts = [
        tokenizer.decode(output, skip_special_tokens=True) for output in outputs
    ]
    return generated_texts, batch


def process_dataset(dataset_path, prefix_length=20):
    with open(dataset_path, "r") as f:
        lines = f.readlines()
    dataset = []
    for line in lines:
        dataset.append(json.loads(line))
    prompts = []
    for item in dataset:
        words = item["text"].split()
        prompt = " ".join(words[:prefix_length])
        prompts.append(prompt)
    return prompts


# python efficient_watermarked_text_generation.py --max_number 20 --output_path data/generated_data/test_watermark_data.json
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--model_path", type=str, default="/root/models/Llama-2-7b-hf")
    parser.add_argument(
        "--data_path", type=str, default="data/dataset/c4_test_5000.jsonl"
    )
    parser.add_argument("--split_number", type=int, default=4)
    parser.add_argument("--current_part", type=int, default=1)
    parser.add_argument("--max_data_length", type=int, default=600)
    parser.add_argument("--max_number", type=int, default=-1)
    parser.add_argument("--output_path", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    result = []

    data = process_dataset(args.data_path)

    data = data[
        len(data)
        // args.split_number
        * (args.current_part - 1) : len(data)
        // args.split_number
        * args.current_part
    ]
    batch_size = args.batch_size
    print(
        "from {} to {}".format(
            len(data) // args.split_number * (args.current_part - 1),
            len(data) // args.split_number * args.current_part,
        )
    )
    max_number = args.max_number if args.max_number != -1 else len(data)

    watermark = WatermarkWindow(device=device, 
                                window_size=1, 
                                gamma=0.25,
                                delta=2,
                                target_tokenizer=tokenizer, 
                                model=model)
    watermark_processor = WatermarkLogitsProcessor(watermark)

    for i in tqdm(range(0, max_number, batch_size)):
        batch = data[i : i + batch_size]
        watermarked_generated_text, pos_input = generate_data_with_watermark(
            batch, tokenizer, model, device, watermark_processor
        )
        for j in range(len(batch)):
            result.append(
                {
                    "prompt": batch[j],
                    "generated_text": watermarked_generated_text[j],
                    "score": watermark.detect(watermarked_generated_text[j]),
                }
            )

    output_path = args.output_path

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)
