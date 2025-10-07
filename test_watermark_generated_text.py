import argparse
import json
import os
from typing import List, Dict, Union, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_curve, accuracy_score
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessorList

from LLM_Watermark.aar import AarWatermark
from LLM_Watermark.kth import KTHWatermark
from utils.load_model import load_model_and_tokenizer
from watermark import WatermarkLogitsProcessor
from watermark_processor import WatermarkDetector


def generate_text_from_model(
    prompts: List[str],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    max_length: int = 256,
    batch_size: int = 1,
    watermark_processor=None,
) -> List[str]:
    """
    Generate text using a language model.

    Args:
        prompts (list): List of prompts to generate text from.
        model: The language model used for text generation.
        tokenizer: The tokenizer used to encode the prompts.
        max_length (int): The maximum length of the generated text.
        batch_size (int): The batch size for generating text.

    Returns:
        list: List of generated texts.

    """
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    batches = [prompts[i : i + batch_size] for i in range(0, len(prompts), batch_size)]
    generated_texts = []
    for batch in tqdm(batches):
        encodings = tokenizer.batch_encode_plus(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=50,
        ).to(model.device)
        output = model.generate(
            **encodings,
            max_length=max_length,
            num_return_sequences=1,
            no_repeat_ngram_size=5,
            temperature=0.25,
            do_sample=True,
            logits_processor=(LogitsProcessorList([watermark_processor]) if watermark_processor else None),
        )
        generated_texts.extend(tokenizer.batch_decode(output, skip_special_tokens=True))
    return generated_texts


def find_best_threshold(
    results: List[Dict[str, Union[float, int]]], prefix: str = "z"
) -> Tuple[Optional[float], float]:
    """
    Finds the best threshold for classification based on ROC curve.

    Args:
        results (List[Dict[str, Union[float, int]]]): A list of dictionaries containing the scores for generated and human scores.
        prefix (str, optional): The prefix used in the dictionary keys to identify the scores. Defaults to "z".

    Returns:
        Tuple[Optional[float], float]: A tuple containing the best threshold value and the corresponding accuracy.
    """
    scores_generated = np.array([item[f"{prefix}_score_generated"] for item in results])
    scores_human = np.array([item[f"{prefix}_score_human"] for item in results])

    all_scores = np.concatenate([scores_generated, scores_human])
    labels = np.concatenate([np.ones_like(scores_generated), np.zeros_like(scores_human)])

    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(labels, all_scores)

    # Calculate the accuracies for each threshold
    accuracies = [accuracy_score(labels, all_scores >= threshold) for threshold in thresholds]

    # Find the index of the highest accuracy
    best_index = np.argmax(accuracies)
    best_threshold = thresholds[best_index]
    best_accuracy = accuracies[best_index]

    return best_threshold, best_accuracy


def get_watermark_logits_processor(
    watermark_type: str,
    model: AutoModelForCausalLM = None,
    tokenizer: AutoTokenizer = None,
    gamma: Optional[float] = 0.25,
    delta: Optional[float] = 2,
    hash_key: Optional[int] = 15485863,
    k: Optional[int] = 1,
    key_len: Optional[int] = 256,
    num_shifts: Optional[int] = 1,
) -> WatermarkLogitsProcessor | AarWatermark | KTHWatermark | None:
    """
    Returns a watermark logits processor based on the specified watermark type.

    Args:
        watermark_type (str): The type of watermark to use. Valid options are "kgw", "aar", and "kth".
        model (AutoModelForCausalLM, optional): The language model to use for watermarking. Defaults to None.
        tokenizer (AutoTokenizer, optional): The tokenizer to use for watermarking. Defaults to None.
        gamma (float, optional): The gamma parameter for the watermark KGW. Defaults to 0.25.
        delta (float, optional): The delta parameter for the watermark KGW. Defaults to 2.
        hash_key (int, optional): The hash key for the watermark KGW. Defaults to 15485863.
        k (int, optional): The k parameter for the watermark AAR. Defaults to 1.
        key_len (int, optional): The key length for the watermark KTH. Defaults to 256.
        num_shifts (int, optional): The number of shifts for the watermark KTH. Defaults to 1.

    Returns:
        WatermarkLogitsProcessor | AarWatermark | KTHWatermark | None: The watermark logits processor based on the specified watermark type.
    """
    # Function implementation goes here
    if watermark_type == "kgw":
        from watermark import WatermarkWindow

        watermark = WatermarkWindow(
            device=device,
            window_size=1,
            gamma=gamma,
            target_tokenizer=tokenizer,
            delta=delta,
            model=model,
            hash_key=hash_key,
        )
        return WatermarkLogitsProcessor(watermark_model=watermark)
    elif watermark_type == "aar":
        watermark = AarWatermark(
            vocab_size=model.config.vocab_size,
            k=k,
            tokenizer=tokenizer,
            device=device,
        )
        return watermark
    elif watermark_type == "kth":
        watermark = KTHWatermark(
            vocab_size=model.config.vocab_size,
            key_len=key_len,
            device=device,
            num_shifts=num_shifts,
            tokenizer=tokenizer,
        )
        return watermark


def get_watermark_detector(
    watermark_type: str,
    model: AutoModelForCausalLM = None,
    tokenizer: AutoTokenizer = None,
    gamma: Optional[float] = 0.25,
    delta: Optional[float] = 2,
    hash_key: Optional[int] = 15485863,
    k: Optional[int] = 1,
    key_len: Optional[int] = 256,
    num_shifts: Optional[int] = 1,
    device: Optional[str] = "cuda",
) -> WatermarkDetector | AarWatermark | KTHWatermark | None:
    if watermark_type == "kgw":
        from watermark_processor import WatermarkDetector

        watermark_detector = WatermarkDetector(
            vocab=tokenizer,
            gamma=gamma,
            delta=delta,
            device=device,
            hash_key=hash_key,
            tokenizer=tokenizer,
        )
    elif watermark_type == "aar":
        watermark_detector = AarWatermark(
            vocab_size=model.config.vocab_size,
            k=k,
            tokenizer=tokenizer,
            device=device,
        )
    elif watermark_type == "kth":
        watermark_detector = KTHWatermark(
            vocab_size=model.config.vocab_size,
            key_len=key_len,
            device=device,
            num_shifts=num_shifts,
            tokenizer=tokenizer,
        )

    return watermark_detector


def get_output_name(
    model_path: str,
    watermark_type: str,
    k: Optional[int] = 1,
    gamma: Optional[float] = 0.25,
    delta: Optional[float] = 2,
    key_len: Optional[int] = 256,
    num_shifts: Optional[int] = 1,
    dataset_name: Optional[str] = None,
    current_split: Optional[int] = 1,
    num_splits: Optional[int] = 1,
) -> str:
    """
    Generates the output name based on the given parameters.

    Args:
        model_path (str): The path of the model.
        watermark_type (str): The type of watermark.
        k (int, optional): The value of k (only applicable for watermark_type "aar"). Defaults to None.
        gamma (float, optional): The value of gamma (only applicable for watermark_type "kgw"). Defaults to None.
        delta (float, optional): The value of delta (only applicable for watermark_type "kgw"). Defaults to None.
        key_len (int, optional): The length of the key (only applicable for watermark_type "kth"). Defaults to 256.
        num_shifts (int, optional): The number of shifts (only applicable for watermark_type "kth"). Defaults to 1.
        dataset_name (str, optional): The name of the dataset. Defaults to None.
        current_split (int, optional): The current split number. Defaults to 1.
        num_splits (int, optional): The total number of splits. Defaults to 1.

    Returns:
        str: The generated output name.

    Raises:
        None

    Examples:
        >>> get_output_name("/path/to/model", "kgw", gamma=0.5, delta=1.5, dataset_name="/path/to/dataset", current_split=2, num_splits=3)
        'model_kgw_gamma0.5_delta1.5_dataset_split_2_of_3.jsonl'
    """
    model_file_name = model_path.split("/")[-1]
    dataset_file_name = dataset_name.split("/")[-1].split(".")[0] if dataset_name else "dataset"

    if watermark_type == "kgw":
        base_name = f"{model_file_name}_{watermark_type}_gamma{gamma}_delta{delta}_{dataset_file_name}"
    elif watermark_type == "aar":
        base_name = f"{model_file_name}_{watermark_type}_k{k}_{dataset_file_name}"
    elif watermark_type == "kth":
        base_name = f"{model_file_name}_{watermark_type}_keyLen{key_len}_numShifts{num_shifts}_{dataset_file_name}"

    if num_splits and num_splits > 1:
        base_name += f"_split_{current_split}_of_{num_splits}"

    return base_name + ".jsonl"


def process_kgw_detection(watermark_detector, prompt: str, text: str, generated_text: str) -> dict[str]:
    detection_result = watermark_detector.detect(generated_text)
    detection_result_human = watermark_detector.detect(text)
    return {
        "prompt": prompt,
        "human_text": text,
        "generated_text": generated_text,
        "z_score_generated": detection_result["z_score"],
        "z_score_human": detection_result_human["z_score"],
    }


def process_aar_detection(watermark_detector, prompt: str, text: str, generated_text: str) -> dict[str]:
    detection_result = 1 - watermark_detector.detect(generated_text)
    detection_result_human = 1 - watermark_detector.detect(text)
    return {
        "prompt": prompt,
        "human_text": text,
        "generated_text": generated_text,
        "p_score_generated": detection_result,
        "p_score_human": detection_result_human,
    }


def process_kth_detection(watermark_detector, prompt: str, text: str, generated_text: str) -> dict[str]:
    detection_result = 1 - watermark_detector.detect(generated_text)
    detection_result_human = 1 - watermark_detector.detect(text)
    return {
        "prompt": prompt,
        "human_text": text,
        "generated_text": generated_text,
        "p_score_generated": detection_result,
        "p_score_human": detection_result_human,
    }


"""
CUDA_VISIBLE_DEVICES=0 python test_watermark_generated_text.py \
    --model_path="models/Llama-2-7b-hf" \
    --watermark_type="aar" \
    --k=1 \
    --dataset="data/dataset/c4_test_5000.jsonl" \
    --num_samples=10 \
    --batch_size=10 \
    --do_watermark \
    --do_detect
"""

if __name__ == "__main__":
    # add argument parser
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=None, help="Path to the model")
    parser.add_argument(
        "--watermark_type",
        type=str,
        default="kgw",
        choices=["kgw", "aar", "kth"],
        help="Type of watermark",
    )
    parser.add_argument("--gamma", type=float, default=0.25, help="Gamma value for KGW")
    parser.add_argument("--delta", type=float, default=2, help="Delta value for KGW")
    parser.add_argument("--hash_key", type=int, default=15485863, help="Hash key for KGW")
    parser.add_argument("--k", type=int, default=2, help="K value for AAR")
    parser.add_argument("--key_len", type=int, default=256, help="Key length for KTH")
    parser.add_argument("--num_shifts", type=int, default=4, help="Number of shifts for KTH")
    parser.add_argument("--dataset", type=str, default="c4", help="Dataset to use for watermarking")
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to testing, only available when num_splits=1",
    )
    parser.add_argument("--output_dir", type=str, default="data/generated_data_for_EDA/", help="output dir")
    parser.add_argument("--batch_size", type=int, default=10, help="Batch size for watermarking")
    parser.add_argument("--do_detect", action="store_true", help="Whether to detect the watermark")
    parser.add_argument(
        "--do_watermark",
        action="store_true",
        help="Whether to watermark the text with decoders",
    )
    parser.add_argument(
        "--num_splits",
        type=int,
        default=1,
        help="Number of splits to split the dataset processed",
    )
    parser.add_argument("--current_split", type=int, default=1, help="Current split number")
    # use the parser to parse the arguments
    args = parser.parse_args()
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    input_texts = []
    with open(file=args.dataset, mode="r") as f:
        lines = f.readlines()
        for line in lines:
            item = json.loads(line)
            input_texts.append(item["text"])
            if args.num_splits == 1:
                if len(input_texts) == args.num_samples:
                    break

    if args.num_splits > 1:
        split_size = len(input_texts) // args.num_splits
        remainder = len(input_texts) % args.num_splits
        start_index = split_size * (args.current_split - 1) + min(args.current_split - 1, remainder)
        end_index = start_index + split_size + (1 if args.current_split <= remainder else 0)
        input_texts = input_texts[start_index:end_index]

    prompts = []
    for text in input_texts:
        prompt = " ".join(text.split(" ")[:50])
        prompts.append(prompt)
        if args.num_splits == 1:
            if len(prompts) == args.num_samples:
                break

    watermark_processor = (
        get_watermark_logits_processor(
            watermark_type=args.watermark_type,
            model=model,
            tokenizer=tokenizer,
            gamma=args.gamma,
            delta=args.delta,
            hash_key=args.hash_key,
            k=args.k,
            key_len=args.key_len,
            num_shifts=args.num_shifts,
        )
        if args.do_watermark
        else None
    )

    watermark_detector = (
        get_watermark_detector(
            watermark_type=args.watermark_type,
            model=model,
            tokenizer=tokenizer,
            gamma=args.gamma,
            delta=args.delta,
            hash_key=args.hash_key,
            k=args.k,
            key_len=args.key_len,
            num_shifts=args.num_shifts,
            device=device,
        )
        if args.do_detect
        else None
    )

    generated_texts = generate_text_from_model(
        prompts=prompts,
        model=model,
        tokenizer=tokenizer,
        max_length=200,
        batch_size=args.batch_size,
        watermark_processor=watermark_processor,
    )

    results = []
    if args.do_detect:
        # Main loop
        detection_function = {
            "kgw": process_kgw_detection,
            "aar": process_aar_detection,
            "kth": process_kth_detection,
        }

        loop_iterator = zip(prompts, generated_texts, input_texts[: len(generated_texts)])
        if args.watermark_type == "kth":
            # Show progress bar for KTH
            loop_iterator = tqdm(loop_iterator, total=len(generated_texts))

        for prompt, generated_text, text in loop_iterator:
            result = detection_function[args.watermark_type](
                watermark_detector=watermark_detector,
                prompt=prompt,
                text=text,
                generated_text=generated_text,
            )
            results.append(result)

        if args.watermark_type == "kgw":
            best_threshold, best_accuracy = find_best_threshold(results, prefix="z")
        else:
            best_threshold, best_accuracy = find_best_threshold(results, prefix="p")
        print(f"best threshold: {best_threshold:.2f}")
        print(f"best accuracy: {best_accuracy:.2f}")
    else:
        for prompt, generated_text, text in zip(prompts, generated_texts, input_texts[: len(generated_texts)]):
            results.append(
                {
                    "prompt": prompt,
                    "human_text": text,
                    "generated_text": generated_text,
                }
            )

    os.makedirs(args.output_dir, exist_ok=True)
    # Save files to jsonl
    with open(
        os.path.join(
            args.output_dir,
            get_output_name(
                model_path=args.model_path,
                watermark_type=args.watermark_type,
                gamma=args.gamma,
                delta=args.delta,
                k=args.k,
                key_len=args.key_len,
                num_shifts=args.num_shifts,
                dataset_name=args.dataset,
                current_split=args.current_split,
                num_splits=args.num_splits,
            ),
        ),
        "w",
        encoding="utf-8",
    ) as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
