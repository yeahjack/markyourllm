import argparse
from datasets import load_dataset
import json
import os


def download_dataset(name, lang, split, start, end, output_dir):
    if split == 'valid':
        split = 'validation'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    dataset = load_dataset(name, lang, split=split, streaming=True)
    samples = iter(dataset.skip(start - 1).take(end - start + 1))

    all_data = []
    for sample in samples:
        if 'timestamp' in sample:
            del sample['timestamp']
        all_data.append(sample)
    # for file saving
    if int(end-start+1) == 20000:
        split = 'test'
    if name == 'multilingual':
        name = 'mu'
    output_file = os.path.join(
        output_dir, f"{name.split('/')[1]}_{lang}_{split}_{end-start+1}.jsonl")
    with open(output_file, 'w', encoding='utf-8') as file:
        for data in all_data:
            json.dump(data, file, ensure_ascii=False)
            file.write('\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download a subset of the C4 dataset.")
    parser.add_argument("--name",
                        type=str,
                        default="allenai/c4",
                        help="The name of the dataset.")
    parser.add_argument("--lang",
                        type=str,
                        default="es",
                        help="The language of the dataset to download.")
    parser.add_argument("--split",
                        type=str,
                        default="train",
                        help="The dataset split to download.")
    parser.add_argument("--start",
                        type=int,
                        default=1,
                        help="The start index of samples to download.")
    parser.add_argument("--end",
                        type=int,
                        default=10000,
                        help="The end index of samples to download.")
    parser.add_argument("--output_dir",
                        type=str,
                        default="data/dataset",
                        help="The dir to the output file.")

    args = parser.parse_args()

    download_dataset(args.name, args.lang, args.split, args.start, args.end,
                     args.output_dir)
