import argparse
import orjson as json
from tqdm import tqdm
import os


def extract_generated_text(folder_path):
    jsonl_files = [f for f in os.listdir(folder_path) if f.endswith(".jsonl")]

    for jsonl_file in jsonl_files:
        jsonl_path = os.path.join(folder_path, jsonl_file)
        output_path = (
            os.path.splitext(jsonl_path)[0] + ".json"
        )  # Change extension to .json

        generated_texts = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            first_line = f.readline()
            data = json.loads(first_line)
            # Determine the key based on the first line
            if "generated_text" in data:
                key = "generated_text"
            elif "text" in data:
                key = "text"
            else:
                print(
                    f"No valid key in the first line of {jsonl_file}. Skipping this file."
                )
                continue

            # Process the first line
            generated_texts.append({"text": data[key]})

            # Process the remaining lines
            for line in tqdm(f, desc=f"Reading {jsonl_file}"):
                data = json.loads(line)
                if key in data:
                    generated_texts.append({"text": data[key]})

        with open(output_path, "wb") as f:
            f.write(json.dumps(generated_texts, option=json.OPT_INDENT_2))
        print(f"Output written to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract generated text from JSONL files in a directory"
    )
    parser.add_argument(
        "--folder",
        type=str,
        required=False,
        default="../data/generated_data",
        help="Path to the folder containing JSONL files",
    )

    args = parser.parse_args()

    extract_generated_text(args.folder)
