import json
from pathlib import Path
from torch.utils.data import Dataset
from transformers import GPT2LMHeadModel, GPT2Tokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
import torch
import os


class JsonLinesDataset(Dataset):
    def __init__(self, tokenizer, file_path, block_size):
        self.examples = []

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                self.examples += [tokenizer.encode(data["text"], add_special_tokens=True)]

        if block_size is None:
            block_size = tokenizer.model_max_length
        else:
            block_size = min(block_size, tokenizer.model_max_length)

        self.examples = [torch.tensor(tokens)[:block_size] for tokens in self.examples]
        self.examples = [t for t in self.examples if len(t) > 0]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


class JsonlDataset(Dataset):
    def __init__(self, tokenizer, file_path, block_size):
        self.examples = []
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for item in data:
                self.examples += [tokenizer.encode(item["generated_text"], add_special_tokens=True)]

        if block_size is None:
            block_size = tokenizer.model_max_length
        else:
            block_size = min(block_size, tokenizer.model_max_length)

        self.examples = [torch.tensor(tokens)[:block_size] for tokens in self.examples]
        self.examples = [t for t in self.examples if len(t) > 0]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def fine_tune_gpt2(model_name_or_path, train_file, output_dir, epochs=1, batch_size=2, learning_rate=5e-5):
    tokenizer = GPT2Tokenizer.from_pretrained(model_name_or_path)
    model = GPT2LMHeadModel.from_pretrained(model_name_or_path)

    tokenizer.pad_token = tokenizer.eos_token

    train_dataset = JsonlDataset(tokenizer=tokenizer, file_path=train_file, block_size=128)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        save_steps=10_000,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
    )

    trainer.train()

    model_save_path = os.path.join(output_dir, "model.pth")
    torch.save(model.state_dict(), model_save_path)


fine_tune_gpt2(
    model_name_or_path="models/gpt2",
    train_file="data/dataset/c4_train_20000_watermark.jsonl",
    output_dir="results/gpt_c4_train_20000_en",
    epochs=1,
    batch_size=80,
)


# python continue-finetuning.py
