from utils.watermark import getWatermarker, getWatermarkerConfigs
from torch.utils.data import Dataset, DataLoader
import json
from tqdm import tqdm


class C4Dataset(Dataset):

    def __init__(
        self,
        file_path,
        tokenizer,
        max_length=512,
        name='text'
    ):
        self.tokenizer = tokenizer
        self.samples = []
        self.max_length = max_length
        if file_path.endswith(".jsonl"):
            with open(file_path, "r", encoding="utf-8") as file:
                for line in tqdm(file, desc=f"Loading {file_path}"):
                    data = json.loads(line)
                    self.samples.append(data[name])
        else:
            pass

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            self.samples[idx],
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
        )
        # if self.fine_tuning_data:
        # # if self.fine_tuning_data or self.hard_learning:
        #     labels = encoded.input_ids.clone()
        #     labels[:, :-1] = encoded.input_ids[:, 1:]
        #     labels[:, -1] = -100  # Ignore index (PyTorch convention)
        #     return encoded.input_ids[0], encoded.attention_mask[0], labels[0]
        # else:
        return encoded.input_ids[0], encoded.attention_mask[0]
