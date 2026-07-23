# data.py

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

from tokenizer import SimpleTokenizer
from config import Config


def format_qa_example(example):
    question = example.get("question", "")
    answer = example.get("answer", "")

    text = f"Question: {question}\nAnswer: {answer}"
    return text


class QADataset(Dataset):
    def __init__(self, texts, tokenizer, context_length):
        self.examples = []
        self.tokenizer = tokenizer
        self.context_length = context_length

        for text in texts:
            ids = tokenizer.encode(text)

            if len(ids) > context_length + 1:
                ids = ids[: context_length + 1]

            if len(ids) < 2:
                continue

            self.examples.append(ids)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ids = self.examples[idx]

        x = ids[:-1]
        y = ids[1:]

        if len(x) < self.context_length:
            pad_id = self.tokenizer.stoi[self.tokenizer.pad_token]
            pad_len = self.context_length - len(x)

            x = x + [pad_id] * pad_len
            y = y + [-100] * pad_len

        x = torch.tensor(x, dtype=torch.long)
        y = torch.tensor(y, dtype=torch.long)

        return x, y


def build_dataloaders():
    config = Config()

    raw_dataset = load_dataset(config.dataset_name)

    dataset = raw_dataset["train"]

    texts = [format_qa_example(example) for example in dataset]

    tokenizer = SimpleTokenizer(min_freq=config.min_freq)
    tokenizer.build_vocab(texts)

    train_dataset = QADataset(
        texts=texts,
        tokenizer=tokenizer,
        context_length=config.context_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )

    return train_loader, tokenizer


if __name__ == "__main__":
    train_loader, tokenizer = build_dataloaders()

    print("Device:", Config.device)
    print("Vocab size:", tokenizer.vocab_size)

    x, y = next(iter(train_loader))

    print("Input shape:", x.shape)
    print("Target shape:", y.shape)

    print("\nExample input IDs:")
    print(x[0][:30])

    print("\nDecoded example:")
    print(tokenizer.decode(x[0][:80]))