# evaluate.py

import math
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset

from config import Config
from tokenizer import SimpleTokenizer
from model import DecoderOnlyTransformer
from data import QADataset, format_qa_example


def load_model_and_tokenizer(checkpoint_path="qa_transformer_best_checkpoint.pt"):
    config = Config()

    checkpoint = torch.load(
        checkpoint_path,
        map_location=config.device,
        weights_only=False,
    )

    tokenizer = SimpleTokenizer(min_freq=config.min_freq)
    tokenizer.stoi = checkpoint["tokenizer_stoi"]
    tokenizer.itos = checkpoint["tokenizer_itos"]

    model = DecoderOnlyTransformer(vocab_size=len(tokenizer.stoi))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(config.device)
    model.eval()

    return model, tokenizer


@torch.no_grad()
def evaluate():
    config = Config()

    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer()

    print("Loading test data...")
    raw_dataset = load_dataset(config.dataset_name)

    test_dataset_raw = raw_dataset["test"]
    test_texts = [format_qa_example(example) for example in test_dataset_raw]

    test_dataset = QADataset(
        texts=test_texts,
        tokenizer=tokenizer,
        context_length=config.context_length,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )

    total_loss = 0.0
    total_batches = 0

    print("Evaluating...")

    for x, y in test_loader:
        x = x.to(config.device)
        y = y.to(config.device)

        logits, loss = model(x, y)

        total_loss += loss.item()
        total_batches += 1

    avg_loss = total_loss / total_batches
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")

    print("=" * 60)
    print(f"Test loss: {avg_loss:.4f}")
    print(f"Perplexity: {perplexity:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    evaluate()