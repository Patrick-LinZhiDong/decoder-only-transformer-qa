# train.py

import math
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset

from config import Config
from tokenizer import SimpleTokenizer
from data import QADataset, format_qa_example
from model import DecoderOnlyTransformer


def build_train_and_test_loaders():
    config = Config()

    raw_dataset = load_dataset(config.dataset_name)

    train_raw = raw_dataset["train"]
    test_raw = raw_dataset["test"]

    train_texts = [format_qa_example(example) for example in train_raw]
    test_texts = [format_qa_example(example) for example in test_raw]

    tokenizer = SimpleTokenizer(min_freq=config.min_freq)
    tokenizer.build_vocab(train_texts)

    train_dataset = QADataset(
        texts=train_texts,
        tokenizer=tokenizer,
        context_length=config.context_length,
    )

    test_dataset = QADataset(
        texts=test_texts,
        tokenizer=tokenizer,
        context_length=config.context_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )

    return train_loader, test_loader, tokenizer


@torch.no_grad()
def evaluate_loss(model, data_loader, device):
    model.eval()

    total_loss = 0.0
    total_batches = 0

    for x, y in data_loader:
        x = x.to(device)
        y = y.to(device)

        logits, loss = model(x, y)

        total_loss += loss.item()
        total_batches += 1

    avg_loss = total_loss / total_batches
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")

    model.train()

    return avg_loss, perplexity


def save_checkpoint(model, tokenizer, config, path, step, test_loss, perplexity):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "tokenizer_stoi": tokenizer.stoi,
        "tokenizer_itos": tokenizer.itos,
        "config": {
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "n_layers": config.n_layers,
            "context_length": config.context_length,
            "vocab_size": tokenizer.vocab_size,
            "dropout": config.dropout,
        },
        "step": step,
        "test_loss": test_loss,
        "perplexity": perplexity,
    }

    torch.save(checkpoint, path)


def train():
    config = Config()

    print("Loading data...")
    train_loader, test_loader, tokenizer = build_train_and_test_loaders()

    print("Building model...")
    model = DecoderOnlyTransformer(vocab_size=tokenizer.vocab_size)
    model = model.to(config.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
    )

    best_test_loss = float("inf")
    best_step = 0

    step = 0

    print("Start training...")

    while step < config.max_iters:
        for x, y in train_loader:
            x = x.to(config.device)
            y = y.to(config.device)

            logits, loss = model(x, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 50 == 0:
                print(f"Step {step} | Train Loss: {loss.item():.4f}")

            if step % 100 == 0:
                test_loss, perplexity = evaluate_loss(
                    model=model,
                    data_loader=test_loader,
                    device=config.device,
                )

                print(
                    f"Step {step} | Test Loss: {test_loss:.4f} | "
                    f"Perplexity: {perplexity:.4f}"
                )

                if test_loss < best_test_loss:
                    best_test_loss = test_loss
                    best_step = step

                    save_checkpoint(
                        model=model,
                        tokenizer=tokenizer,
                        config=config,
                        path="qa_transformer_best_checkpoint.pt",
                        step=step,
                        test_loss=test_loss,
                        perplexity=perplexity,
                    )

                    print(
                        f"New best checkpoint saved at step {step} "
                        f"with test loss {test_loss:.4f}"
                    )

            step += 1

            if step >= config.max_iters:
                break

    print("Training finished.")
    print(f"Best step: {best_step}")
    print(f"Best test loss: {best_test_loss:.4f}")

    # Also save final checkpoint for comparison
    final_test_loss, final_perplexity = evaluate_loss(
        model=model,
        data_loader=test_loader,
        device=config.device,
    )

    save_checkpoint(
        model=model,
        tokenizer=tokenizer,
        config=config,
        path="qa_transformer_final_checkpoint.pt",
        step=step,
        test_loss=final_test_loss,
        perplexity=final_perplexity,
    )

    print("Final checkpoint saved to qa_transformer_final_checkpoint.pt")
    print("Best checkpoint saved to qa_transformer_best_checkpoint.pt")


if __name__ == "__main__":
    train()