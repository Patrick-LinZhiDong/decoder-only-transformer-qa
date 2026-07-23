# visualize_attention.py

import torch
import matplotlib.pyplot as plt

from config import Config
from tokenizer import SimpleTokenizer
from model import DecoderOnlyTransformer


def load_model_and_tokenizer(checkpoint_path="qa_transformer_checkpoint.pt"):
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


def encode_prompt_without_eos(tokenizer, text):
    tokens = tokenizer.basic_tokenize(text)

    ids = [tokenizer.stoi[tokenizer.bos_token]]

    for token in tokens:
        ids.append(tokenizer.stoi.get(token, tokenizer.stoi[tokenizer.unk_token]))

    return ids, [tokenizer.bos_token] + tokens


@torch.no_grad()
def visualize_attention():
    config = Config()

    model, tokenizer = load_model_and_tokenizer()

    text = "Question: What is logistic regression? Answer: Logistic regression is"

    input_ids, tokens = encode_prompt_without_eos(tokenizer, text)

    input_ids = torch.tensor(
        input_ids,
        dtype=torch.long,
        device=config.device,
    ).unsqueeze(0)

    logits, loss, attentions = model(input_ids, return_attention=True)

    # attentions is a list:
    # one tensor for each Transformer block
    # shape: [batch_size, n_heads, seq_len, seq_len]

    layer_index = 0
    head_index = 0

    attention_matrix = attentions[layer_index][0, head_index].detach().cpu()

    plt.figure(figsize=(10, 8))
    plt.imshow(attention_matrix, aspect="auto")
    plt.colorbar(label="Attention weight")

    plt.xticks(range(len(tokens)), tokens, rotation=90)
    plt.yticks(range(len(tokens)), tokens)

    plt.title(f"Attention Map - Layer {layer_index}, Head {head_index}")
    plt.xlabel("Key tokens")
    plt.ylabel("Query tokens")

    plt.tight_layout()
    plt.savefig("attention_map.png", dpi=300)
    plt.show()

    print("Attention map saved to attention_map.png")


if __name__ == "__main__":
    visualize_attention()