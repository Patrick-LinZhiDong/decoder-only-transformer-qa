# generate.py

import torch

from config import Config
from tokenizer import SimpleTokenizer
from model import DecoderOnlyTransformer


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


def top_k_sampling(logits, k=20, temperature=0.8):
    logits = logits / temperature

    top_k_values, top_k_indices = torch.topk(logits, k)

    probs = torch.softmax(top_k_values, dim=-1)

    sampled_index = torch.multinomial(probs, num_samples=1)

    next_token_id = top_k_indices.gather(-1, sampled_index)

    return next_token_id


@torch.no_grad()
def generate_answer(
    model,
    tokenizer,
    question,
    max_new_tokens=80,
    temperature=0.7,
    top_k=20,
):
    config = Config()

    prompt = f"Question: {question}\nAnswer:"

    # Important:
    # During generation, we add <BOS> but NOT <EOS>.
    prompt_tokens = tokenizer.basic_tokenize(prompt)

    input_ids = [tokenizer.stoi[tokenizer.bos_token]]

    for token in prompt_tokens:
        token_id = tokenizer.stoi.get(token, tokenizer.stoi[tokenizer.unk_token])
        input_ids.append(token_id)

    input_ids = torch.tensor(
        input_ids,
        dtype=torch.long,
        device=config.device,
    ).unsqueeze(0)

    eos_id = tokenizer.stoi[tokenizer.eos_token]

    for _ in range(max_new_tokens):
        input_cond = input_ids[:, -config.context_length:]

        logits, loss = model(input_cond)

        next_token_logits = logits[:, -1, :]

        next_token_id = top_k_sampling(
            next_token_logits,
            k=top_k,
            temperature=temperature,
        )

        input_ids = torch.cat([input_ids, next_token_id], dim=1)

        if next_token_id.item() == eos_id:
            break

    generated_ids = input_ids[0].tolist()
    generated_text = tokenizer.decode(generated_ids)

    return generated_text


if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()

    questions = [
        "What is logistic regression?",
        "What is overfitting?",
        "What is supervised learning?",
        "What is unsupervised learning?",
        "What is gradient descent?",
    ]

    for q in questions:
        print("=" * 80)
        print("Question:", q)
        print("Generated:")
        print(
            generate_answer(
                model,
                tokenizer,
                q,
                max_new_tokens=60,
                temperature=0.6,
                top_k=10,
            )
        )