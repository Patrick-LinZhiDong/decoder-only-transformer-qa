# model.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()

        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(Config.dropout)
        self.resid_dropout = nn.Dropout(Config.dropout)

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(context_length, context_length))
        )

    def forward(self, x, return_attention=False):
        batch_size, seq_len, d_model = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attention_scores = q @ k.transpose(-2, -1)
        attention_scores = attention_scores / (self.head_dim ** 0.5)

        mask = self.causal_mask[:seq_len, :seq_len]
        attention_scores = attention_scores.masked_fill(mask == 0, float("-inf"))

        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.attn_dropout(attention_weights)

        attention_output = attention_weights @ v

        attention_output = attention_output.transpose(1, 2)
        attention_output = attention_output.contiguous()
        attention_output = attention_output.view(batch_size, seq_len, d_model)

        output = self.out_proj(attention_output)
        output = self.resid_dropout(output)

        if return_attention:
            return output, attention_weights

        return output


class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Dropout(Config.dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(Config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            context_length=context_length,
        )

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def forward(self, x, return_attention=False):
        if return_attention:
            attn_output, attn_weights = self.attn(self.ln1(x), return_attention=True)
            x = x + attn_output
            x = x + self.ffn(self.ln2(x))
            return x, attn_weights

        attn_output = self.attn(self.ln1(x))
        x = x + attn_output

        ffn_output = self.ffn(self.ln2(x))
        x = x + ffn_output

        return x


class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        config = Config()

        self.vocab_size = vocab_size
        self.d_model = config.d_model
        self.context_length = config.context_length

        self.token_embedding = nn.Embedding(vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                context_length=config.context_length,
            )
            for _ in range(config.n_layers)
        ])

        self.ln_final = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, vocab_size)

    def forward(self, input_ids, targets=None, return_attention=False):
        batch_size, seq_len = input_ids.shape

        token_emb = self.token_embedding(input_ids)

        positions = torch.arange(seq_len, device=input_ids.device)
        pos_emb = self.position_embedding(positions)

        x = self.dropout(token_emb + pos_emb)

        attentions = []

        for block in self.blocks:
            if return_attention:
                x, attn = block(x, return_attention=True)
                attentions.append(attn)
            else:
                x = block(x)

        x = self.ln_final(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            batch_size, seq_len, vocab_size = logits.shape

            logits_flat = logits.view(batch_size * seq_len, vocab_size)
            targets_flat = targets.view(batch_size * seq_len)

            loss = F.cross_entropy(
                logits_flat,
                targets_flat,
                ignore_index=-100,
            )

        if return_attention:
            return logits, loss, attentions

        return logits, loss


if __name__ == "__main__":
    vocab_size = 2162
    model = DecoderOnlyTransformer(vocab_size)

    dummy_input = torch.randint(0, vocab_size, (2, 256))
    dummy_target = torch.randint(0, vocab_size, (2, 256))

    logits, loss = model(dummy_input, dummy_target)

    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())