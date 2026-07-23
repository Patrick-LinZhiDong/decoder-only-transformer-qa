# tokenizer.py

import re
from collections import Counter


class SimpleTokenizer:
    def __init__(self, min_freq=1):
        self.min_freq = min_freq

        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

        self.stoi = {}
        self.itos = {}

    def basic_tokenize(self, text):
        text = text.lower()
        tokens = re.findall(r"\w+|[^\w\s]", text)
        return tokens

    def build_vocab(self, texts):
        counter = Counter()

        for text in texts:
            tokens = self.basic_tokenize(text)
            counter.update(tokens)

        vocab = [
            self.pad_token,
            self.unk_token,
            self.bos_token,
            self.eos_token,
        ]

        for token, freq in counter.items():
            if freq >= self.min_freq:
                vocab.append(token)

        self.stoi = {token: idx for idx, token in enumerate(vocab)}
        self.itos = {idx: token for token, idx in self.stoi.items()}

    def encode(self, text, add_special_tokens=True):
        tokens = self.basic_tokenize(text)

        ids = []

        if add_special_tokens:
            ids.append(self.stoi[self.bos_token])

        for token in tokens:
            token_id = self.stoi.get(token, self.stoi[self.unk_token])
            ids.append(token_id)

        if add_special_tokens:
            ids.append(self.stoi[self.eos_token])

        return ids

    def decode(self, ids):
        tokens = []

        for idx in ids:
            token = self.itos.get(int(idx), self.unk_token)

            if token in [
                self.pad_token,
                self.bos_token,
                self.eos_token,
            ]:
                continue

            tokens.append(token)

        return " ".join(tokens)

    @property
    def vocab_size(self):
        return len(self.stoi)