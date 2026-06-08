"""Simple count-based bigram language model.

Features:
- Train from raw text (whitespace tokenization by default)
- Laplace-smoothed bigram probabilities
- Generate text given a start token or sampled start
- Save/load model to JSON

Usage:
python bigram_model.py
"""
from collections import defaultdict, Counter
import json
import random
import math
from typing import List, Optional


class BigramModel:
    def __init__(self, tokenize=None):
        self.tokenize = tokenize or (lambda s: s.split())
        self.vocab = []
        self.vocab_set = set()
        self.unigram_counts = Counter()
        self.bigram_counts = defaultdict(Counter)
        self.probs = {}  # probs[w1][w2] = P(w2|w1)

    def fit_from_text(self, text: str, laplace: float = 1.0):
        tokens = self.tokenize(text)
        if not tokens:
            return
        # build vocab
        self.unigram_counts = Counter(tokens)
        self.bigram_counts = defaultdict(Counter)
        for a, b in zip(tokens, tokens[1:]):
            self.bigram_counts[a][b] += 1

        self.vocab_set = set(self.unigram_counts.keys())
        self.vocab = sorted(self.vocab_set)
        V = len(self.vocab)

        # compute smoothed conditional probabilities
        self.probs = {}
        for w in self.vocab:
            row = {}
            total = sum(self.bigram_counts[w].values())
            for v in self.vocab:
                count = self.bigram_counts[w].get(v, 0)
                row[v] = (count + laplace) / (total + laplace * V)
            self.probs[w] = row

    def save(self, path: str):
        obj = {
            "vocab": self.vocab,
            "unigram_counts": dict(self.unigram_counts),
            "bigram_counts": {k: dict(v) for k, v in self.bigram_counts.items()},
            "probs": self.probs,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str, tokenize=None):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        m = cls(tokenize=tokenize)
        m.vocab = obj.get("vocab", [])
        m.vocab_set = set(m.vocab)
        m.unigram_counts = Counter(obj.get("unigram_counts", {}))
        bigram_counts = obj.get("bigram_counts", {})
        m.bigram_counts = defaultdict(Counter)
        for k, v in bigram_counts.items():
            m.bigram_counts[k] = Counter(v)
        m.probs = obj.get("probs", {})
        return m

    def _sample_from_dist(self, dist: dict, temperature: float = 1.0) -> str:
        items = list(dist.items())
        words, probs = zip(*items)
        if temperature != 1.0:
            # apply temperature by raising probabilities (softmax temperature)
            probs = [p ** (1.0 / temperature) for p in probs]
        s = sum(probs)
        if s == 0:
            return random.choice(words)
        weights = [p / s for p in probs]
        return random.choices(words, weights=weights, k=1)[0]

    def generate(self, start_token: Optional[str] = None, max_tokens: int = 50, temperature: float = 1.0) -> List[str]:
        if not self.vocab:
            return []
        if start_token is None or start_token not in self.vocab_set:
            # sample a start token from unigram distribution
            words, counts = zip(*self.unigram_counts.items())
            total = sum(counts)
            weights = [c / total for c in counts]
            start_token = random.choices(words, weights=weights, k=1)[0]

        out = [start_token]
        cur = start_token
        for _ in range(max_tokens - 1):
            if cur in self.probs and self.probs[cur]:
                nxt = self._sample_from_dist(self.probs[cur], temperature=temperature)
            else:
                nxt = random.choice(self.vocab)
            out.append(nxt)
            cur = nxt
        return out


def _demo_text():
    # small demo corpus
    return (
        "this is a simple demo text this demo is only a small example "
        "this example shows how a bigram model works this is simple"
    )


def _default_tokenize(s: str) -> List[str]:
    # preserve punctuation as part of tokens, simple whitespace split
    return s.strip().split()


if __name__ == "__main__":
    text = _demo_text()
    model = BigramModel(tokenize=_default_tokenize)
    model.fit_from_text(text, laplace=1.0)

    print("Vocabulary:", model.vocab)

    print("Generated sequences:")
    for temp in (1.0, 0.8, 1.5):
        seq = model.generate(max_tokens=15, temperature=temp)
        print(f"temperature={temp}: ", " ".join(seq))

    # save and reload demo
    model.save("bigram_demo.json")
    loaded = BigramModel.load("bigram_demo.json", tokenize=_default_tokenize)
    print("Loaded model vocab size:", len(loaded.vocab))
