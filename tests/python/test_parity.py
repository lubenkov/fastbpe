from __future__ import annotations

import random

import pytest
from tokenizers import Tokenizer

import fastbpe

TOKENIZERS = ("jarvis", "gpt2")

FIXED_TEXTS = [
    "",
    " ",
    "   ",
    "\t\n",
    "Привет, мир!",
    "ёлка йод Йошкар-Ола",
    "и\u0306 ё\u0308",
    "И\u0306 Ё\u0308",
    "Съешь же ещё этих мягких французских булок, да выпей чаю.",
    "The quick brown fox jumps over the lazy dog.",
    "don't won't I'll we're they've he'd",
    "12345",
    "3.14",
    "1,000,000",
    "2024-01-31T23:59:59Z",
    "31.12.2023",
    "def foo(x): return x + 1",
    "std::vector<int> v; // comment",
    "import numpy as np",
    "🙂🙃👍🏽🇷🇺",
    "你好世界",
    "한국어",
    "mixed Привет world 123 !!! 🙂",
    "<|system|>ты полезный<|user|>привет<|assistant|>ок<|endoftext|>",
    "<|pad|><|pad|>",
    "[UNK] unknown <|endoftext|>",
    "   leading and trailing   ",
    "a" * 300,
    "Привет" * 40,
    "!!!???...,,,;;;:::",
    "Ω≈ç√∫˜µ≤≥÷",
    "email@example.com and https://github.com/lubenkov/fastbpe",
    "café naïve résumé",
    "cafe\u0301 nai\u0308ve re\u0301sume\u0301",
    "Ξεσκεπάζω την ψυχοφθόρα βδελυγμία",
    "Подъезд объявление съёмка",
    "−42 °C ± 3%",
    "Ⅰ Ⅱ Ⅲ ⅰ ⅱ ⅲ",
    "١٢٣ ٤٥٦",
    "１２３ ４５６",
    "word" + " " * 20 + "word",
    "a\u00A0b\u200Bc",
    "line1\nline2\r\nline3",
    "x" * 100000,
    "Привет" * 10000,
    " " * 50000,
    "<|user|>" * 5000,
]


def _random_texts(count: int = 1000) -> list[str]:
    rng = random.Random(20240517)
    russian = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    english = "abcdefghijklmnopqrstuvwxyz"
    punctuation = "!?.,;:-—…()[]{}'\""
    digits = "0123456789"
    emoji = ["🙂", "🇷🇺", "👍🏽", "—", "\u200B"]
    specials = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>", "<|pad|>", "[UNK]"]
    texts: list[str] = []
    for _ in range(count):
        parts: list[str] = []
        for _ in range(rng.randint(1, 18)):
            choice = rng.random()
            if choice < 0.3:
                parts.append("".join(rng.choice(russian) for _ in range(rng.randint(1, 10))))
            elif choice < 0.5:
                parts.append("".join(rng.choice(english) for _ in range(rng.randint(1, 10))))
            elif choice < 0.62:
                parts.append("".join(rng.choice(digits) for _ in range(rng.randint(1, 6))))
            elif choice < 0.72:
                parts.append("".join(rng.choice(punctuation) for _ in range(rng.randint(1, 3))))
            elif choice < 0.8:
                parts.append(rng.choice(specials))
            elif choice < 0.88:
                parts.append(rng.choice(emoji))
            elif choice < 0.94:
                parts.append(rng.choice([" ", "  ", "\t", "\n", "\u00A0"]))
            else:
                parts.append(rng.choice(["й", "ё", "Й", "Ё", "e\u0301", "c\u0327"]))
            if rng.random() < 0.6:
                parts.append(" ")
        texts.append("".join(parts))
    return texts


def build_corpus() -> list[str]:
    corpus = list(FIXED_TEXTS)
    corpus.extend(_random_texts())
    return corpus


CORPUS = build_corpus()


@pytest.fixture(scope="module", params=TOKENIZERS)
def tokenizer_pair(request, tokenizer_file):
    path = tokenizer_file(request.param)
    reference = Tokenizer.from_file(str(path))
    candidate = fastbpe.Tokenizer.from_file(str(path))
    return candidate, reference


def test_encode_matches_hugging_face(tokenizer_pair):
    candidate, reference = tokenizer_pair
    failures = []
    for text in CORPUS:
        expected = reference.encode(text).ids
        actual = candidate.encode(text)
        if actual != expected:
            failures.append((text, expected, actual))
    assert not failures, f"{len(failures)} mismatches, first: {failures[0]}"


def test_decode_matches_hugging_face(tokenizer_pair):
    candidate, reference = tokenizer_pair
    failures = []
    for text in CORPUS:
        ids = reference.encode(text).ids
        expected = reference.decode(ids, skip_special_tokens=False)
        actual = candidate.decode(ids, skip_special_tokens=False)
        if actual != expected:
            failures.append((text, expected, actual))
    assert not failures, f"{len(failures)} mismatches, first: {failures[0]}"


def test_round_trip_without_specials(tokenizer_pair):
    candidate, reference = tokenizer_pair
    specials = ("<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>", "<|pad|>", "[UNK]")
    for text in CORPUS:
        if any(marker in text for marker in specials):
            continue
        ids = candidate.encode(text)
        assert candidate.decode(ids) == reference.decode(ids)


def test_encode_batch_matches_single(tokenizer_pair):
    candidate, reference = tokenizer_pair
    texts = CORPUS[:200]
    batch = candidate.encode_batch(texts, num_threads=4)
    assert batch == [candidate.encode(text) for text in texts]
    assert batch == [reference.encode(text).ids for text in texts]
