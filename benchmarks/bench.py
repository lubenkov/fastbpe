#!/usr/bin/env python3
"""Throughput and latency comparison against Hugging Face tokenizers."""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import fastbpe

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = Path(os.environ.get("FASTBPE_FIXTURE_DIR", ROOT / ".cache" / "fixtures"))
TARGET_BYTES = 256 * 1024

SEEDS = {
    "russian": (
        "Съешь же ещё этих мягких французских булок, да выпей чаю. "
        "Быстрая проверка токенизатора на русском тексте: ёлка, йод, объявление, съёмка. "
    ),
    "english": (
        "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
        "How vexingly quick daft zebras jump! Sphinx of black quartz, judge my vow. "
    ),
    "code": (
        "std::vector<std::uint32_t> ids;\n"
        "for (const auto& token : tokens) { ids.push_back(token); }\n"
        "def encode(text: str) -> list[int]:\n"
        "    return tokenizer.encode(text)\n"
        "if (x != nullptr && y->size() > 0) { return x->at(0); }\n"
    ),
}

SENTENCE = "Привет, мир! Как дела? Hello world, 12345!"


def build_corpus(seed: str) -> str:
    text = seed * (TARGET_BYTES // len(seed.encode("utf-8")) + 1)
    return text


def measure(function, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        begin = time.perf_counter()
        function()
        samples.append(time.perf_counter() - begin)
    return min(samples)


def mb_per_second(size: int, seconds: float) -> float:
    return size / (1024 * 1024) / seconds


def split_chunks(text: str, max_bytes: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    size = 0
    for index, character in enumerate(text):
        width = len(character.encode("utf-8"))
        if size + width > max_bytes and index > start:
            chunks.append(text[start:index])
            start = index
            size = 0
        size += width
    if start < len(text):
        chunks.append(text[start:])
    return chunks


def bench_hf_batch(tokenizer, corpus: str, repeats: int) -> tuple[float, float]:
    chunks = split_chunks(corpus, 8192)
    tokenizer.encode_batch(chunks)
    seconds = measure(lambda: tokenizer.encode_batch(chunks), repeats)
    return mb_per_second(len(corpus.encode("utf-8")), seconds), seconds * 1000


def bench_fastbpe(tokenizer, corpus: str, repeats: int, threads: int) -> tuple[float, float]:
    tokenizer.encode(corpus)
    if threads <= 1:
        seconds = measure(lambda: tokenizer.encode(corpus), repeats)
    else:
        chunks = split_chunks(corpus, 8192)
        seconds = measure(
            lambda: tokenizer.encode_batch(chunks, num_threads=threads), repeats
        )
    return mb_per_second(len(corpus.encode("utf-8")), seconds), seconds * 1000


def bench_hf(tokenizer, corpus: str, repeats: int) -> tuple[float, float]:
    tokenizer.encode(corpus)
    seconds = measure(lambda: tokenizer.encode(corpus), repeats)
    return mb_per_second(len(corpus.encode("utf-8")), seconds), seconds * 1000


def bench_tiktoken(encoding, corpus: str, repeats: int) -> tuple[float, float]:
    encoding.encode(corpus, disallowed_special=())
    seconds = measure(lambda: encoding.encode(corpus, disallowed_special=()), repeats)
    return mb_per_second(len(corpus.encode("utf-8")), seconds), seconds * 1000


def latency_fastbpe(tokenizer, repeats: int) -> float:
    tokenizer.encode(SENTENCE)
    samples = []
    for _ in range(repeats):
        begin = time.perf_counter()
        tokenizer.encode(SENTENCE)
        samples.append(time.perf_counter() - begin)
    return statistics.median(samples) * 1e6


def latency_hf(tokenizer, repeats: int) -> float:
    tokenizer.encode(SENTENCE)
    samples = []
    for _ in range(repeats):
        begin = time.perf_counter()
        tokenizer.encode(SENTENCE)
        samples.append(time.perf_counter() - begin)
    return statistics.median(samples) * 1e6


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--latency-repeat", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--tokenizer", default=str(DEFAULT_DIR / "jarvis_tokenizer.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    path = Path(args.tokenizer)
    if not path.exists():
        print(f"missing tokenizer: {path}", file=sys.stderr)
        return 2

    ours = fastbpe.Tokenizer.from_file(str(path))
    from tokenizers import Tokenizer as HfTokenizer

    hf = HfTokenizer.from_file(str(path))

    tiktoken_encoding = None
    try:
        import tiktoken

        tiktoken_encoding = tiktoken.get_encoding("gpt2")
    except Exception:
        tiktoken_encoding = None

    rows = []
    for name, seed in SEEDS.items():
        corpus = build_corpus(seed)
        mbps, ms = bench_fastbpe(ours, corpus, args.repeat, 1)
        rows.append((name, "fastbpe", 1, mbps, ms))
        mbps, ms = bench_fastbpe(ours, corpus, args.repeat, args.threads)
        rows.append((name, "fastbpe", args.threads, mbps, ms))
        mbps, ms = bench_hf(hf, corpus, args.repeat)
        rows.append((name, "hf_tokenizers", 1, mbps, ms))
        mbps, ms = bench_hf_batch(hf, corpus, args.repeat)
        rows.append((name, "hf_tokenizers", args.threads, mbps, ms))
        if tiktoken_encoding is not None:
            mbps, ms = bench_tiktoken(tiktoken_encoding, corpus, args.repeat)
            rows.append((name, "tiktoken", 1, mbps, ms))

    if args.json:
        for row in rows:
            print(
                '{"corpus": "%s", "engine": "%s", "threads": %d, "mb_per_s": %.2f, "ms": %.2f}'
                % row
            )
    else:
        print(f"{'corpus':<10}{'engine':<16}{'threads':>8}{'MB/s':>10}{'ms/call':>10}")
        for name, engine, threads, mbps, ms in rows:
            print(f"{name:<10}{engine:<16}{threads:>8}{mbps:>10.2f}{ms:>10.3f}")
        print()
        print(f"latency fastbpe: {latency_fastbpe(ours, args.latency_repeat):.2f} us")
        print(f"latency hf:      {latency_hf(hf, args.latency_repeat):.2f} us")
    return 0


if __name__ == "__main__":
    sys.exit(main())
