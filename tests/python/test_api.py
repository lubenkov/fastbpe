from __future__ import annotations

import numpy as np
import pytest
from tokenizers import Tokenizer

import fastbpe


@pytest.fixture(scope="module")
def tokenizer(tokenizer_file) -> fastbpe.Tokenizer:
    return fastbpe.Tokenizer.from_file(str(tokenizer_file("jarvis")))


@pytest.fixture(scope="module")
def reference(tokenizer_file) -> Tokenizer:
    return Tokenizer.from_file(str(tokenizer_file("jarvis")))


def test_properties(tokenizer):
    assert tokenizer.vocab_size == 32768
    assert tokenizer.added_token_count == 6
    assert tokenizer.has_normalizer is True
    assert "Tokenizer(" in repr(tokenizer)


def test_specials_round_trip(tokenizer):
    text = "<|system|>ты<|user|>привет<|assistant|>ок<|endoftext|>"
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids, skip_special_tokens=False) == text
    assert tokenizer.decode(ids) == "тыприветок"


def test_empty_text(tokenizer):
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_encode_to_numpy_uint16(tokenizer):
    text = "Привет, мир!"
    array = tokenizer.encode_to_numpy(text, dtype="uint16")
    assert isinstance(array, np.ndarray)
    assert array.dtype == np.uint16
    assert array.ndim == 1
    assert array.tolist() == tokenizer.encode(text)


def test_encode_to_numpy_uint32(tokenizer):
    text = "Привет, мир!"
    array = tokenizer.encode_to_numpy(text, dtype="uint32")
    assert array.dtype == np.uint32
    assert array.tolist() == tokenizer.encode(text)


def test_encode_to_numpy_empty(tokenizer):
    array = tokenizer.encode_to_numpy("")
    assert array.shape == (0,)


def test_encode_to_numpy_rejects_unknown_dtype(tokenizer):
    with pytest.raises(ValueError):
        tokenizer.encode_to_numpy("text", dtype="int8")


def test_encode_batch_to_numpy_offsets(tokenizer):
    texts = ["Привет", "мир!", "", "🙂"]
    flat, offsets = tokenizer.encode_batch_to_numpy(texts, dtype="uint32", num_threads=2)
    assert flat.dtype == np.uint32
    assert offsets.dtype == np.uint32
    assert len(offsets) == len(texts) + 1
    pieces = [flat[offsets[index] : offsets[index + 1]].tolist() for index in range(len(texts))]
    assert pieces == [tokenizer.encode(text) for text in texts]


def test_decode_batch(tokenizer):
    texts = ["Привет", "мир!", "🙂"]
    ids = [tokenizer.encode(text) for text in texts]
    decoded = tokenizer.decode_batch(ids, skip_special_tokens=False, num_threads=3)
    assert decoded == texts


def test_compression_on_russian(tokenizer, reference):
    text = (
        "Съешь же ещё этих мягких французских булок, да выпей чаю. "
        "Быстрая проверка токенизатора на русском тексте."
    )
    ids = tokenizer.encode(text)
    assert ids == reference.encode(text).ids
    assert len(ids) < len(text.encode("utf-8"))

def test_concurrent_batches_with_mixed_thread_counts(tokenizer):
    from concurrent.futures import ThreadPoolExecutor

    texts = ["Привет, мир!", "hello world", "12 34", "🙂"]
    expected = [tokenizer.encode(text) for text in texts]

    def work(threads: int):
        return tokenizer.encode_batch(texts, num_threads=threads)

    requests = [1, 2, 4, 8, 4, 2, 1, 8] * 8
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(work, requests))
    assert all(result == expected for result in results)
