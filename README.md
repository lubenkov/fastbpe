# fastbpe

[![ci](https://github.com/lubenkov/fastbpe/actions/workflows/ci.yml/badge.svg)](https://github.com/lubenkov/fastbpe/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)

Compact C++20 inference engine for byte-level BPE tokenizers that loads Hugging Face
`tokenizer.json` files directly and reproduces `huggingface/tokenizers` token ids bit for bit.
Python bindings are built with nanobind; there are no heavy dependencies (no ICU, no Boost, no
`std::regex`).

## Highlights

- **Exact parity** with `huggingface/tokenizers`: NFC normalizer, GPT-2 byte-to-unicode mapping,
  `Digits(individual_digits=true)` + `ByteLevel` pre-tokenization, both `merges` encodings
  (`"a b"` and `["a", "b"]`), and special tokens extracted before pre-tokenization.
- **Zero regex**: a hand-written UTF-8 finite-state pre-tokenizer reproduces
  `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
- **O(N log N) BPE** over flat node arrays with a min-heap and lazy invalidation; no per-token
  allocations inside the merge loop.
- **Open-addressed `uint64_t` pair map** (`left << 32 | right`) with a compact rank/value payload.
- **Thread pool** with thread-local `Workspace` for `encode_batch` / `decode_batch`, GIL released
  for the whole Python call.
- **NumPy output** (`encode_to_numpy`, `encode_batch_to_numpy`) for corpus sharding pipelines.

## Architecture

```
tokenizer.json
   -> JsonLoader          added tokens, normalizer, pre_tokenizer, decoder, BPE model
   -> AddedTokenMatcher   trie over raw text (normalized=false) and normalized text
   -> NfcNormalizer       byte scan fast path, full decomposition + canonical order + composition
   -> PreTokenizer        GPT-2 FSM with binary-searched Unicode range tables, Digits(individual)
   -> BpeModel            char -> id, flat pair map, heap merges, bounded pretoken cache
   -> Decoder             byte-unicode reverse mapping, Rust-compatible lossy UTF-8
```

| Path | Role |
| --- | --- |
| `include/fastbpe/unicode_tables.hpp` | generated tables (decomposition, CCC, composites, categories) |
| `scripts/gen_unicode_tables.py` | reproducible generator (Python `unicodedata`) |
| `src/unicode_nfc.cpp` | NFC fast path and slow path |
| `src/pretokenizer.cpp` | GPT-2 FSM, `Digits` splitter |
| `src/bpe.cpp` | heap-based merge engine, pretoken cache integration |
| `src/flat_pair_map.cpp` | open-addressed pair table |
| `src/json_loader.cpp` | Hugging Face loader |
| `src/tokenizer.cpp` | encode/decode pipeline, lossy UTF-8 |
| `src/thread_pool.cpp` | worker pool used by batch APIs |
| `src/python/bindings.cpp` | nanobind module `_fastbpe` |

## Memory Layout & Trade-offs

**Manual FSM instead of `std::regex`.** `std::regex` cannot express `\p{L}`/`\p{N}`, backtracking
cost is unbounded, and stack depth on long runs is a real crash risk (hundreds of KB of whitespace
are normal in corpus shards). The FSM classifies each code point through sorted range tables with
binary search, keeps a two-byte ASCII fast path, and emits byte spans in a single forward pass. Span
output is O(1) amortized per pre-token and reuses one `std::vector<Span>`.

**Flat `prev`/`next` arrays instead of `std::list`.** A merge engine built on `std::list` allocates
a node per symbol and randomizes memory access; a naive vector implementation is O(N^2) because
every merge shifts the tail. fastbpe keeps `id`, `prev`, `next` in three contiguous `uint32_t`
vectors inside a reusable `Workspace`, links merged neighbours in O(1), and marks removed nodes with
a `0xFFFFFFFF` sentinel. Capacities are kept between pre-tokens, so a steady stream of words performs
no allocation at all after warm-up.

**Heap with lazy invalidation.** Candidate merges live in `std::vector<uint64_t>` used as a min-heap
of packed `(rank << 32 | position)`. A popped entry is validated against the current pair map and the
current node ids; stale entries (neighbours changed, node merged away) are dropped in O(1). Each
successful merge pushes at most two new candidates, so the whole pre-token costs O(N log N) with a
small constant.

**`uint64_t` open-addressed pair map.** `key = (left << 32) | right` with splitmix64 hashing,
linear probing, load factor <= 0.5 and power-of-two capacity. Values are a packed `{rank, merged_id}`
pair, so a lookup answers both "is this pair mergeable" and "with which rank" in one probe.
GPT-2's 50 000 merges fit in a few hundred KB instead of the megabytes an `unordered_map` with node
allocation would need.

**Trie for added tokens.** Special tokens are matched with a byte trie and longest-match semantics
before pre-tokenization, exactly like the reference implementation; a 256-bit first-byte bitmap
skips positions that cannot start a token.

**GIL release.** Every Python entry point (`encode`, `encode_batch`, `decode`, `decode_batch`,
`encode_to_numpy`, `encode_batch_to_numpy`) drops the GIL while the engine runs and re-acquires it
only to build Python objects or NumPy arrays. Batch calls keep a cached `ThreadPool` (held through a
`shared_ptr` for the whole call) and use thread-local workspaces, so parallel callers do not contend
on the tokenizer.

**NFC fast path.** Text is scanned byte by byte; if every code point is "NFC-safe" (no canonical
decomposition, no combining class, not a composition second element, not Hangul jamo) the input is
returned as a zero-copy `std::string_view`. Real Russian and English text almost always takes this
path.

## Parity

Verified against `huggingface/tokenizers` (Python wheels, same JSON file):

| Check | Cases | Result |
| --- | --- | --- |
| NFC vs Python `unicodedata` (all code points, composite pairs, Hangul, random) | 1 121 061 | 0 mismatches |
| Pre-tokenizer spans vs `pre_tokenize_str` (jarvis + gpt2) | 643 each | 0 mismatches |
| BPE-only vs `model.tokenize` (random byte strings) | ~975 each | 0 mismatches |
| Full `encode` ids and `decode` text | 1 048 strings x 2 tokenizers | 0 mismatches |
| Multithreaded `encode_batch` (3 runs) | 2 002 texts x 2 tokenizers | 0 mismatches |

The parity corpus includes Russian prose and dialogues, NFD-decomposed Cyrillic (`и` + U+0306,
`е` + U+0308), English contractions, numbers and dates, Python and C++ code, whitespace and newline
runs, emoji, chat special tokens, empty strings, and 100 KB stress strings.

## Benchmarks

Measured on this machine, `tokenizer.json` from `lubenkov/jarvis` (32 768 tokens), 256 KiB corpora,
minimum of 5 runs, 8 logical cores:

| corpus | fastbpe 1 thread | fastbpe 8 threads | hf/tokenizers 1 thread | hf/tokenizers batch | tiktoken 1 thread |
| --- | --- | --- | --- | --- | --- |
| Russian | 16.3 MB/s | 57.4 MB/s | 2.33 MB/s | 7.73 MB/s | 15.2 MB/s |
| English | 47.5 MB/s | 104.1 MB/s | 1.48 MB/s | 6.71 MB/s | 17.6 MB/s |
| C++ / Python code | 44.3 MB/s | 85.8 MB/s | 1.14 MB/s | 5.05 MB/s | 8.8 MB/s |

Latency for a short mixed sentence (median of 2 000 calls): **2.70 us** with fastbpe versus
**36.9 us** with the Hugging Face Python API.

Environment: Windows 10, Intel Core i5-1135G7 @ 2.40 GHz (8 logical cores), MSVC 19.52.37029.0,
CMake 4.3.1, Python 3.11.9, `tokenizers` 0.23.3, `tiktoken` 0.14.0.

Reproduce:

```bash
python scripts/fetch_fixtures.py
python benchmarks/bench.py --repeat 5 --threads 8
./build/benchmarks/fastbpe_bench .cache/fixtures/jarvis_tokenizer.json 5
```

The Hugging Face single-call column includes Python call overhead; the batch column is the fairest
multithreaded reference (`Tokenizer.encode_batch`). tiktoken is a single-threaded BPE reference.

## Quick Start

### Python

```python
import fastbpe

tok = fastbpe.Tokenizer.from_file("tokenizer.json")
ids = tok.encode("Привет, мир!")
text = tok.decode(ids, skip_special_tokens=False)

batch = tok.encode_batch(["hello", "мир"], num_threads=8)
arrays = tok.encode_to_numpy("Привет", dtype="uint16")          # 1-D NumPy array
flat, offsets = tok.encode_batch_to_numpy(["a", "b"], dtype="uint32")
```

Build and install:

```bash
pip install .
```

### C++

```cpp
#include "fastbpe/tokenizer.hpp"

fastbpe::Tokenizer tokenizer = fastbpe::Tokenizer::from_file("tokenizer.json");

std::vector<std::uint32_t> ids;
tokenizer.encode("Привет, мир!", ids);

std::string text;
tokenizer.decode_to(ids, text, /*skip_special_tokens=*/false);
```

CMake integration:

```cmake
add_subdirectory(fastbpe)
target_link_libraries(app PRIVATE fastbpe::fastbpe)
```

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Dependencies are fetched with `FetchContent` (`nlohmann/json`, Catch2 for tests). On machines without
network access to GitHub, point CMake at pre-downloaded sources:

```bash
cmake -S . -B build \
  -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/path/to/json \
  -DFETCHCONTENT_SOURCE_DIR_CATCH2=/path/to/Catch2
```

Presets: `release`, `debug`, `asan` (clang, ASan+UBSan), `tsan` (clang).

## Tests

```bash
build/tests/fastbpe_tests            # 43 cases, 545k assertions
python -m pytest tests/python               # parity against huggingface/tokenizers
python scripts/fetch_fixtures.py            # download jarvis and gpt2 fixtures
python scripts/gen_unicode_tables.py        # regenerate Unicode tables
```

## Supported configurations

- `normalizer`: `NFC` or `null`
- `pre_tokenizer`: `ByteLevel(add_prefix_space=false, use_regex=true)`, optionally preceded by
  `Digits(individual_digits=true)`, wrapped in `Sequence`
- `decoder`: `ByteLevel`; `post_processor`: `null` or a no-op `ByteLevel`
- `model`: `BPE` with dense vocabulary ids, both `merges` encodings, optional `unk_token`

Rejected with a clear error instead of silent divergence: `add_prefix_space=true`, `use_regex=false`,
`Digits(individual_digits=false)`, byte fallback, `ignore_merges`, BPE affixes, added-token
`lstrip`/`rstrip`/`single_word`, and template post-processors.

Unicode tables are generated from Python 3.11 `unicodedata` (Unicode 14.0.0); normalization is
Unicode-version stable for all code points that existed at that release.

## License

MIT, see [LICENSE](LICENSE).
