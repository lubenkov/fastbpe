#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "fastbpe/thread_pool.hpp"
#include "fastbpe/tokenizer.hpp"
#include "fastbpe/version.hpp"

namespace nb = nanobind;

namespace {

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> make_numpy(std::vector<T>&& values) {
    auto* storage = new std::vector<T>(std::move(values));
    const std::size_t size = storage->size();
    if (storage->empty()) {
        storage->push_back(T{});
    }
    nb::capsule owner(storage, [](void* pointer) noexcept {
        delete static_cast<std::vector<T>*>(pointer);
    });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(storage->data(), {size}, owner);
}

nb::object make_ids_array(std::vector<std::uint32_t>&& ids, const std::string& dtype) {
    if (dtype == "uint32") {
        return nb::cast(make_numpy<std::uint32_t>(std::move(ids)));
    }
    if (dtype == "uint16") {
        std::vector<std::uint16_t> narrow;
        narrow.reserve(ids.size());
        for (const std::uint32_t id : ids) {
            if (id > 0xFFFFu) {
                throw std::invalid_argument("token id does not fit into uint16, use dtype='uint32'");
            }
            narrow.push_back(static_cast<std::uint16_t>(id));
        }
        return nb::cast(make_numpy<std::uint16_t>(std::move(narrow)));
    }
    throw std::invalid_argument("dtype must be 'uint16' or 'uint32'");
}

class PyTokenizer {
public:
    explicit PyTokenizer(fastbpe::Tokenizer tokenizer)
        : tokenizer_(std::move(tokenizer)), pool_mutex_(std::make_unique<std::mutex>()) {}

    PyTokenizer(PyTokenizer&&) noexcept = default;
    PyTokenizer& operator=(PyTokenizer&&) noexcept = default;
    PyTokenizer(const PyTokenizer&) = delete;
    PyTokenizer& operator=(const PyTokenizer&) = delete;

    static PyTokenizer from_file(const std::string& path) {
        return PyTokenizer(fastbpe::Tokenizer::from_file(path));
    }

    static PyTokenizer from_json(const std::string& text) {
        return PyTokenizer(fastbpe::Tokenizer::from_json(text));
    }

    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const {
        std::vector<std::uint32_t> ids;
        {
            const nb::gil_scoped_release release;
            tokenizer_.encode(text, ids);
        }
        return ids;
    }

    [[nodiscard]] std::vector<std::vector<std::uint32_t>> encode_batch(
        const std::vector<std::string>& texts, unsigned num_threads) {
        std::vector<std::string_view> views;
        views.reserve(texts.size());
        for (const std::string& text : texts) {
            views.emplace_back(text);
        }
        std::vector<std::vector<std::uint32_t>> out;
        const std::shared_ptr<fastbpe::ThreadPool> pool = pool_for(num_threads);
        {
            const nb::gil_scoped_release release;
            tokenizer_.encode_batch(views, out, *pool);
        }
        return out;
    }

    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids,
                                     bool skip_special_tokens) const {
        std::string text;
        {
            const nb::gil_scoped_release release;
            tokenizer_.decode_to(std::span<const std::uint32_t>(ids.data(), ids.size()), text,
                                 skip_special_tokens);
        }
        return text;
    }

    [[nodiscard]] std::vector<std::string> decode_batch(
        const std::vector<std::vector<std::uint32_t>>& ids, bool skip_special_tokens,
        unsigned num_threads) {
        std::vector<std::string> out;
        const std::shared_ptr<fastbpe::ThreadPool> pool = pool_for(num_threads);
        {
            const nb::gil_scoped_release release;
            tokenizer_.decode_batch(
                std::span<const std::vector<std::uint32_t>>(ids.data(), ids.size()), out, *pool,
                skip_special_tokens);
        }
        return out;
    }

    [[nodiscard]] nb::object encode_to_numpy(std::string_view text,
                                             const std::string& dtype) const {
        std::vector<std::uint32_t> ids;
        {
            const nb::gil_scoped_release release;
            tokenizer_.encode(text, ids);
        }
        return make_ids_array(std::move(ids), dtype);
    }

    [[nodiscard]] nb::tuple encode_batch_to_numpy(const std::vector<std::string>& texts,
                                                  const std::string& dtype, unsigned num_threads) {
        const std::vector<std::vector<std::uint32_t>> encoded = encode_batch(texts, num_threads);
        std::size_t total = 0;
        for (const auto& ids : encoded) {
            total += ids.size();
        }
        std::vector<std::uint32_t> flat;
        flat.reserve(total);
        std::vector<std::uint32_t> offsets;
        offsets.reserve(encoded.size() + 1);
        offsets.push_back(0);
        for (const auto& ids : encoded) {
            flat.insert(flat.end(), ids.begin(), ids.end());
            offsets.push_back(static_cast<std::uint32_t>(flat.size()));
        }
        return nb::make_tuple(make_ids_array(std::move(flat), dtype),
                              make_numpy<std::uint32_t>(std::move(offsets)));
    }

    [[nodiscard]] std::size_t vocab_size() const { return tokenizer_.vocabulary_size(); }

    [[nodiscard]] std::size_t added_token_count() const { return tokenizer_.added_token_count(); }

    [[nodiscard]] bool has_normalizer() const { return tokenizer_.has_normalizer(); }

    [[nodiscard]] std::string repr() const {
        return "Tokenizer(vocab_size=" + std::to_string(tokenizer_.vocabulary_size()) +
               ", added_tokens=" + std::to_string(tokenizer_.added_token_count()) + ")";
    }

private:
    std::shared_ptr<fastbpe::ThreadPool> pool_for(unsigned num_threads) {
        const unsigned threads = num_threads == 0 ? fastbpe::ThreadPool::default_worker_count()
                                                  : num_threads;
        const std::lock_guard<std::mutex> lock(*pool_mutex_);
        if (!pool_ || pool_threads_ != threads) {
            pool_ = std::make_shared<fastbpe::ThreadPool>(threads);
            pool_threads_ = threads;
        }
        return pool_;
    }

    fastbpe::Tokenizer tokenizer_;
    std::unique_ptr<std::mutex> pool_mutex_;
    std::shared_ptr<fastbpe::ThreadPool> pool_;
    unsigned pool_threads_ = 0;
};

}  // namespace

NB_MODULE(_fastbpe, m) {
    m.doc() = "Fast byte-level BPE tokenizer with Hugging Face tokenizer.json support";
    m.attr("__version__") = FASTBPE_VERSION_STRING;

    nb::class_<PyTokenizer>(m, "Tokenizer")
        .def_static("from_file", &PyTokenizer::from_file, nb::arg("path"),
                    "Load a Hugging Face tokenizer.json file.")
        .def_static("from_json", &PyTokenizer::from_json, nb::arg("json"),
                    "Load a tokenizer from an in-memory tokenizer.json document.")
        .def("encode", &PyTokenizer::encode, nb::arg("text"),
             "Encode text into token ids.")
        .def("encode_batch", &PyTokenizer::encode_batch, nb::arg("texts"),
             nb::arg("num_threads") = 0, "Encode a batch of texts in parallel.")
        .def("decode", &PyTokenizer::decode, nb::arg("ids"),
             nb::arg("skip_special_tokens") = true, "Decode token ids into text.")
        .def("decode_batch", &PyTokenizer::decode_batch, nb::arg("ids"),
             nb::arg("skip_special_tokens") = true, nb::arg("num_threads") = 0,
             "Decode a batch of token id sequences in parallel.")
        .def("encode_to_numpy", &PyTokenizer::encode_to_numpy, nb::arg("text"),
             nb::arg("dtype") = "uint16", "Encode text into a one-dimensional NumPy array.")
        .def("encode_batch_to_numpy", &PyTokenizer::encode_batch_to_numpy, nb::arg("texts"),
             nb::arg("dtype") = "uint16", nb::arg("num_threads") = 0,
             "Encode a batch into a flat NumPy array plus offsets.")
        .def_prop_ro("vocab_size", &PyTokenizer::vocab_size)
        .def_prop_ro("added_token_count", &PyTokenizer::added_token_count)
        .def_prop_ro("has_normalizer", &PyTokenizer::has_normalizer)
        .def("__repr__", &PyTokenizer::repr);
}


