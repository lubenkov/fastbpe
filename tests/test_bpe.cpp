#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <new>
#include <string>
#include <vector>

#include "fastbpe/bpe.hpp"
#include "fastbpe/flat_pair_map.hpp"
#include "fastbpe/workspace.hpp"

namespace {

std::uint64_t key(std::uint32_t left, std::uint32_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | right;
}

fastbpe::BpeModel make_model() {
    fastbpe::BpeModel model;
    model.set_vocabulary({"a", "b", "c", "ab", "bc", "abc", "?", ""});
    model.set_merges({
        {1, 2, 4},
        {0, 1, 3},
        {3, 2, 5},
    });
    model.set_unknown_id(6);
    model.finalize();
    return model;
}

}  // namespace

TEST_CASE("flat pair map stores and finds entries", "[bpe][map]") {
    fastbpe::FlatPairMap map;
    for (std::uint32_t index = 0; index < 5000; ++index) {
        map.insert(key(index, index + 1), index, index + 7);
    }
    REQUIRE(map.size() == 5000);
    for (std::uint32_t index = 0; index < 5000; ++index) {
        const auto* value = map.find(key(index, index + 1));
        REQUIRE(value != nullptr);
        REQUIRE(value->rank == index);
        REQUIRE(value->merged_id == index + 7);
    }
    REQUIRE(map.find(key(5000, 5001)) == nullptr);
    REQUIRE(map.find(key(1, 0)) == nullptr);
    map.clear();
    REQUIRE(map.size() == 0);
    REQUIRE(map.find(key(0, 1)) == nullptr);
}

TEST_CASE("flat pair map overwrites duplicate keys", "[bpe][map]") {
    fastbpe::FlatPairMap map;
    map.insert(key(1, 2), 5, 9);
    map.insert(key(1, 2), 6, 10);
    const auto* value = map.find(key(1, 2));
    REQUIRE(value != nullptr);
    REQUIRE(value->rank == 6);
    REQUIRE(value->merged_id == 10);
    REQUIRE(map.size() == 1);
}

TEST_CASE("bpe merges by rank priority", "[bpe]") {
    const fastbpe::BpeModel model = make_model();
    fastbpe::Workspace workspace;
    std::vector<std::uint32_t> ids;

    model.encode("abc", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{0, 4});

    model.encode("ab", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{3});

    model.encode("bc", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{4});

    model.encode("cb", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{2, 1});

    model.encode("x", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{6});
}

TEST_CASE("bpe cache returns identical results", "[bpe][cache]") {
    const fastbpe::BpeModel model = make_model();
    fastbpe::Workspace workspace;
    std::vector<std::uint32_t> first;
    std::vector<std::uint32_t> second;
    model.encode("abc", first, workspace);
    model.encode("abc", second, workspace);
    REQUIRE(first == second);
    REQUIRE(workspace.cache.size() == 1);
}

TEST_CASE("bpe cache is invalidated when the model changes", "[bpe][cache]") {
    fastbpe::BpeModel first_model = make_model();
    fastbpe::BpeModel second_model;
    second_model.set_vocabulary({"a", "b", "c", "ab", "bc", "abc", "?", ""});
    second_model.set_merges({{0, 1, 3}});
    second_model.set_unknown_id(6);
    second_model.finalize();

    fastbpe::Workspace workspace;
    std::vector<std::uint32_t> ids;
    first_model.encode("abc", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{0, 4});
    second_model.encode("abc", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{3, 2});
}

TEST_CASE("workspace memory is reused between encodings", "[bpe][workspace]") {
    const fastbpe::BpeModel model = make_model();
    fastbpe::Workspace workspace;
    std::vector<std::uint32_t> ids;
    model.encode("abcabcabc", ids, workspace);
    const std::size_t capacity = workspace.ids.capacity();
    model.encode("abc", ids, workspace);
    REQUIRE(workspace.ids.capacity() == capacity);
}

TEST_CASE("bpe handles long inputs without quadratic blowup", "[bpe][stress]") {
    fastbpe::BpeModel model;
    model.set_vocabulary({"x", "y", "xy", "?"});
    model.set_merges({{0, 1, 2}});
    model.set_unknown_id(3);
    model.finalize();

    std::string text;
    text.reserve(200000);
    for (int index = 0; index < 100000; ++index) {
        text.push_back(index % 2 == 0 ? 'x' : 'y');
    }
    fastbpe::Workspace workspace;
    std::vector<std::uint32_t> ids;
    model.encode(text, ids, workspace);
    REQUIRE(ids.size() == 50000);
    for (const auto id : ids) {
        REQUIRE(id == 2);
    }
}

TEST_CASE("cache is invalidated when a model is rebuilt at the same address", "[bpe][cache]") {
    alignas(fastbpe::BpeModel) unsigned char storage[sizeof(fastbpe::BpeModel)];

    auto* first = new (storage) fastbpe::BpeModel();
    first->set_vocabulary({"a", "b", "ab", "?"});
    first->set_merges({{0, 1, 2}});
    first->set_unknown_id(3);
    first->finalize();

    fastbpe::Workspace workspace;
    std::vector<std::uint32_t> ids;
    first->encode("ab", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{2});
    const std::uint64_t first_model_id = first->model_id();
    first->~BpeModel();

    auto* second = new (storage) fastbpe::BpeModel();
    second->set_vocabulary({"a", "b", "ab", "?"});
    second->set_merges({});
    second->set_unknown_id(3);
    second->finalize();
    REQUIRE(second->model_id() != first_model_id);

    second->encode("ab", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{0, 1});
    second->~BpeModel();
}

TEST_CASE("model mutations invalidate the pretoken cache", "[bpe][cache]") {
    fastbpe::BpeModel model;
    model.set_vocabulary({"a", "[UNK]"});
    model.set_merges({});
    model.set_unknown_id(1);
    model.finalize();

    fastbpe::Workspace workspace;
    std::vector<std::uint32_t> ids;
    model.encode("z", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{1});

    model.set_unknown_id(0);
    model.encode("z", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{0});

    model.set_vocabulary({"a", "[UNK]", "z"});
    model.finalize();
    model.encode("z", ids, workspace);
    REQUIRE(ids == std::vector<std::uint32_t>{2});
}
