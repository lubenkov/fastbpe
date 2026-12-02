#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace fastbpe {

class ThreadPool {
public:
    explicit ThreadPool(unsigned workers = 0);

    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    void parallel_for(std::size_t count, const std::function<void(std::size_t)>& body);

    [[nodiscard]] unsigned size() const noexcept { return worker_count_; }

    [[nodiscard]] static unsigned default_worker_count() noexcept;

private:
    void worker_loop();

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_cv_;
    std::condition_variable done_cv_;
    const std::function<void(std::size_t)>* body_ = nullptr;
    std::size_t count_ = 0;
    std::atomic<std::size_t> cursor_{0};
    std::size_t active_ = 0;
    std::uint64_t generation_ = 0;
    bool stopping_ = false;
    unsigned worker_count_ = 0;
};

class SequentialExecutor {
public:
    void parallel_for(std::size_t count, const std::function<void(std::size_t)>& body) {
        for (std::size_t index = 0; index < count; ++index) {
            body(index);
        }
    }

    [[nodiscard]] unsigned size() const noexcept { return 1; }
};

}  // namespace fastbpe
