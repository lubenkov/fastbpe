#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace fastbpe {

class ThreadPool {
public:
    explicit ThreadPool(unsigned threads = 0);

    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    void parallel_for(std::size_t count, const std::function<void(std::size_t)>& body);

    [[nodiscard]] unsigned size() const noexcept { return thread_count_; }

    [[nodiscard]] static unsigned default_worker_count() noexcept;

private:
    void worker_loop();

    void run_chunk(const std::function<void(std::size_t)>& body, std::size_t count);

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_cv_;
    std::condition_variable done_cv_;
    std::condition_variable idle_cv_;
    const std::function<void(std::size_t)>* body_ = nullptr;
    std::size_t count_ = 0;
    std::atomic<std::size_t> cursor_{0};
    std::atomic<bool> failed_{false};
    std::size_t active_ = 0;
    std::uint64_t generation_ = 0;
    std::exception_ptr error_;
    bool stopping_ = false;
    bool busy_ = false;
    unsigned thread_count_ = 1;
};

class SequentialExecutor {
public:
    void parallel_for(std::size_t count, const std::function<void(std::size_t)>& body) const {
        for (std::size_t index = 0; index < count; ++index) {
            body(index);
        }
    }

    [[nodiscard]] unsigned size() const noexcept { return 1; }
};

}  // namespace fastbpe
