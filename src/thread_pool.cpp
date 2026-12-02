#include "fastbpe/thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace fastbpe {

unsigned ThreadPool::default_worker_count() noexcept {
    const unsigned hardware = std::thread::hardware_concurrency();
    return hardware == 0 ? 1 : hardware;
}

ThreadPool::ThreadPool(unsigned workers) {
    worker_count_ = workers == 0 ? default_worker_count() : workers;
    workers_.reserve(worker_count_);
    for (unsigned index = 0; index < worker_count_; ++index) {
        workers_.emplace_back([this] { worker_loop(); });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    start_cv_.notify_all();
    for (auto& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

void ThreadPool::worker_loop() {
    std::uint64_t seen = 0;
    while (true) {
        const std::function<void(std::size_t)>* body = nullptr;
        std::size_t count = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_cv_.wait(lock, [this, seen] { return stopping_ || generation_ != seen; });
            if (stopping_) {
                return;
            }
            seen = generation_;
            body = body_;
            count = count_;
        }
        while (true) {
            const std::size_t index = cursor_.fetch_add(1, std::memory_order_relaxed);
            if (index >= count) {
                break;
            }
            (*body)(index);
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (--active_ == 0) {
                done_cv_.notify_one();
            }
        }
    }
}

void ThreadPool::parallel_for(std::size_t count, const std::function<void(std::size_t)>& body) {
    if (count == 0) {
        return;
    }
    if (worker_count_ == 0) {
        for (std::size_t index = 0; index < count; ++index) {
            body(index);
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        body_ = &body;
        count_ = count;
        cursor_.store(0, std::memory_order_relaxed);
        active_ = worker_count_;
        ++generation_;
    }
    start_cv_.notify_all();

    while (true) {
        const std::size_t index = cursor_.fetch_add(1, std::memory_order_relaxed);
        if (index >= count) {
            break;
        }
        body(index);
    }

    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [this] { return active_ == 0; });
    body_ = nullptr;
    count_ = 0;
}

}  // namespace fastbpe
