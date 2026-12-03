#include "fastbpe/thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace fastbpe {
namespace {

thread_local const ThreadPool* t_current_pool = nullptr;

}  // namespace

unsigned ThreadPool::default_worker_count() noexcept {
    const unsigned hardware = std::thread::hardware_concurrency();
    return hardware == 0 ? 1 : hardware;
}

ThreadPool::ThreadPool(unsigned threads) {
    thread_count_ = threads == 0 ? default_worker_count() : threads;
    if (thread_count_ > 1) {
        workers_.reserve(thread_count_ - 1);
        try {
            for (unsigned index = 1; index < thread_count_; ++index) {
                workers_.emplace_back([this] { worker_loop(); });
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> guard(mutex_);
                stopping_ = true;
            }
            start_cv_.notify_all();
            for (auto& worker : workers_) {
                if (worker.joinable()) {
                    worker.join();
                }
            }
            throw;
        }
    }
}

ThreadPool::~ThreadPool() {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        idle_cv_.wait(lock, [this] { return !busy_; });
        stopping_ = true;
    }
    start_cv_.notify_all();
    for (auto& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

void ThreadPool::run_chunk(const std::function<void(std::size_t)>& body, std::size_t count) {
    while (true) {
        if (failed_.load(std::memory_order_relaxed)) {
            return;
        }
        const std::size_t index = cursor_.fetch_add(1, std::memory_order_relaxed);
        if (index >= count) {
            return;
        }
        try {
            body(index);
        } catch (...) {
            {
                std::lock_guard<std::mutex> guard(mutex_);
                if (!error_) {
                    error_ = std::current_exception();
                }
            }
            failed_.store(true, std::memory_order_relaxed);
            cursor_.store(count, std::memory_order_relaxed);
            return;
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
        t_current_pool = this;
        run_chunk(*body, count);
        t_current_pool = nullptr;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            if (--active_ == 0) {
                done_cv_.notify_one();
            }
        }    }
}

void ThreadPool::parallel_for(std::size_t count, const std::function<void(std::size_t)>& body) {
    if (count == 0) {
        return;
    }
    if (thread_count_ <= 1 || t_current_pool == this) {
        for (std::size_t index = 0; index < count; ++index) {
            body(index);
        }
        return;
    }

    {
        std::unique_lock<std::mutex> lock(mutex_);
        idle_cv_.wait(lock, [this] { return !busy_; });
        busy_ = true;
        body_ = &body;
        count_ = count;
        cursor_.store(0, std::memory_order_relaxed);
        failed_.store(false, std::memory_order_relaxed);
        error_ = nullptr;
        active_ = workers_.size();
        ++generation_;
    }
    start_cv_.notify_all();

    const ThreadPool* previous_pool = t_current_pool;
    t_current_pool = this;
    run_chunk(body, count);
    t_current_pool = previous_pool;

    std::exception_ptr captured;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [this] { return active_ == 0; });
        body_ = nullptr;
        count_ = 0;
        busy_ = false;
        idle_cv_.notify_one();
        captured = error_;
        error_ = nullptr;
    }
    if (captured) {
        std::rethrow_exception(captured);
    }
}

}  // namespace fastbpe
