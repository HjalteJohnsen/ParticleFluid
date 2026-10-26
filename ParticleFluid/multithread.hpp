#pragma once

#ifndef MULTITHREAD_H

#define MULTITHREAD_H

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

class ThreadPool {
public:
    explicit ThreadPool(std::size_t num_threads = std::thread::hardware_concurrency());
    
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    
    ThreadPool& operator=(const ThreadPool&) = delete;

    void enqueue(std::function<void()> task);
    
    void wait();
    
    std::condition_variable global_cv;
    
    std::size_t thread_count = 0;

    size_t thread_divisor = thread_count;
private:

    std::vector<std::thread> threads_;
    std::queue<std::function<void()>> tasks_;

    std::mutex queue_mutex_;
    std::mutex finished_mutex_;

    std::condition_variable cv_;
    std::condition_variable finished_cv_;

    bool stop_ = false;
    std::atomic<std::size_t> unfinished_tasks_{ 0 };
};

#endif MULTITHREAD_H