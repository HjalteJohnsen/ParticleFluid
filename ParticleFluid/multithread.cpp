#include "multithread.hpp"
#include "Application.hpp"
#include <utility>

ThreadPool::ThreadPool(std::size_t num_threads)
{
    if (num_threads == 0) {
        num_threads = 1;
    }

    thread_count = num_threads;

    for (size_t i = 0; i < num_threads; ++i) {
        threads_.emplace_back([this] {
            while (true) {
                std::function<void()> task;
                // The reason for putting the below code
                // here is to unlock the queue before
                // executing the task so that other
                // threads can perform enqueue tasks
                {
                    // Locking the queue so that data
                    // can be shared safely
                    std::unique_lock<std::mutex> lock(
                        queue_mutex_);

                    // Waiting until there is a task to
                    // execute or the pool is stopped
                    cv_.wait(lock, [this] {
                        return !tasks_.empty() || stop_;
                    });

                    // exit the thread in case the pool
                    // is stopped and there are no tasks
                    if (stop_ && tasks_.empty()) {
                        return;
                    }

                    // Get the next task from the queue
                    task = move(tasks_.front());
                    tasks_.pop();
                }

                task();

                if (unfinished_tasks_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lock(finished_mutex_);
                    finished_cv_.notify_all();
                }

                /*std::unique_lock<std::mutex> lock(queue_mutex_);
                --unfinished_tasks_;

                if (unfinished_tasks_ == 0) {
                    finished_cv_.notify_all();
                }*/
            }
        });
    }
}

ThreadPool::~ThreadPool()
{
    {
        // Lock the queue to update the stop flag safely
        std::unique_lock<std::mutex> lock(queue_mutex_);
        stop_ = true;
    }

    // Notify all threads
    cv_.notify_all();

    // Joining all worker threads to ensure they have
    // completed their tasks
    for (auto& thread : threads_) {
        thread.join();
    }
}

// Enqueue task for execution by the thread pool
void ThreadPool::enqueue(std::function<void()> task)
{
    unfinished_tasks_.fetch_add(1, std::memory_order_relaxed);

    {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        if (stop_) {
            unfinished_tasks_.fetch_sub(1, std::memory_order_relaxed);
            throw std::runtime_error("enqueue on stopped ThreadPool");
        }
        tasks_.emplace(std::move(task));
    }

    cv_.notify_one();
}

void ThreadPool::wait()
{
    std::unique_lock<std::mutex> qlock(finished_mutex_);

    finished_cv_.wait(qlock, [this] {
        return unfinished_tasks_.load(std::memory_order_acquire) == 0;
        });

    /*finished_cv_.wait(qlock, [this] {
        return unfinished_tasks_ == 0;
        });*/

    //qlock.unlock();
}