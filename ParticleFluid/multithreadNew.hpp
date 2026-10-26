#pragma once

#ifndef MULTITHREADNEW_H

#define MULTITHREADNEW_H

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>
//#include "FastQueue.h"
//#include "blockingconcurrentqueue.h"

class ThreadPoolNEW {
public:
    explicit ThreadPoolNEW(std::size_t num_threads)
    {
        if (num_threads <= 0) {
            num_threads = 1;
        }

        thread_count = num_threads;
        stop_.store(false);
        tasks_ = new std::queue<std::function<void()>>[thread_count] {};
        //tasks_ = new moodycamel::BlockingConcurrentQueue<std::function<void()>>[thread_count];
        queue_mutexes_ = new std::mutex[thread_count]{};
        cvs_ = new std::condition_variable[thread_count]{};
        finished_cvs_ = new std::condition_variable[thread_count]{};
        counts = new std::atomic<int>[thread_count] {0};

        for (std::size_t i = 0; i < thread_count; ++i) {
            counts[i].store(0);
            threads_.emplace_back([this, i] {
                while (true) {

                    std::unique_lock<std::mutex> lock1(queue_mutexes_[i]);
                    /*cvs_[i].wait(lock1, [this, i] {
                        return true;
                        });*/

                    cvs_[i].wait(lock1, [this, i] {
                        return !tasks_[i].empty() || stop_;
                        });

                    /*std::unique_lock<std::mutex> lock1(queue_mutexes_[i]);
                    cvs_[i].wait(lock1, [this, i] {
                        return !tasks_[i].empty() || stop_;
                        });*/

                    if (stop_.load()) {
                        return;
                    }

                    if (!tasks_[i].empty()) {
                        std::function<void()> task;
                        task = std::move(tasks_[i].front());
                        tasks_[i].pop();
                        task();
                    }

                    //if (counts[i].load(std::memory_order_seq_cst) > 0) {
                    //    //count = counts[i].fetch_sub(1, std::memory_order_acq_rel);
                    //    std::function<void()> task;
                    //    
                    //    //tasks_[i].wait_dequeue(task);

                    //    task = move(tasks_[i].front());
                    //    tasks_[i].pop();

                    //    task();

                    //    counts[i].fetch_sub(1, std::memory_order_acq_rel);                        
                    //}

                    if (tasks_[i].empty()) {
                        lock1.unlock();
                        finished_cvs_[i].notify_all();
                    }

                    /*if (counts[i] == 0) {
                        finished_cvs_[i].notify_all();
                        std::unique_lock<std::mutex> lock1(queue_mutexes_[i]);
                        cvs_[i].wait(lock1, [this, i] {
                            return true;
                            });
                    }*/
                }
                });
        }
    }

    ~ThreadPoolNEW()
    {
        stop_ = true;

        for (int i = 0; i < thread_count; i++) {
            cvs_[i].notify_all();
        }

        for (auto& thread : threads_) {
            thread.join();
        }

        delete[] queue_mutexes_;
        delete[] cvs_;
        delete[] tasks_;
        delete[] finished_cvs_;
    }

    ThreadPoolNEW(const ThreadPoolNEW&) = delete;

    ThreadPoolNEW& operator=(const ThreadPoolNEW&) = delete;

    void enqueue(std::function<void()> task, int threadIdx)
    {
        std::unique_lock<std::mutex> lock(queue_mutexes_[threadIdx]);
        tasks_[threadIdx].push(std::move(task));
        //tasks_[threadIdx].enqueue(task);
        //counts[threadIdx].fetch_add(1, std::memory_order_acq_rel);
        /*lock.unlock();*/
        cvs_[threadIdx].notify_one();
    }

    //inline void wait()
    //{
    //    for (int i = 0; i < thread_count; i++) {
    //        std::mutex local;
    //        std::unique_lock<std::mutex> lock(local);
    //        //finished_cvs_[i].wait(lock, [this, i] {
    //            //return tasks_[i].empty() || stop_;
    //        //});
    //        finished_cvs_[i].wait(lock, [this, i] {
    //            //std::function<void()> task;
    //            return (tasks_[i].size_approx() == 0) || stop_;
    //            });
    //    }
    //}

    /*inline void wait()
    {
        for (int i = 0; i < thread_count; i++) {
            while (tasks_[i].size_approx() > 0) {};
        }
    }*/

    inline void wait()
    {
        for (int i = 0; i < thread_count; i++) {
            while (!tasks_[i].empty()) {};
        }
    }

    inline void wait_specific(int threadIdx)
    {
        //std::unique_lock<std::mutex> lock(queue_mutexes_[threadIdx]);
        /*finished_cvs_[threadIdx].wait(lock, [this, threadIdx] {
            return tasks_[threadIdx].empty() || stop_;
            });*/
        //std::function<void()> task;
        //finished_cvs_[threadIdx].wait(lock, [this, threadIdx, task] {
            //return tasks_[threadIdx].try_dequeue(task) || stop_;
            //});
    }

    std::size_t thread_count;

private:
    std::vector<std::thread> threads_;
    std::queue<std::function<void()>>* tasks_;
    //moodycamel::BlockingConcurrentQueue<std::function<void()>>* tasks_;
    std::mutex* queue_mutexes_;
    std::condition_variable* cvs_;
    std::condition_variable* finished_cvs_;
    std::atomic<int>* counts;

    std::atomic<bool> stop_;
};






//class ThreadPoolNEW2 {
//public:
//    explicit ThreadPoolNEW2(std::size_t num_threads)
//    {
//        if (num_threads <= 0) {
//            num_threads = 1;
//        }
//
//        thread_count = num_threads;
//
//        fast_queues = new FastQueue<std::function<void()>, 100, 1>[thread_count] {};
//        queue_mutexes_ = new std::mutex[thread_count]{};
//        cvs_ = new std::condition_variable[thread_count]{};
//        finished_cvs_ = new std::condition_variable[thread_count]{};
//
//        for (std::size_t i = 0; i < thread_count; ++i) {
//            threads_.emplace_back([this, i] {
//
//                std::function<void()> task;
//
//                while (true) {
//
//                    /*std::unique_lock<std::mutex> lock1(
//                        queue_mutexes_[i]);*/
//
//                    /*cvs_[i].wait(lock1, [this, i] {
//                        return !tasks_[i].empty() || stop_;
//                        });*/
//
//                    if (stop_) {
//                        return;
//                    }
//
//
//                    if (!fast_queues[i].IsEmpty(1)) {
//                        task = fast_queues[i].Pop(, 1);
//                        tasks_[i].pop();
//                    }
//                    //lock1.unlock();
//
//                    task();
//
//                    std::unique_lock<std::mutex> lock3(
//                        queue_mutexes_[i]);
//
//                    if (tasks_[i].empty()) {
//                        finished_cvs_[i].notify_all();
//                    }
//
//                    lock3.unlock();
//                }
//                });
//        }
//    }
//
//    ~ThreadPoolNEW2()
//    {
//        stop_ = true;
//
//        for (int i = 0; i < thread_count; i++) {
//            cvs_[i].notify_all();
//        }
//
//        for (auto& thread : threads_) {
//            thread.join();
//        }
//
//        delete[] queue_mutexes_;
//        delete[] cvs_;
//        delete[] tasks_;
//        delete[] finished_cvs_;
//    }
//
//    ThreadPoolNEW2(const ThreadPoolNEW2&) = delete;
//
//    ThreadPoolNEW2& operator=(const ThreadPoolNEW2&) = delete;
//
//    inline void enqueue(std::function<void()> task, int threadIdx)
//    {
//        fast_queues[threadIdx].Push(&task, 1);
//        cvs_[threadIdx].notify_one();
//    }
//
//    inline void wait()
//    {
//        for (int i = 0; i < thread_count; i++) {
//            std::unique_lock<std::mutex> lock(queue_mutexes_[i]);
//            finished_cvs_[i].wait(lock, [this, i] {
//                return tasks_[i].empty() || stop_;
//                });
//        }
//    }
//
//    inline void wait_specific(int threadIdx)
//    {
//        std::unique_lock<std::mutex> lock(queue_mutexes_[threadIdx]);
//        finished_cvs_[threadIdx].wait(lock, [this, threadIdx] {
//            return tasks_[threadIdx].empty() || stop_;
//            });
//    }
//
//    std::size_t thread_count;
//
//private:
//    std::vector<std::thread> threads_;
//    FastQueue<std::function<void()>, 100, 1>* fast_queues;
//    std::mutex* queue_mutexes_;
//    std::condition_variable* cvs_;
//    std::condition_variable* finished_cvs_;
//
//    bool stop_ = false;
//};
#endif MULTITHREADNEW_H