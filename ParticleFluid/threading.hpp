#pragma once

#ifndef THREADING_H

#define THREADING_H

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>
#include <barrier>
#include "Application.hpp"
#include "particles.hpp"
#include "physics.hpp"
#include "position.hpp"

class Threading {
public:
    explicit Threading(
        Application& app,
        PositionVector* mouseWorld,
        bool* repelParticles,
        bool* attractParticles)
        : controllerDone( app.thread_divisor + 1 )
        , thread_count( app.thread_divisor )
    {
        if (!app.multithread) { return; }

        thread_count = app.thread_divisor;

        stop_.store(false);

        static std::barrier<>* controllerDoneRef = &controllerDone;

        //static PositionVector* mouseWorldRef = &mouseWorld;

        static Application* app_ref = &app;

        for (int i = 0; i < thread_count; ++i) {
            threads_.emplace_back([
                this,
                mouseWorld,
                repelParticles,
                attractParticles,
                i
            ] {
                while (true) {
                    if (app_ref->run) {
                        break;
                    }
                }
                __m256i i_end_v = _mm256_set1_epi32(app_ref->i_start[i]);
                while (true) {
                    [[unlikely]] if (stop_.load()) {
                        (*controllerDoneRef).arrive_and_drop();
                        return;
                    }

                    (*controllerDoneRef).arrive_and_wait();

                    predictPositionsSIMD(app_ref, app_ref->i_start[i], app_ref->i_end[i]);

                    //(*controllerDoneRef).arrive_and_wait();

                    computeArrayOfHashesSIMDv2(app_ref, app_ref->i_start[i], app_ref->i_end[i]);

                    for (int j = app_ref->i_start[i]; j < app_ref->i_end[i]; j++) {
                        app_ref->indices[j] = j;
                    }

                    //for (int j = app_ref->i_start[i]; j < app_ref->i_end[i]; j += app_ref->SIMDFactor){
                    //    __m256i particleIndices = _mm256_add_epi32(_mm256_set1_epi32(j), app_ref->SIMDindices);

                    //    __m256i idxMask = _mm256_cmpgt_epi32(i_end_v, particleIndices);

                    //	_mm256_maskstore_epi32(&app_ref->indices[j], idxMask, particleIndices);
                    //}

                    (*controllerDoneRef).arrive_and_wait();

                    (*controllerDoneRef).arrive_and_wait();

                    //for (int j = app_ref->i_start[i]; j < app_ref->i_end[i]; j++) {
                    //    app_ref->sortedHashes[j] = app_ref->hashes[app_ref->indices[j]];
                    //    //app->hashValues[j] = app->hashes[j].hash;
                    //}

                    //(*controllerDoneRef).arrive_and_wait();

                    //for (int j = app_ref->i_start[i]; j < app_ref->i_end[i]; j++) {
                    //    app_ref->hashes[j] = app_ref->sortedHashes[j];
                    //}

                    //(*controllerDoneRef).arrive_and_wait();

                    //(*controllerDoneRef).arrive_and_wait();
                    
                    updateAppStruct(app_ref, app_ref->i_start[i], app_ref->i_end[i]);

                    (*controllerDoneRef).arrive_and_wait();
                    
                    computeStartIdxs(app_ref, app_ref->i_start[i], app_ref->i_end[i]);

                    (*controllerDoneRef).arrive_and_wait();

                    computeEndIdxs(app_ref, app_ref->i_start[i], app_ref->i_end[i]);

                    (*controllerDoneRef).arrive_and_wait();

                    prepareNeighborsSIMD(app_ref, app_ref->i_start[i], app_ref->i_end[i]);

                    (*controllerDoneRef).arrive_and_wait();

                    updateDensitiesSIMD(*app_ref, app_ref->i_start[i], app_ref->i_end[i]);

                    (*controllerDoneRef).arrive_and_wait();

                    updateGradientVectorsSIMD(*app_ref, app_ref->i_start[i], app_ref->i_end[i]);

                    (*controllerDoneRef).arrive_and_wait();

                    updatePositionsSIMD(app_ref, *mouseWorld, *repelParticles, *attractParticles, app_ref->i_start[i], app_ref->i_end[i]);

                    //(*controllerDoneRef).arrive_and_wait();
                }
            });
        }
    }

    ~Threading()
    {
        for (auto& thread : threads_) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }

    std::size_t thread_count;
    std::barrier<> controllerDone;
    std::atomic<bool> stop_;
    std::vector<std::thread> threads_;
};

#endif THREADING_H