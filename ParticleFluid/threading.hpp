#pragma once

#ifndef THREADING_H

#define THREADING_H

//#include <condition_variable>
//#include <cstddef>
//#include <functional>
//#include <mutex>
//#include <queue>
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
        , workingIntArrays(new int* [app.thread_divisor])
        , workingFloatArrays(new float* [app.thread_divisor])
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
                thread_local int* workingIntArray = new int[app_ref->particleCount] {0};
                thread_local float* workingFloatArray = new float[app_ref->particleCount] {0.0f};
                workingIntArrays[i] = workingIntArray;
                workingFloatArrays[i] = workingFloatArray;
                //int* workingIntArray = new int[app_ref->i_end[i] - app_ref->i_start[i]];
                //float* workingFloatArray = new float[app_ref->i_end[i] - app_ref->i_start[i]] {0.0f};
              	//sched_setaffinity(i);
	  	        while (true) {
                    if (app_ref->run) {
                        break;
                    }
                }
                while (true) {
                    if (this->stop_.load()) {
                        (*controllerDoneRef).arrive_and_drop();
                        workingIntArrays[i] = nullptr;
                        workingFloatArrays[i] = nullptr;
                        delete[] workingIntArray;
                        delete[] workingFloatArray;
                        return;
                    }
                    simStep(app_ref, i, mouseWorld, repelParticles, attractParticles, controllerDoneRef, workingFloatArray);
		        }
            });
        }
    }
	
    void simStep(
        Application* app_ref,
        int i,
        PositionVector* mouseWorld,
        bool* repelParticles,
        bool* attractParticles,
        std::barrier<>* controllerDoneRef,
        float* workingFloatArray
    ) {
        thread_local __m256i i_end_v = _mm256_set1_epi32(app_ref->i_end[i]);
		thread_local __m256i SIMDindices;
		thread_local __m256i mask;
        thread_local int i_start = app_ref->i_start[i];
        thread_local int i_end = app_ref->i_end[i];

        (*controllerDoneRef).arrive_and_wait();

        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

        predictPositionsSIMD(app_ref, app_ref->i_start[i], app_ref->i_end[i]);

        //(*controllerDoneRef).arrive_and_wait();

        computeArrayOfHashesSIMDv2(app_ref, i_start, i_end);

        for (thread_local int j = i_start; j <= i_end; j += app_ref->SIMDFactor) {
            SIMDindices = _mm256_add_epi32(_mm256_set1_epi32(j), app_ref->SIMDindices);

            mask = _mm256_or_epi32(_mm256_cmpgt_epi32(i_end_v, SIMDindices), _mm256_cmpeq_epi32(i_end_v, SIMDindices));

            _mm256_maskstore_epi32(&app_ref->indices[j], mask, SIMDindices);
        }

        (*controllerDoneRef).arrive_and_wait();

        (*controllerDoneRef).arrive_and_wait();

        //(*controllerDoneRef).arrive_and_wait();

        //(*controllerDoneRef).arrive_and_wait();

        updateAppStruct(app_ref, i_start, i_end);

        //(*controllerDoneRef).arrive_and_wait();

        computeStartIdxs(app_ref, i_start, i_end);

        //(*controllerDoneRef).arrive_and_wait();

        computeEndIdxs(app_ref, i_start, i_end);

        (*controllerDoneRef).arrive_and_wait();

        prepareNeighborsSIMD(app_ref, i_start, i_end);

        (*controllerDoneRef).arrive_and_wait();

        for (int j = 0; j <= app_ref->particleCount; j++) {
            workingFloatArray[j] = 0;
        }
        for (int j = i_start; j <= i_end; j++) {
            app_ref->sortedVertexDensities[j] = 0;
            app_ref->sortedVertexPressures[j] = 0;
        }
        
        (*controllerDoneRef).arrive_and_wait();

        //for (int j = app_ref->i_start[i]; j < app_ref->i_end[i]; j++) {
        //	app_ref->sortedVertexDensities[j] = 0;
        //}

        updateDensitiesSIMD(*app_ref, i_start, i_end, workingFloatArray);

        (*controllerDoneRef).arrive_and_wait();

        //for (int j = app_ref->i_start[i]; j < app_ref->i_end[i]; j++) {
        //    app_ref->sortedVertexDensities[j] = 0;
        //}

        //// Accumulate Densities form all threads
        //for (int i = 0; i < app_ref->thread_divisor; i++) {
        //    for (int j = app_ref->i_start[i]; j < app_ref->i_end[i]; j++) {
        //        float* temp = workingFloatArrays[i];
        //        app_ref->sortedVertexDensities[j] += temp[j];
        //    }
        //}

        //for (int j = 0; j <= app_ref->vertexCount; j++) {
        //    workingFloatArray[j] = 0;
        //}

        (*controllerDoneRef).arrive_and_wait();

        for (int j = i_start; j <= i_end; j++) {
            app_ref->sortedVertexPressures[j] = convertDensityToPressure(*app_ref, j);
        }

        updateGradientVectorsSIMD(*app_ref, i_start, i_end, workingFloatArray);

        (*controllerDoneRef).arrive_and_wait();

        //(*controllerDoneRef).arrive_and_wait();

    }
    ~Threading()
    {
        for (auto& thread : threads_) {
            //if (thread.joinable()) {
                thread.join();
            //}
        }
        delete[] workingFloatArrays;
        delete[] workingIntArrays;
    }

    int** workingIntArrays;
    float** workingFloatArrays;
    std::size_t thread_count;
    std::barrier<> controllerDone;
    std::atomic<bool> stop_;
    std::vector<std::thread> threads_;
};

#endif
