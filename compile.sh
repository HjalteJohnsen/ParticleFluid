#!/bin/bash
g++ -std=c++20 -mfma -mavx2 -fmax-errors=0 -lSDL3 -O3 ParticleFluid/main.cpp ParticleFluid/multithread.cpp -o ParticleFluidProgram
