#!/bin/bash
g++ -std=c++20 -g -mfma -mavx2 -fmax-errors=0 -lSDL3 -O2 -LTCG -LTO -Werror ParticleFluid/main.cpp ParticleFluid/multithread.cpp -o ParticleFluidProgram
