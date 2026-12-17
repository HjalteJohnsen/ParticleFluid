#!/bin/bash
g++ -std=c++20 -g -mfma -mavx2 -fmax-errors=0 -O3 -LTCG -flto -I./ParticleFluid -L./ParticleFluid  ParticleFluid/main.cpp ParticleFluid/multithread.cpp ParticleFluid/physics.cpp -o ParticleFluidProgram -lSDL3 -Wl,-rpath,.
