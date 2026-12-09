# ParticleFluid
Welcome to my personal Lagrangian SPH fluid simulation engine's github repository!
This project was inspired by a youtube video made by a creater who goes by the name "Sebastian Lague" on youtube. [Link to the video in question](https://www.youtube.com/watch?v=rSKMYc1CQHE)  
As such, there is a significant amount of code in this repository which will look similar if not identical to his code. I have explicit written permission to make this repo public from Sebastian.  
There are many more disclaimers about this project, which can all be found at the bottom of this document.  
The purpose of the project has primarily been to educate myself about performance considerations, but also to create a demoable project, where i can show how big of a difference performant code can make.  
AI has been involved at several points in the creation of the project, however i'm fairly confident i have reviewed, if not changed, most of the lines of code in the entire repo.  

## Architecture notes
The engine features a fully CPU side fluid simulation algorithm written almost entirely in AVX2 intrinsics.  
As such, the SIMD flag assumes compatibility with the AVX2 instruction set.  
The reason i didn't use a newer instruction set, is simply because my CPU is 12 years old and this is the latest instruction set that my CPU supports.  
The 'multithread' option uses a separate multithreading implementation in which a section of particles are statically assigned to that thread. As such, no work stealing thread pool is used.  
The project also features an implementation of a thread-pool in which threads are assigned an ID, such that jobs can be assigned to individual threads.  
Rendering and physics updates are done asynchronously in the engine and the rendering framerate is locked with a simulation setting. The phys updates are uncapped.  
Furthermore, the physics are delta-time normalized, which means that the simulation scales the influence of a physics update iteration by the amount of time it took to compute.  
The project needs the compiled SPIR-V shader binaries to be in the outermost folder of the project!  
SDL3 is the only library dependency of the project.  

## Performance
The 'perf' linux profiler was used to evaluate the performance of the simulation engine in more detail.

### Hardware
CPU: Intel i7-5820k
RAM: 16GB DDR4, 2666 MHZ, C16
GPU: RTX 3070

### Simulation settings
NOTE: Only settings that affect the performance of the engine significantly are included here. There are many more settings!  
Particle Count: 10000  
Grid Divisor: 30  
SIMD: True  
Multithread: True  

### Measured Performance Metrics
CPUs utilized: ~8  
Context-Switches: ~3.5 K/sec  
Page-Faults: ~68.503 /sec  
Instructions per cycle: ~1  
Branch-Misses: ~1.28% of all branches  
L1-dcache-load-misses: ~1.98% of all L1-dcache accesses  
LLC-load-misses: ~0.09% of all LLC-dcache accesses  
dTLB-load-misses: ~0.08% of all dTLB cache accesses  
iTLB-load-misses: ~52.34% of all iTLB cache accesses  
Phys updates per second: ~365 on average  

## Important disclaimers!
I am aware of the many flaws of the project, like massive amounts of commented out code, no clear adherence to ANY style guide or other so-called 'best practices' and significant amounts of duplicated code. Please be constructive or at least make the jokes funny!  
This is my first project in C++, so naturally most of this has been a learning experience and I am sure there are many places where the standard library could have made this a lot easier for me. Please tell me where and how, if you have the time!  
The absence of a build system is intentional! CMake has a pretty sharp learning curve in my experience and I am still not over the initial 'hump'. Therefore, I chose to just get started and build the project manually, hence the bash script in the repo.  
Do note that the compilation script will have varying success depending on the distribution you use. That compilation script was written on fedora 42 KDE, but it requires some tweaks for linux mint 22.3.  