
#include <SDL3/SDL.h>
#include <iostream>
#include <fstream>
#include <string>
#include <thread>
#include <array>
#include <future>
#include <chrono>
//#include "structs.hpp"
#include "Application.hpp"
//#include "particles.hpp"
#include <algorithm>
#include "threading.hpp"
#include "lines.hpp"


static constexpr int num_ts = 3;

static std::array<float, num_ts> initTs() {
	std::array<float, num_ts> temp{};
	float scalar = 1 / (float)num_ts;
	for (int i = 1; i <= num_ts; i++) {
		/*if (i == 1) {
			continue;
		}*/
		temp[i - 1] = scalar * i;
	}
	return temp;
}

int main(int argc, char* argv[]) {

	std::chrono::milliseconds timespan(1000);

	std::chrono::milliseconds frametime(2);

	static float mouseX = 0.0f;
	static float mouseY = 0.0f;
	static SDL_MouseButtonFlags mouseButtons;

	static PositionVector mouseWorld{};
	static PositionVector& mouseWorldRef = mouseWorld;

	static bool repelParticles = false;
	static bool attractParticles = false;

	static int windowWidth = 1300;
	static int windowHeight = 1300;

	// Declare some values

	//static Uint64 currentTick = 0;

	static Uint64 lastFpsTime = 0;

	//static Uint64 lastUpdateTime = 0;

	static Application app {};

	static Application& app_ref = app;

	//static int n = sizeof(app.vertexCount) / sizeof(app.vertexCount);

	static Threading threads = Threading(app_ref, &mouseWorld, &repelParticles, &attractParticles);

	static Threading& threads_ref = threads;

	static auto ts = initTs();

	static void* const data[6] = {
		(void* const)app.verticesX,
		(void* const)app.verticesY,
		(void* const)app.verticesZ,
		(void* const)app.velocitiesX,
		(void* const)app.velocitiesY,
		(void* const)app.velocitiesZ
	};
	static SDL_GPUBuffer* const gpuBuffers[6] = {
		app.gpuVertexXBuf,
		app.gpuVertexYBuf,
		app.gpuVertexZBuf,
		app.gpuVelocityXBuf,
		app.gpuVelocityYBuf,
		app.gpuVelocityZBuf
	};
	static SDL_GPUTransferBuffer* const gpuUploadBuffers[6] = {
		app.vertexXUpload,
		app.vertexYUpload,
		app.vertexZUpload,
		app.velocityXUpload,
		app.velocityYUpload,
		app.velocityZUpload
	};

	static bool cycle[6] = { false, false, false, false, false, false };

	//static bool cycle[6] = { true, true, true, true, true, true };

	static Uint32 offsets[6] = { 0, 0, 0, 0, 0, 0 };

	static Uint32 dataSizes[6] = {
		sizeof(float) * app.vertexCount, 
		sizeof(float) * app.vertexCount, 
		sizeof(float) * app.vertexCount, 
		sizeof(float) * app.vertexCount, 
		sizeof(float) * app.vertexCount,
		sizeof(float) * app.vertexCount 
	};

	static void* mappedUploadBuffers[6];
	
	app.mapUploadBuffers(gpuUploadBuffers, cycle, 6, mappedUploadBuffers);

	static SDL_GPUTransferBufferLocation source[6];
	static SDL_GPUBufferRegion destination[6];
	
	for (int i = 0; i < 6; i++) {
		source[i].transfer_buffer = gpuUploadBuffers[i];
		source[i].offset = offsets[i];

		destination[i].buffer = gpuBuffers[i];
		destination[i].offset = offsets[i];
		destination[i].size = dataSizes[i];
	}
	
	static float* startPosX = nullptr;
	static float* startPosY = nullptr;
	static float* startPosZ = nullptr;

	static float* midPosX = nullptr;
	static float* midPosY = nullptr;
	static float* midPosZ = nullptr;

	static float* endPosX = nullptr;
	static float* endPosY = nullptr;
	static float* endPosZ = nullptr;

	static float* startVeloX = nullptr;
	static float* startVeloY = nullptr;
	static float* startVeloZ = nullptr;

	static float* endVeloX = nullptr;
	static float* endVeloY = nullptr;
	static float* endVeloZ = nullptr;

	if (app.bezier) {
		startPosX = new float[app.vertexCount] {};
		startPosY = new float[app.vertexCount] {};
		startPosZ = new float[app.vertexCount] {};

		midPosX = new float[app.vertexCount] {};
		midPosY = new float[app.vertexCount] {};
		midPosZ = new float[app.vertexCount] {};

		endPosX = new float[app.vertexCount] {};
		endPosY = new float[app.vertexCount] {};
		endPosZ = new float[app.vertexCount] {};

		startVeloX = new float[app.vertexCount] {};
		startVeloY = new float[app.vertexCount] {};
		startVeloZ = new float[app.vertexCount] {};

		endVeloX = new float[app.vertexCount] {};
		endVeloY = new float[app.vertexCount] {};
		endVeloZ = new float[app.vertexCount] {};
	}

	static void (*updateParticles)();

	// Precompute variant selection
	if (!app.gpu_compute) {
		// Run all the particle physics
		if (app.multithread && app.SIMD) {
			updateParticles = []() {
				multiThreadedParticleComputeSIMD(
					&app,
					threads.workingFloatArrays,
					[]() {threads.controllerDone.arrive_and_wait();}
				);
			};
		}
		if (app.multithread && !app.SIMD) {
			updateParticles = []() {
				multiThreadedParticleCompute(
					&app,
					mouseWorld,
					repelParticles,
					attractParticles
				);
			};
		}
		if (!app.multithread && app.SIMD) {
			updateParticles = []() {
				singleThreadedParticleComputeSIMD(
					&app,
					mouseWorld,
					repelParticles,
					attractParticles
				);
			};
		}
		if (!app.multithread && !app.SIMD) {
			updateParticles = []() {
				singleThreadedParticleCompute(
					&app,
					mouseWorld,
					repelParticles,
					attractParticles
				);
			};
		}
	}

	static void (*simStep)();

	// Bezier selection
	if (app.bezier) {
		simStep = []() {
			for (int k = 0; k < app.vertexCount; k++) {
				startPosX[k] = app.verticesX[k];
				startPosY[k] = app.verticesY[k];
				startPosZ[k] = app.verticesZ[k];

				startVeloX[k] = app.velocitiesX[k];
				startVeloY[k] = app.velocitiesY[k];
				startVeloZ[k] = app.velocitiesZ[k];
			}

			updateParticles();

			for (int k = 0; k < app.vertexCount; k++) {
				endPosX[k] = app.verticesX[k];
				endPosY[k] = app.verticesY[k];
				endPosZ[k] = app.verticesZ[k];

				endVeloX[k] = app.velocitiesX[k];
				endVeloY[k] = app.velocitiesY[k];
				endVeloZ[k] = app.velocitiesZ[k];
			}
			for (int j = 0; j < app.vertexCount; j++) {
				float s = computeIntersectionScalar(
					startPosX[j], startPosY[j], startPosZ[j],
					endPosX[j], endPosY[j], endPosZ[j],
					startVeloX[j], startVeloY[j], startVeloZ[j],
					endVeloX[j], endVeloY[j], endVeloZ[j]
				);

				midPosX[j] = startPosX[j] + startVeloX[j] * s;
				midPosY[j] = startPosY[j] + startVeloY[j] * s;
				midPosZ[j] = startPosZ[j] + startVeloZ[j] * s;
			}
		};
	}
	else {
		simStep = []() {
			/*SDL_GPUFence* fence = app.dataupload(data, gpuBuffers, gpuUploadBuffers, offsets, cycle, 6, dataSizes);
			SDL_WaitForGPUFences(app.GPUDevice, true, &fence, 1);
			SDL_ReleaseGPUFence(app.GPUDevice, fence);*/

			updateParticles();

			//app.dataupload(data, gpuBuffers, gpuUploadBuffers, mappedUploadBuffers, offsets, cycle, 6, dataSizes);

			//app.dataupload(data, mappedUploadBuffers, source, destination, cycle, 6, dataSizes);

			//auto a2 = std::async(std::launch::async, &Application::render, &app);
		};
	}
	
	static void (*rendering)();

	if (app.bezier) {
		rendering = []() {
			for (float t : ts) {
				for (int i = 0; i < app.vertexCount; i++) {
					app.verticesX[i] = bezierFormula(startPosX[i], midPosX[i], endPosX[i], t);
					app.verticesY[i] = bezierFormula(startPosY[i], midPosY[i], endPosY[i], t);
					app.verticesZ[i] = bezierFormula(startPosZ[i], midPosZ[i], endPosZ[i], t);
				}

				app.render();
			}
		};
	}
	else {
		rendering = []() {
			app.render();
		};
	}

	// Not yet implemented
	// static constexpr int dimensions = 3;

	// Arrays for particle computation optimization
	// Storing hashes and their associated index

	app.run = true;
	
	static SDL_Event event;

	static std::string title;

	auto a1 = std::async(std::launch::async, [timespan]() {
		while (app.run) {
			std::this_thread::sleep_for(timespan);
			title = "App - FPS = " + std::to_string(app.fps) + ", Phys Updates/s = " + std::to_string(app.ticks);
			app.fps = 0;
			app.ticks = 0;
		}
		});

	auto a2 = std::async(std::launch::async, [frametime]() {
		while (app.run) {
			//std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
			simStep();
			app.ticks++;
			//rendering();
			//app.fps++;
			//std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
			//std::this_thread::sleep_for(frametime - (t2 - t1));
		}
	});

	auto a3 = std::async(std::launch::async, [frametime]() {
		while (app.run) {
			std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
			rendering();
			app.fps++;
			std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
			std::this_thread::sleep_for(frametime - (t2 - t1));
		}
	});

	auto a4 = std::async(std::launch::async, [frametime]() {
		while (app.run) {
			std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
			app.dataupload(data, mappedUploadBuffers, source, destination, cycle, 6, dataSizes);
			std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
			std::this_thread::sleep_for(frametime - (t2 - t1));
		}
	});

	while (app.run) {
		//auto a1 = std::async(std::launch::async, &Application::dataupload, &app, data, mappedUploadBuffers, source, destination, cycle, 6, dataSizes);
		//app.dataupload(data, mappedUploadBuffers, source, destination, cycle, 6, dataSizes);
		
		while (SDL_PollEvent(&event)) {
			if (event.type == SDL_EVENT_QUIT) {
				app.run = false;
				threads.stop_.store(true);
				threads.controllerDone.arrive_and_drop();
				goto app_termination;
			}
			if (event.type == SDL_EVENT_KEY_DOWN) {

			}
			if (event.type == SDL_EVENT_MOUSE_MOTION) {
				mouseButtons = SDL_GetMouseState(&mouseX, &mouseY);
				mouseWorld.x = ((mouseX - windowWidth / 2.0f) / windowWidth) * 2.0f;
				mouseWorld.y = ((mouseY - windowHeight / 2.0f) / windowHeight) * -2.0f;
				mouseWorld.z = 0.0f;
				continue;
			}
			if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
				mouseButtons = SDL_GetMouseState(&mouseX, &mouseY);
				repelParticles = (mouseButtons & SDL_BUTTON_LMASK) != 0;
				attractParticles = (mouseButtons & SDL_BUTTON_RMASK) != 0;
				continue;
			}
			if (event.type == SDL_EVENT_MOUSE_BUTTON_UP) {
				mouseButtons = SDL_GetMouseState(&mouseX, &mouseY);
				repelParticles = false;
				attractParticles = false;
				continue;
			}
			if (event.type == SDL_EVENT_WINDOW_RESIZED) {
				SDL_GetWindowSize(app.mWindow, &windowWidth, &windowHeight);
				app.windowHeight = windowHeight;
				app.windowWidth = windowWidth;
				continue;
			}
		}
		
		//app.render();

		//std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
		//app.dataupload(data, mappedUploadBuffers, source, destination, cycle, 6, dataSizes);
		//
		//app.render();
		//app.fps++;
		//std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
		//std::this_thread::sleep_for(frametime - (t2 - t1));


		SDL_SetWindowTitle(app.mWindow, title.c_str());
	}

	app_termination:
	if (app.bezier) {
		delete[] startPosX;
		delete[] startPosY;
		delete[] startPosZ;

		delete[] midPosX;
		delete[] midPosY;
		delete[] midPosZ;

		delete[] endPosX;
		delete[] endPosY;
		delete[] endPosZ;

		delete[] startVeloX;
		delete[] startVeloY;
		delete[] startVeloZ;

		delete[] endVeloX;
		delete[] endVeloY;
		delete[] endVeloZ;
	}
	//threads.~Threading();
	//app.~Application();
	return 0;
}
