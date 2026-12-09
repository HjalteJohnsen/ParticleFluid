#pragma once

#ifndef APPLICATION_H

#define APPLICATION_H

#include <SDL3/SDL.h>
#include <cmath>
//#include <thread>
#include <iostream>
//#include <string>
#include <atomic>
//#include <new>
#include "structs.hpp"
//#include "threading.h"
#include "multithread.hpp"
#include "multithreadNew.hpp"


struct Application {
	bool run = false;

	static constexpr int alignFactor = 32;
	static constexpr bool gpu_compute = false;
	static constexpr bool SIMD = true;
	static constexpr int SIMDFactor = 8;
	//static constexpr bool debug = false;
	static constexpr bool multithread = false;
	static constexpr bool bezier = false;

	int windowWidth = 1300;
	int windowHeight = 1300;

	// Not yet implemented
	static constexpr bool windtunnel = false;
	static constexpr float windtunnel_speed = 0.003f;

	const char* basepath = SDL_GetBasePath();

	long ticks = 0;
	Uint32 fps = 0;


	



	// Simulation settings
	static constexpr Uint32 particleCount = 10000;
	
	// Influence radius is directly related to the inverse of this value
	static constexpr Uint64 gridDivisor = 30;
	
	VelocityVector gravity = { 0.0000000f, -0.000000f, 0.0f };
	static constexpr float pressureMultiplierFactor = 0.000005f;

	// Not yet implemented
	static constexpr float nearPressureMultiplierFactor = 0.00005f;
	
	static constexpr float viscosityForceFactor = 1.1f;
	static constexpr float interactionRadiusFactor = 0.12f;
	static constexpr float interactionStrengthFactor = 20.00f;
	static constexpr float collisionLossFactor = 0.1f;
	static constexpr float epsilon = 0.1f;
	static constexpr float deltaTime = 300.0f;
	static constexpr float predictionFactor = 0.3f;

	// Target density parameters
	// Some factor times the density of an isolated particle
	// Using "densitySmoothing" function
	static constexpr float distance = 0.0f;
	static constexpr float localParticleCount = 1.0f;



	


	static constexpr float pi = 3.141592653589793f;
	static constexpr float influenceRadius = 2.0f / static_cast<float>(gridDivisor);
	static constexpr float scale = 12.0f / (pi * influenceRadius * influenceRadius * influenceRadius * influenceRadius);
	static constexpr float densityVolume = (pi * influenceRadius * influenceRadius * influenceRadius * influenceRadius) / 6.0f;
	static constexpr float viscosityVolume = (pi * influenceRadius * influenceRadius * influenceRadius * influenceRadius * influenceRadius * influenceRadius * influenceRadius * influenceRadius) / 4.0f;

	float aspect_ratio = static_cast<float>(windowWidth) / static_cast<float>(windowHeight);
	const float pressureMultiplier = pressureMultiplierFactor / (gridDivisor * gridDivisor);
	const float nearPressureMultiplier = nearPressureMultiplierFactor / (gridDivisor * gridDivisor);
	const float viscosityForce = viscosityForceFactor * pressureMultiplier * gridDivisor * gridDivisor;
	const float interactionRadius = interactionRadiusFactor * influenceRadius * gridDivisor;
	const float interactionStrength = interactionStrengthFactor * pressureMultiplier * (gridDivisor * gridDivisor);
	const float targetDensity = localParticleCount * ((influenceRadius - distance) * (influenceRadius - distance) / densityVolume);
	static constexpr int64_t gridDivisorSquare = gridDivisor * gridDivisor;
	static constexpr int64_t cellCount = gridDivisor * gridDivisor * gridDivisor;

	const __m256 influenceRadiusVec = _mm256_set1_ps(influenceRadius);
	const __m256 scaleVec = _mm256_set1_ps(scale);
	const __m256 scaleSqVec = _mm256_set1_ps(scale * scale);
	const __m256 scale_x_RadiusVec = _mm256_set1_ps(influenceRadius * scale);
	const __m256 influenceRadiusSqVec = _mm256_set1_ps(influenceRadius * influenceRadius);
	const __m256 densityVolumeVec = _mm256_set1_ps(densityVolume);
	const __m256 densityVolumeSqVec = _mm256_set1_ps(densityVolume * densityVolume);
	const __m256 rcpDensityVolumeSqVec = _mm256_rcp_ps(densityVolumeSqVec);
	const __m256 viscosityVolumeVec = _mm256_set1_ps(viscosityVolume);
	const __m256 viscosityVolumeSqVec = _mm256_set1_ps(viscosityVolume * viscosityVolume);
	const __m256 gridDivisorVec = _mm256_set1_ps(gridDivisor);
	const __m256 gridDivisorSqVec = _mm256_set1_ps(gridDivisorSquare);

	const __m256 deltaTimeVec = _mm256_set1_ps(deltaTime);
	const __m256 zeros = _mm256_setzero_ps();
	const __m256 masses = _mm256_set1_ps(1.0f);
	const __m256 twos = _mm256_set1_ps(2.0f);
	const __m256 epsilonVec = _mm256_set1_ps(epsilon);
	const __m256 dirbase = _mm256_set1_ps(0.0000001f);

	static constexpr float stepSize = (2.0f / gridDivisor);
	alignas (32) float Xoffsets[32]{ 0.0f };
	alignas (32) float Yoffsets[32]{ 0.0f };
	alignas (32) float Zoffsets[32]{ 0.0f };

	alignas (32) int XCellOffsets[32]{ 0 };
	alignas (32) int YCellOffsets[32]{ 0 };
	alignas (32) int ZCellOffsets[32]{ 0 };

	int32_t thread_divisor = 10;
	//int32_t thread_divisor = static_cast<int32_t>((std::thread::hardware_concurrency() * 3) / 4);
	//ThreadPoolNEW pool2;
	ThreadPoolNEW pool2 = ThreadPoolNEW(thread_divisor);
	ThreadPool pool;
	//Threading threads;

	int particles_per_thread = (particleCount - (particleCount % thread_divisor)) / thread_divisor;
	int cells_per_thread = (particleCount - (cellCount % thread_divisor)) / thread_divisor;

	int* cellStart = new int[thread_divisor] {-1};
	int* cellEnd = new int[thread_divisor] {-1};
	int* i_start = new int[thread_divisor] {-1};
	int* i_end = new int[thread_divisor] {-1};

	// Vertex info non_SIMD
	PositionVector* vertices = new PositionVector[particleCount]{};
	PositionVector* predVertices = new PositionVector[particleCount]{};
	PositionVector* startVertices = new PositionVector[particleCount]{};
	VelocityVector* velocities = new VelocityVector[particleCount]{};
	Properties* properties = new Properties[particleCount]{};
	HashEntry* hashes = new HashEntry[particleCount]{};
	HashEntry* sortedHashes = new HashEntry[particleCount]{};
	int* startIdxs = new int[3 * cellCount] {-1};
	int* endIdxs = new int[3 * cellCount] {-1};

	//std::atomic<int> x{ 0 };

	// SIMD meta info
	const __m256i SIMDindices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
	const int simdCount = particleCount / SIMDFactor;
	const int simdRemainder = particleCount % SIMDFactor;
	const int simdSum = (simdRemainder > 0) ? simdCount + 1 : simdCount;

	//int* thread_id_map = new int[vertexCount];


	// Primitive vertex info SIMD
	// Positions
	float* verticesX = new float[particleCount] {-1.0f};
	float* verticesY = new float[particleCount] {-1.0f};
	float* verticesZ = new float[particleCount] {-1.0f};

	float* sortedVerticesX = new float[particleCount] {-1.0f};
	float* sortedVerticesY = new float[particleCount] {-1.0f};
	float* sortedVerticesZ = new float[particleCount] {-1.0f};

	// Predicted Positions
	float* predVerticesX = new float[particleCount] {-1.0f};
	float* predVerticesY = new float[particleCount] {-1.0f};
	float* predVerticesZ = new float[particleCount] {-1.0f};

	// Sorted Predicted Positions
	float* sortedPredVerticesX = new float[particleCount] {-1.0f};
	float* sortedPredVerticesY = new float[particleCount] {-1.0f};
	float* sortedPredVerticesZ = new float[particleCount] {-1.0f};

	// Start Positions
	float* startVerticesX = new float[particleCount] {-1.0f};
	float* startVerticesY = new float[particleCount] {-1.0f};
	float* startVerticesZ = new float[particleCount] {-1.0f};

	// Cell Coordinates
	int* cellCoordX = new int[particleCount] {-1};
	int* cellCoordY = new int[particleCount] {-1};
	int* cellCoordZ = new int[particleCount] {-1};

	// Sorted Cell Coordinates
	int* sortedCellCoordX = new int[particleCount] {-1};
	int* sortedCellCoordY = new int[particleCount] {-1};
	int* sortedCellCoordZ = new int[particleCount] {-1};

	// Velocities
	float* velocitiesX = new float[particleCount] {-1.0f};
	float* velocitiesY = new float[particleCount] {-1.0f};
	float* velocitiesZ = new float[particleCount] {-1.0f};

	float* sortedVelocitiesX = new float[particleCount] {-1.0f};
	float* sortedVelocitiesY = new float[particleCount] {-1.0f};
	float* sortedVelocitiesZ = new float[particleCount] {-1.0f};

	// Properties
	float* vertexDensities = new float[particleCount] {-1.0f};
	float* vertexPressures = new float[particleCount] {-1.0f};
	float* vertexMasses = new float[particleCount] {-1.0f};

	// Sorted Pressure X,Y,Z components
	float* sortedPressureX = new float[particleCount] {-1.0f};
	float* sortedPressureY = new float[particleCount] {-1.0f};
	float* sortedPressureZ = new float[particleCount] {-1.0f};

	// Sorted Viscosity X,Y,Z components
	float* sortedViscosityX = new float[particleCount] {-1.0f};
	float* sortedViscosityY = new float[particleCount] {-1.0f};
	float* sortedViscosityZ = new float[particleCount] {-1.0f};

	// Sorted Properties
	float* sortedVertexDensities = new float[particleCount] {-1.0f};
	float* sortedVertexPressures = new float[particleCount] {-1.0f};

	// Hashes
	int* hashValues = new int[particleCount] {-1};
	int* hashIndices = new int[particleCount] {-1};

	int* sortedHashValues = new int[particleCount] {-1};
	int* sortedHashIndices = new int[particleCount] {-1};

	NeighborhoodSearch* cellData = new NeighborhoodSearch[particleCount]{};
	int* indices = new int[particleCount] {-1};

	static constexpr Uint32 vertexSize = particleCount * sizeof(PositionVector);
	static constexpr Uint32 velocitySize = particleCount * sizeof(VelocityVector);

	float* densities = new float[particleCount] {-1.0f};
	VelocityVector* pressureForces = new VelocityVector[particleCount] {};
	VelocityVector* viscosityForces = new VelocityVector[particleCount] {};


	// Render stuff
	SDL_Window* mWindow = nullptr;

	SDL_GPUDevice* GPUDevice = nullptr;

	SDL_GPUBuffer* gpuVertexXBuf = nullptr;
	SDL_GPUBuffer* gpuVertexYBuf = nullptr;
	SDL_GPUBuffer* gpuVertexZBuf = nullptr;

	SDL_GPUBuffer* gpuVelocityXBuf = nullptr;
	SDL_GPUBuffer* gpuVelocityYBuf = nullptr;
	SDL_GPUBuffer* gpuVelocityZBuf = nullptr;

	SDL_GPUTransferBuffer* vertexXUpload = nullptr;
	SDL_GPUTransferBuffer* vertexYUpload = nullptr;
	SDL_GPUTransferBuffer* vertexZUpload = nullptr;

	SDL_GPUTransferBuffer* velocityXUpload = nullptr;
	SDL_GPUTransferBuffer* velocityYUpload = nullptr;
	SDL_GPUTransferBuffer* velocityZUpload = nullptr;

	SDL_GPUShader* vertexShader = nullptr;
	SDL_GPUShader* fragmentShader = nullptr;

	SDL_GPUGraphicsPipeline* renderPipeline = nullptr;

	float randZeroToOne() {
		return (static_cast<float>(rand()) / static_cast<float>(RAND_MAX))*2 - 1;
	}

	Application() {

		SDL_Log("Initializing application");
		if (!SDL_Init(SDL_INIT_VIDEO)) {
			SDL_Log("SDL initialization failed: %s", SDL_GetError());
		}

		SDL_ClearError();
		mWindow = SDL_CreateWindow("Application", windowWidth, windowHeight, (SDL_WINDOW_RESIZABLE));
		if (mWindow == nullptr) {
			SDL_Log("Window failed to initialize: %s", SDL_GetError());
		}

		GPUDevice = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, false, "vulkan");
		if (GPUDevice == nullptr) {
			SDL_Log("GPU device failed to initialize: %s", SDL_GetError());
		}

		SDL_Log("Device created on Thread ID: %" SDL_PRIu64, SDL_GetCurrentThreadID());
		SDL_Log("GPUDevice ptr: %p", GPUDevice);
		//SDL_DestroyProperties(props);

		SDL_ClearError();
		if (!SDL_ClaimWindowForGPUDevice(GPUDevice, mWindow)) {
			SDL_Log("GPU window claim process failed: %s", SDL_GetError());
		}
		
		float* data[6] = {verticesX, verticesY, verticesZ, velocitiesX, velocitiesY, velocitiesZ };
		SDL_GPUBuffer** gpuBuffers[6] = { &gpuVertexXBuf, &gpuVertexYBuf, &gpuVertexZBuf, &gpuVelocityXBuf, &gpuVelocityYBuf, &gpuVelocityZBuf };
		SDL_GPUTransferBuffer** gpuUploadBuffers[6] = { &vertexXUpload, &vertexYUpload, &vertexZUpload, &velocityXUpload, &velocityYUpload, &velocityZUpload };
		bool cycle[6] = { true, true, true, true, true, true };
		Uint32 offsets[6] = { 0, 0, 0, 0, 0, 0 };
		Uint32 dataSizes[6] = { sizeof(float) * particleCount, sizeof(float) * particleCount, sizeof(float) * particleCount, sizeof(float) * particleCount, sizeof(float) * particleCount, sizeof(float) * particleCount };
		const char* names[6] = {"X", "Y", "Z", "vX", "vY", "vZ"};
		SDL_GPUTransferBufferUsage usages[6] = { SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD };

		prepareGPUBuffers(gpuBuffers, &dataSizes[0], 6, &names[0]);
		prepareUploadBuffers(gpuUploadBuffers, &dataSizes[0], 6, &usages[0]);

		vertexShader = vertex_shader();
		fragmentShader = vertex_fragment_shader();
		renderPipeline = createRenderPipeline();
		
		for (int i = 0; i < particleCount; i++) {
			float x = randZeroToOne();
			float y = randZeroToOne();
			float z = 0; //randZeroToOne();

			PositionVector vertex;
			vertex.x = x;
			vertex.y = y;
			vertex.z = z;

			vertices[i] = vertex;

			// Save start positions
			startVertices[i] = vertices[i];
			hashes[i].hash = 0;
			hashes[i].index = i;

			// SIMD initializations. (Third dimension not yet implemented.)
			verticesX[i] = x;
			verticesY[i] = y;
			verticesZ[i] = z;

			startVerticesX[i] = x;
			startVerticesY[i] = y;
			startVerticesZ[i] = z;

			hashValues[i] = 0;
			hashIndices[i] = i;
		}

		// Multithreading load balancing across threads
			int remainingParticles = (particleCount - (particles_per_thread * thread_divisor));
			int remainingCells = (cellCount - (cells_per_thread * thread_divisor));
			for (int i = 0; i < thread_divisor; i++) {
				i_start[i] = i * particles_per_thread;
				i_end[i] = (i + 1) * particles_per_thread - 1;
				cellStart[i] = i * (cellCount / thread_divisor);
				cellEnd[i] = (i + 1) * (cellCount / thread_divisor) - 1;
			}
			int temp1 = (remainingParticles - (remainingParticles % thread_divisor)) / thread_divisor;
			int temp2 = (remainingCells - (remainingCells % thread_divisor)) / thread_divisor;
			for (int i = 0; i < thread_divisor; i++) {
				i_start[i] += i * temp1;
				i_end[i] += (i + 1) * temp1;
				cellStart[i] += i * temp2;
				cellEnd[i] += (i + 1) * temp2;
				if (i == thread_divisor - 1) {
					i_end[i] += (remainingParticles - (temp1 * thread_divisor));
					cellEnd[i] += (remainingCells - (temp2 * thread_divisor));
				}
			}
			
			i_start[0] = 0;
			cellStart[0] = 0;
			
			//for (int i = 0; i < thread_divisor; i++) {
			//	thread_id_map[i_start[i]] = i;
			//}

			// Validation Loop
			for (int i = 0; i < thread_divisor; i++) {
				if (thread_divisor == 1) {
					i_end[0] = particleCount - 1;
					break;
				}

				if (i == 0) {

				}

				if (i > 0 && i < thread_divisor - 1) {
					if (i_end[i] != i_start[i + 1] - 1) {
						std::cout << "i_start[" << i << "]: " << i_start[i] << " i_end[" << i << "]: " << i_end[i] << "\n";
						exit(1);
					}
					if (cellEnd[i] != cellStart[i + 1] - 1) {
						std::cout << "cellStart[" << i << "]: " << cellStart[i] << " cellEnd[" << i << "]: " << cellEnd[i] << "\n";
						exit(1);
					}
				}

				if (i == thread_divisor - 1) {
					i_end[i] = particleCount;
					cellEnd[i] = cellCount;
					break;
				}

				//if (i_end[i - 1] != i_start[i] - 1) {
				//	std::cout << "i_start[" << i << "]: " << i_start[i] << " i_end[" << i << "]: " << i_end[i] << "\n";
				//	exit(1);
				//}

				//if (cellEnd[i - 1] != cellStart[i] - 1) {
				//	std::cout << "cellStart[" << i << "]: " << cellStart[i] << " cellEnd[" << i << "]: " << cellEnd[i] << "\n";
				//	exit(1);
				//}
			}

		// Neighborhood search
		for (int dz = -1; dz <= 1; dz++) {
			float Zstep = (dz * stepSize);

			for (int dy = -1; dy <= 1; dy++) {
				float Ystep = (dy * stepSize);

				for (int dx = -1; dx <= 1; dx++) {
					float Xstep = (dx * stepSize);

					int neighborIdx = (dx + 1) + (dy + 1) * 3 + (dz + 1) * 9;

					Xoffsets[neighborIdx] = Xstep;
					Yoffsets[neighborIdx] = Ystep;
					Zoffsets[neighborIdx] = Zstep;

					XCellOffsets[neighborIdx] = dx;
					YCellOffsets[neighborIdx] = dy;
					ZCellOffsets[neighborIdx] = dz;
				}
			}
		}
	};
	//Application(const Application&) = delete;
	//Application(const Application&) {
	//	// Body of copy constructor
	//	delete;
	//}

	~Application() {
		delete[] vertices;
		delete[] predVertices;
		delete[] startVertices;
		delete[] velocities;
		delete[] properties;
		delete[] hashes;

		delete[] densities;
		delete[] pressureForces;
		delete[] viscosityForces;
		delete[] startIdxs;


		// Vertex info SIMD
		// Positions
		delete[] verticesX;
		delete[] verticesY;
		delete[] verticesZ;

		// Predicted Positions
		delete[] predVerticesX;
		delete[] predVerticesY;
		delete[] predVerticesZ;

		// Start Positions
		delete[] startVerticesX;
		delete[] startVerticesY;
		delete[] startVerticesZ;

		// Velocities
		delete[] velocitiesX;
		delete[] velocitiesY;
		delete[] velocitiesZ;

		// Properties
		delete[] vertexDensities;
		delete[] vertexPressures;
		delete[] vertexMasses;

		// Hashes
		delete[] hashValues;
		delete[] hashIndices;

		delete[] cellData;

		delete[] sortedPredVerticesX;
		delete[] sortedPredVerticesY;
		delete[] sortedPredVerticesZ;

		delete[] sortedPressureX;
		delete[] sortedPressureY;
		delete[] sortedPressureZ;
		
		delete[] sortedViscosityX;
		delete[] sortedViscosityY;
		delete[] sortedViscosityZ;

		delete[] sortedVertexDensities;
		delete[] sortedVertexPressures;

		delete[] cellStart;
		delete[] cellEnd;
		delete[] i_start;
		delete[] i_end;

		delete[] indices;

		//for (int i = 0; i < thread_divisor; i++) {
		//	delete[] workingIntArrays[i];
		//	delete[] workingFloatArrays[i];
		//}

		//delete[] workingIntArrays;
		//delete[] workingFloatArrays;
		//delete[] thread_id_map;

		SDL_WaitForGPUIdle(GPUDevice);

		SDL_ReleaseGPUBuffer(GPUDevice, gpuVertexXBuf);
		SDL_ReleaseGPUBuffer(GPUDevice, gpuVertexYBuf);
		SDL_ReleaseGPUBuffer(GPUDevice, gpuVertexZBuf);

		SDL_ReleaseGPUBuffer(GPUDevice, gpuVelocityXBuf);
		SDL_ReleaseGPUBuffer(GPUDevice, gpuVelocityYBuf);
		SDL_ReleaseGPUBuffer(GPUDevice, gpuVelocityZBuf);
		
		SDL_ReleaseGPUTransferBuffer(GPUDevice, vertexXUpload);
		SDL_ReleaseGPUTransferBuffer(GPUDevice, vertexYUpload);
		SDL_ReleaseGPUTransferBuffer(GPUDevice, vertexZUpload);

		SDL_ReleaseGPUTransferBuffer(GPUDevice, velocityXUpload);
		SDL_ReleaseGPUTransferBuffer(GPUDevice, velocityYUpload);
		SDL_ReleaseGPUTransferBuffer(GPUDevice, velocityZUpload);

		SDL_ReleaseGPUGraphicsPipeline(GPUDevice, renderPipeline);
		
		SDL_ReleaseGPUShader(GPUDevice, vertexShader);
		SDL_ReleaseGPUShader(GPUDevice, fragmentShader);

		SDL_WaitForGPUIdle(GPUDevice);

		SDL_ReleaseWindowFromGPUDevice(GPUDevice, mWindow);

		SDL_DestroyGPUDevice(GPUDevice);
		SDL_DestroyWindow(mWindow);
		SDL_Quit();
	};

	void mapUploadBuffers(
		SDL_GPUTransferBuffer* const* gpuUploadBuffers,
		bool* cycleFlags,
		size_t arrayCount,
		void** mappedBuffers

	) {
		for (int i = 0; i < arrayCount; i++) {
			mappedBuffers[i] = SDL_MapGPUTransferBuffer(GPUDevice, gpuUploadBuffers[i], cycleFlags[i]);
		}
	}

	SDL_GPUFence* dataupload(
		void* const* data,
		void** mappedBuffers,
		SDL_GPUTransferBufferLocation* sources,
		SDL_GPUBufferRegion* destinations,
		bool* cycleFlags,
		size_t arrayCount,
		Uint32* dataSizes
	) {
		SDL_ClearError();
		SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
		if (cmd == nullptr) {
			SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
		}

		SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);

		for (int i = 0; i < arrayCount; i++) {
			SDL_memcpy(mappedBuffers[i], data[i], dataSizes[i]);

			SDL_UploadToGPUBuffer(copy, &sources[i], &destinations[i], cycleFlags[i]);
		}

		SDL_EndGPUCopyPass(copy);
		SDL_SubmitGPUCommandBuffer(cmd);
		return nullptr;
	}

	SDL_GPUShader* vertex_shader() {
		size_t codeSize = 0;
		void* shader_data = SDL_LoadFile((std::string(basepath) + "vert_improved.spv").c_str(),
			&codeSize
		);
		if (shader_data == nullptr) {
			SDL_Log("Vertex shader bytecode loading failed: %s", SDL_GetError());
			return nullptr;
		}
		SDL_GPUShaderCreateInfo info = {};
		info.code_size = codeSize;
		info.code = static_cast<Uint8*>(shader_data);
		info.entrypoint = "main";
		info.format = SDL_GPU_SHADERFORMAT_SPIRV;
		info.stage = SDL_GPU_SHADERSTAGE_VERTEX;
		info.num_samplers = 0;
		info.num_storage_buffers = 0;
		info.num_storage_textures = 0;
		info.num_uniform_buffers = 0;
		info.props = 0;
		SDL_GPUShader* shader = SDL_CreateGPUShader(GPUDevice, &info);
		//SDL_Log("shader = %p", shader);
		SDL_free(shader_data);

		if (shader == nullptr) {
			SDL_Log("Vertex shader creation failed: %s", SDL_GetError());
		}

		return shader;
	}

	SDL_GPUShader* vertex_fragment_shader() {
		size_t codeSize = 0;
		void* shader_data = SDL_LoadFile((std::string(basepath) + "vert_frag_improved.spv").c_str(),
			&codeSize
		);
		if (shader_data == nullptr) {
			SDL_Log("Vertex fragment shader bytecode loading failed: %s", SDL_GetError());
			return nullptr;
		}
		SDL_GPUShaderCreateInfo info = {};
		info.code_size = codeSize;
		info.code = (Uint8*)shader_data;
		info.entrypoint = "main";
		info.format = SDL_GPU_SHADERFORMAT_SPIRV;
		info.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
		info.num_samplers = 0;
		info.num_storage_buffers = 0;
		info.num_storage_textures = 0;
		info.num_uniform_buffers = 0;
		info.props = 0;

		SDL_GPUShader* shader = SDL_CreateGPUShader(GPUDevice, &info);
		SDL_free(shader_data);

		if (shader == nullptr) {
			SDL_Log("Vertex fragment shader creation failed: %s", SDL_GetError());
		}

		return shader;
	}

	SDL_GPUBuffer* createGPUBuffer(Uint32 size, SDL_GPUBufferUsageFlags usage) {
		SDL_GPUBufferCreateInfo info = {};
		info.size = size;
		info.usage = usage;
		info.props = 0;

		SDL_GPUBuffer* buffer = SDL_CreateGPUBuffer(GPUDevice, &info);
		if (buffer == nullptr) {
			SDL_Log("GPU buffer creation failed: %s", SDL_GetError());
		}

		return buffer;
	}

	void prepareGPUBuffers(
		SDL_GPUBuffer*** gpuBuffers,
		Uint32* dataSizes,
		size_t arrayCount,
		const char** names
	) {
		for (int i = 0; i < arrayCount; i++) {
			SDL_ClearError();
			SDL_GPUBufferCreateInfo gpuBufInfo;
			gpuBufInfo.size = dataSizes[i];
			gpuBufInfo.usage = SDL_GPU_BUFFERUSAGE_VERTEX |
				SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ |
				SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE;
			gpuBufInfo.props = 0;
			*gpuBuffers[i] = SDL_CreateGPUBuffer(GPUDevice, &gpuBufInfo);
			if (*gpuBuffers[i] == nullptr) {
				SDL_Log("Vertex buffer creation failed: %s", SDL_GetError());
			}
			SDL_SetGPUBufferName(GPUDevice, *gpuBuffers[i], names[i]);
		}
	}

	SDL_GPUGraphicsPipeline* createRenderPipeline() {
		SDL_GPUVertexBufferDescription bufferDescs[6] = {};
		bufferDescs[0].slot = 0;
		bufferDescs[0].pitch = sizeof(float);
		bufferDescs[0].input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
		bufferDescs[0].instance_step_rate = 0;

		bufferDescs[1].slot = 1;
		bufferDescs[1].pitch = sizeof(float);
		bufferDescs[1].input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
		bufferDescs[1].instance_step_rate = 0;

		bufferDescs[2].slot = 2;
		bufferDescs[2].pitch = sizeof(float);
		bufferDescs[2].input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
		bufferDescs[2].instance_step_rate = 0;

		bufferDescs[3].slot = 3;
		bufferDescs[3].pitch = sizeof(float);
		bufferDescs[3].input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
		bufferDescs[3].instance_step_rate = 0;

		bufferDescs[4].slot = 4;
		bufferDescs[4].pitch = sizeof(float);
		bufferDescs[4].input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
		bufferDescs[4].instance_step_rate = 0;

		bufferDescs[5].slot = 5;
		bufferDescs[5].pitch = sizeof(float);
		bufferDescs[5].input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
		bufferDescs[5].instance_step_rate = 0;

		SDL_GPUVertexAttribute attributes[6] = {};
		attributes[0].location = 0;
		attributes[0].buffer_slot = 0;
		attributes[0].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT;
		attributes[0].offset = 0;

		attributes[1].location = 1;
		attributes[1].buffer_slot = 1;
		attributes[1].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT;
		attributes[1].offset = 0;

		attributes[2].location = 2;
		attributes[2].buffer_slot = 2;
		attributes[2].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT;
		attributes[2].offset = 0;

		attributes[3].location = 3;
		attributes[3].buffer_slot = 3;
		attributes[3].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT;
		attributes[3].offset = 0;

		attributes[4].location = 4;
		attributes[4].buffer_slot = 4;
		attributes[4].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT;
		attributes[4].offset = 0;

		attributes[5].location = 5;
		attributes[5].buffer_slot = 5;
		attributes[5].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT;
		attributes[5].offset = 0;

		SDL_GPUColorTargetDescription colorTargetDesc = {};
		colorTargetDesc.format = SDL_GetGPUSwapchainTextureFormat(GPUDevice, mWindow);

		SDL_GPUGraphicsPipelineCreateInfo pipelineInfo = {};
		pipelineInfo.vertex_shader = vertexShader;
		pipelineInfo.fragment_shader = fragmentShader;
		pipelineInfo.primitive_type = SDL_GPU_PRIMITIVETYPE_POINTLIST;

		pipelineInfo.vertex_input_state.vertex_buffer_descriptions = bufferDescs;
		pipelineInfo.vertex_input_state.num_vertex_buffers = 6;
		pipelineInfo.vertex_input_state.vertex_attributes = attributes;
		pipelineInfo.vertex_input_state.num_vertex_attributes = 6;

		pipelineInfo.target_info.color_target_descriptions = &colorTargetDesc;
		pipelineInfo.target_info.num_color_targets = 1;
		pipelineInfo.target_info.has_depth_stencil_target = false;

		pipelineInfo.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
		pipelineInfo.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_BACK;
		pipelineInfo.rasterizer_state.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE;

		SDL_GPUGraphicsPipeline* result =
			SDL_CreateGPUGraphicsPipeline(GPUDevice, &pipelineInfo);

		if (result == nullptr) {
			SDL_Log("Pipeline creation failed: %s", SDL_GetError());
		}

		return result;
	}

	void prepareUploadBuffers(
		SDL_GPUTransferBuffer*** gpuUploadBuffers,
		Uint32* dataSizes,
		size_t arrayCount,
		SDL_GPUTransferBufferUsage* usages
	) {
		for (int i = 0; i < arrayCount; i++) {
			SDL_ClearError();
			SDL_GPUTransferBufferCreateInfo uploadBufInfo;
			uploadBufInfo.size = dataSizes[i];
			uploadBufInfo.usage = usages[i];
			uploadBufInfo.props = 0;
			*gpuUploadBuffers[i] = SDL_CreateGPUTransferBuffer(GPUDevice, &uploadBufInfo);
			if (*gpuUploadBuffers[i] == nullptr) {
				SDL_Log("Vertex upload buffer creation failed: %s", SDL_GetError());
			}
		}
	}

	void render() {
		//SDL_ClearError();
		SDL_GPUCommandBuffer* cmdBuf = SDL_AcquireGPUCommandBuffer(GPUDevice);

		//if (cmdBuf == nullptr) {
		//	SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
		//}

		SDL_GPUTexture* swapchainTexture = nullptr;
		Uint32 width = 0;
		Uint32 height = 0;

		bool swpChainTst = SDL_AcquireGPUSwapchainTexture(cmdBuf, mWindow, &swapchainTexture, &width, &height);

		[[unlikely]] if (!swpChainTst) {
			SDL_Log("Failed to acquire swapchain texture: %s", SDL_GetError());
			SDL_SubmitGPUCommandBuffer(cmdBuf);
			return;
		}

		[[unlikely]] if (swapchainTexture == nullptr) {
			SDL_SubmitGPUCommandBuffer(cmdBuf);
			return;
		}

		SDL_GPUColorTargetInfo colorTarget = {};
		colorTarget.texture = swapchainTexture;
		colorTarget.clear_color = SDL_FColor{ 0.0f, 0.0f, 0.0f, 1.0f };
		colorTarget.load_op = SDL_GPU_LOADOP_CLEAR;
		colorTarget.store_op = SDL_GPU_STOREOP_STORE;

		SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(
			cmdBuf,
			&colorTarget,
			1,
			nullptr
		);

		[[unlikely]] if (renderPipeline == nullptr) {
			return;
		}

		SDL_BindGPUGraphicsPipeline(pass, renderPipeline);

		//pool2.enqueue([this, pass]() {
		//	SDL_BindGPUGraphicsPipeline(pass, renderPipeline);
		//	}, 0);

		SDL_GPUBufferBinding bindings[6] = {};

		bindings[0].buffer = gpuVertexXBuf;
		bindings[0].offset = 0;

		bindings[1].buffer = gpuVertexYBuf;
		bindings[1].offset = 0;

		bindings[2].buffer = gpuVertexZBuf;
		bindings[2].offset = 0;

		bindings[3].buffer = gpuVelocityXBuf;
		bindings[3].offset = 0;

		bindings[4].buffer = gpuVelocityYBuf;
		bindings[4].offset = 0;

		bindings[5].buffer = gpuVelocityZBuf;
		bindings[5].offset = 0;

		SDL_BindGPUVertexBuffers(pass, 0, bindings, 6);

		SDL_DrawGPUPrimitives(pass, particleCount, 1, 0, 0);

		SDL_EndGPURenderPass(pass);

		SDL_SubmitGPUCommandBuffer(cmdBuf);
	}
};

#endif
