#pragma once

#include <SDL3/SDL.h>
#include "structs.hpp"

SDL_GPUBuffer* gpuPredVertexBuf = nullptr;
SDL_GPUBuffer* gpuPropertiesBuf = nullptr;
SDL_GPUBuffer* gpuHashesBuf = nullptr;
SDL_GPUBuffer* gpuStartIdxsBuf = nullptr;
SDL_GPUBuffer* gpuDensityBuf = nullptr;
SDL_GPUBuffer* gpuPressureForceBuf = nullptr;
SDL_GPUBuffer* gpuViscosityForceBuf = nullptr;

SDL_GPUTransferBuffer* predVertexUpload = nullptr;
SDL_GPUTransferBuffer* propertiesUpload = nullptr;
SDL_GPUTransferBuffer* hashesUpload = nullptr;
SDL_GPUTransferBuffer* startIdxsUpload = nullptr;
SDL_GPUTransferBuffer* densityUpload = nullptr;
SDL_GPUTransferBuffer* pressureUpload = nullptr;
SDL_GPUTransferBuffer* viscosityUpload = nullptr;

// Download Buffers
SDL_GPUTransferBuffer* vertexDownload = nullptr;
SDL_GPUTransferBuffer* velocityDownload = nullptr;
SDL_GPUTransferBuffer* predVertexDownload = nullptr;
SDL_GPUTransferBuffer* propertiesDownload = nullptr;
SDL_GPUTransferBuffer* hashesDownload = nullptr;
SDL_GPUTransferBuffer* startIdxsDownload = nullptr;
SDL_GPUTransferBuffer* densityDownload = nullptr;
SDL_GPUTransferBuffer* pressureForceDownload = nullptr;
SDL_GPUTransferBuffer* viscosityForceDownload = nullptr;

SDL_GPUShader* densityShader = nullptr;
SDL_GPUShader* pressureShader = nullptr;
SDL_GPUShader* viscosityShader = nullptr;

SDL_GPUComputePipeline* positionUpdatePipeline = nullptr;
SDL_GPUComputePipeline* hashPipeline = nullptr;
SDL_GPUComputePipeline* startIdxsPipeline = nullptr;
SDL_GPUComputePipeline* densityPipeline = nullptr;
SDL_GPUComputePipeline* pressurePipeline = nullptr;
SDL_GPUComputePipeline* viscosityPipeline = nullptr;

/*positionUpdatePipeline = createPositionUpdatePipeline();
hashPipeline = createHashPipeline();
startIdxsPipeline = createStartIdxsPipeline();
densityPipeline = createDensityPipeline();
pressurePipeline = createPressurePipeline();
viscosityPipeline = createViscosityPipeline();



SDL_ReleaseGPUBuffer(GPUDevice, gpuPredVertexBuf);
SDL_ReleaseGPUBuffer(GPUDevice, gpuPropertiesBuf);
SDL_ReleaseGPUBuffer(GPUDevice, gpuHashesBuf);
SDL_ReleaseGPUBuffer(GPUDevice, gpuStartIdxsBuf);
SDL_ReleaseGPUBuffer(GPUDevice, gpuDensityBuf);
SDL_ReleaseGPUBuffer(GPUDevice, gpuPressureForceBuf);
SDL_ReleaseGPUBuffer(GPUDevice, gpuViscosityForceBuf);

SDL_ReleaseGPUTransferBuffer(GPUDevice, predVertexDownload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, vertexDownload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, velocityDownload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, propertiesDownload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, hashesDownload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, startIdxsDownload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, densityDownload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, pressureForceDownload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, viscosityForceDownload);

SDL_ReleaseGPUTransferBuffer(GPUDevice, predVertexUpload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, propertiesUpload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, hashesUpload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, startIdxsUpload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, densityUpload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, pressureUpload);
SDL_ReleaseGPUTransferBuffer(GPUDevice, viscosityUpload);

SDL_ReleaseGPUComputePipeline(GPUDevice, positionUpdatePipeline);
SDL_ReleaseGPUComputePipeline(GPUDevice, hashPipeline);
SDL_ReleaseGPUComputePipeline(GPUDevice, startIdxsPipeline);
SDL_ReleaseGPUComputePipeline(GPUDevice, densityPipeline);
SDL_ReleaseGPUComputePipeline(GPUDevice, pressurePipeline);
SDL_ReleaseGPUComputePipeline(GPUDevice, viscosityPipeline);

SDL_ReleaseGPUShader(GPUDevice, densityShader);
SDL_ReleaseGPUShader(GPUDevice, pressureShader);
SDL_ReleaseGPUShader(GPUDevice, viscosityShader);


prepareDownloadBuffers();


void utilityDataupload() {
	SDL_ClearError();
	//SDL_Log("GPU device ptr %p", GPUDevice);
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	//SDL_Log("CommandBuffer acquired on Thread ID: %" SDL_PRIu64, SDL_GetCurrentThreadID());
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	void* predVertexMapped = SDL_MapGPUTransferBuffer(GPUDevice, predVertexUpload, true);
	SDL_memcpy(predVertexMapped, predVertices, vertexCount * sizeof(PositionVector));
	SDL_UnmapGPUTransferBuffer(GPUDevice, predVertexUpload);

	void* propertiesMapped = SDL_MapGPUTransferBuffer(GPUDevice, propertiesUpload, true);
	SDL_memcpy(propertiesMapped, properties, vertexCount * sizeof(Properties));
	SDL_UnmapGPUTransferBuffer(GPUDevice, propertiesUpload);

	void* hashesMapped = SDL_MapGPUTransferBuffer(GPUDevice, hashesUpload, true);
	SDL_memcpy(hashesMapped, hashes, vertexCount * sizeof(HashEntry));
	SDL_UnmapGPUTransferBuffer(GPUDevice, hashesUpload);

	void* startIdxsMapped = SDL_MapGPUTransferBuffer(GPUDevice, startIdxsUpload, true);
	SDL_memcpy(startIdxsMapped, startIdxs, cellCount * sizeof(int));
	SDL_UnmapGPUTransferBuffer(GPUDevice, startIdxsUpload);

	SDL_GPUCopyPass* copy;
	Uint32 offset = 0;

	SDL_GPUTransferBufferLocation predVertexSource;
	predVertexSource.transfer_buffer = predVertexUpload;
	predVertexSource.offset = offset;

	SDL_GPUTransferBufferLocation propertiesSource;
	propertiesSource.transfer_buffer = propertiesUpload;
	propertiesSource.offset = offset;

	SDL_GPUTransferBufferLocation hashesSource;
	hashesSource.transfer_buffer = hashesUpload;
	hashesSource.offset = offset;

	SDL_GPUTransferBufferLocation startIdxsSource;
	startIdxsSource.transfer_buffer = startIdxsUpload;
	startIdxsSource.offset = offset;


	SDL_GPUBufferRegion predVertexDestination;
	predVertexDestination.buffer = gpuPredVertexBuf;
	predVertexDestination.offset = offset;
	predVertexDestination.size = vertexCount * sizeof(PositionVector);

	SDL_GPUBufferRegion propertiesDestination;
	propertiesDestination.buffer = gpuPropertiesBuf;
	propertiesDestination.offset = offset;
	propertiesDestination.size = vertexCount * sizeof(Properties);

	SDL_GPUBufferRegion hashesDestination;
	hashesDestination.buffer = gpuHashesBuf;
	hashesDestination.offset = offset;
	hashesDestination.size = vertexCount * sizeof(HashEntry);

	SDL_GPUBufferRegion startIdxsDestination;
	startIdxsDestination.buffer = gpuStartIdxsBuf;
	startIdxsDestination.offset = offset;
	startIdxsDestination.size = cellCount * sizeof(int);

	copy = SDL_BeginGPUCopyPass(cmd);

	SDL_UploadToGPUBuffer(copy, &predVertexSource, &predVertexDestination, false);
	SDL_UploadToGPUBuffer(copy, &propertiesSource, &propertiesDestination, false);
	SDL_UploadToGPUBuffer(copy, &hashesSource, &hashesDestination, false);
	SDL_UploadToGPUBuffer(copy, &startIdxsSource, &startIdxsDestination, false);

	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void vertexDataupload() {
	SDL_ClearError();
	//SDL_Log("GPU device ptr %p", GPUDevice);
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	//SDL_Log("CommandBuffer acquired on Thread ID: %" SDL_PRIu64, SDL_GetCurrentThreadID());
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	void* verticesMapped = SDL_MapGPUTransferBuffer(GPUDevice, vertexUpload, true);
	SDL_memcpy(verticesMapped, vertices, vertexCount * sizeof(PositionVector));
	SDL_UnmapGPUTransferBuffer(GPUDevice, vertexUpload);

	SDL_GPUCopyPass* copy;
	Uint32 offset = 0;

	SDL_GPUTransferBufferLocation vertexSource;
	vertexSource.transfer_buffer = vertexUpload;
	vertexSource.offset = offset;

	SDL_GPUBufferRegion vertexDestination;
	vertexDestination.buffer = gpuVertexBuf;
	vertexDestination.offset = offset;
	vertexDestination.size = vertexCount * sizeof(PositionVector);

	copy = SDL_BeginGPUCopyPass(cmd);

	SDL_UploadToGPUBuffer(copy, &vertexSource, &vertexDestination, false);

	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void predVertexDataupload() {
	SDL_ClearError();
	//SDL_Log("GPU device ptr %p", GPUDevice);
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	//SDL_Log("CommandBuffer acquired on Thread ID: %" SDL_PRIu64, SDL_GetCurrentThreadID());
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	void* predVerticesMapped = SDL_MapGPUTransferBuffer(GPUDevice, predVertexUpload, true);
	SDL_memcpy(predVerticesMapped, predVertices, vertexCount * sizeof(PositionVector));
	SDL_UnmapGPUTransferBuffer(GPUDevice, predVertexUpload);

	SDL_GPUCopyPass* copy;
	Uint32 offset = 0;

	SDL_GPUTransferBufferLocation predVertexSource;
	predVertexSource.transfer_buffer = predVertexUpload;
	predVertexSource.offset = offset;

	SDL_GPUBufferRegion predVertexDestination;
	predVertexDestination.buffer = gpuVertexBuf;
	predVertexDestination.offset = offset;
	predVertexDestination.size = vertexCount * sizeof(PositionVector);

	copy = SDL_BeginGPUCopyPass(cmd);

	SDL_UploadToGPUBuffer(copy, &predVertexSource, &predVertexDestination, false);

	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void hashDataupload() {
	SDL_ClearError();
	//SDL_Log("GPU device ptr %p", GPUDevice);
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	//SDL_Log("CommandBuffer acquired on Thread ID: %" SDL_PRIu64, SDL_GetCurrentThreadID());
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	void* predMapped = SDL_MapGPUTransferBuffer(GPUDevice, hashesUpload, true);
	SDL_memcpy(predMapped, hashes, vertexCount * sizeof(HashEntry));
	SDL_UnmapGPUTransferBuffer(GPUDevice, hashesUpload);

	SDL_GPUCopyPass* copy;
	Uint32 offset = 0;

	SDL_GPUTransferBufferLocation hashesSource;
	hashesSource.transfer_buffer = hashesUpload;
	hashesSource.offset = offset;

	SDL_GPUBufferRegion hashesDestination;
	hashesDestination.buffer = gpuHashesBuf;
	hashesDestination.offset = offset;
	hashesDestination.size = vertexCount * sizeof(HashEntry);

	copy = SDL_BeginGPUCopyPass(cmd);

	SDL_UploadToGPUBuffer(copy, &hashesSource, &hashesDestination, true);

	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void startIdxsDataupload() {
	SDL_ClearError();
	//SDL_Log("GPU device ptr %p", GPUDevice);
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	//SDL_Log("CommandBuffer acquired on Thread ID: %" SDL_PRIu64, SDL_GetCurrentThreadID());
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	void* startIdxsMapped = SDL_MapGPUTransferBuffer(GPUDevice, startIdxsUpload, true);
	SDL_memcpy(startIdxsMapped, startIdxs, cellCount * sizeof(int));
	SDL_UnmapGPUTransferBuffer(GPUDevice, startIdxsUpload);

	SDL_GPUCopyPass* copy;
	Uint32 offset = 0;

	SDL_GPUTransferBufferLocation startIdxsSource;
	startIdxsSource.transfer_buffer = startIdxsUpload;
	startIdxsSource.offset = offset;

	SDL_GPUBufferRegion startIdxsDestination;
	startIdxsDestination.buffer = gpuStartIdxsBuf;
	startIdxsDestination.offset = offset;
	startIdxsDestination.size = cellCount * sizeof(int);

	copy = SDL_BeginGPUCopyPass(cmd);

	SDL_UploadToGPUBuffer(copy, &startIdxsSource, &startIdxsDestination, true);

	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void velocityDataupload(VelocityVector* velocities) {
	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	if (velocityUpload == nullptr) {
		SDL_Log("velocityUpload is nullptr");
		SDL_CancelGPUCommandBuffer(cmd);
		return;
	}

	if (gpuVelocityBuf == nullptr) {
		SDL_Log("gpuVelocityBuf is nullptr");
		SDL_CancelGPUCommandBuffer(cmd);
		return;
	}

	void* velocitiesMapped = SDL_MapGPUTransferBuffer(GPUDevice, velocityUpload, false);
	SDL_memcpy(velocitiesMapped, velocities, vertexCount * sizeof(VelocityVector));
	SDL_UnmapGPUTransferBuffer(GPUDevice, velocityUpload);

	SDL_GPUCopyPass* copy;
	Uint32 offset = 0;

	SDL_GPUTransferBufferLocation velocitySource;
	velocitySource.transfer_buffer = velocityUpload;
	velocitySource.offset = offset;

	SDL_GPUBufferRegion velocityDestination;
	velocityDestination.buffer = gpuVelocityBuf;
	velocityDestination.offset = offset;
	velocityDestination.size = vertexCount * sizeof(VelocityVector);

	copy = SDL_BeginGPUCopyPass(cmd);
	SDL_UploadToGPUBuffer(copy, &velocitySource, &velocityDestination, false);
	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void densityDataupload(float* densities) {
	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	if (densityUpload == nullptr) {
		SDL_Log("densityUpload is nullptr");
		SDL_CancelGPUCommandBuffer(cmd);
		return;
	}

	if (gpuDensityBuf == nullptr) {
		SDL_Log("gpuDensityBuf is nullptr");
		SDL_CancelGPUCommandBuffer(cmd);
		return;
	}

	void* densitiesMapped = SDL_MapGPUTransferBuffer(GPUDevice, densityUpload, false);
	SDL_memcpy(densitiesMapped, densities, vertexCount * sizeof(float));
	SDL_UnmapGPUTransferBuffer(GPUDevice, densityUpload);

	SDL_GPUCopyPass* copy;
	Uint32 offset = 0;

	SDL_GPUTransferBufferLocation densitySource;
	densitySource.transfer_buffer = densityUpload;
	densitySource.offset = offset;

	SDL_GPUBufferRegion densityDestination;
	densityDestination.buffer = gpuDensityBuf;
	densityDestination.offset = offset;
	densityDestination.size = vertexCount * sizeof(float);
	copy = SDL_BeginGPUCopyPass(cmd);
	SDL_UploadToGPUBuffer(copy, &densitySource, &densityDestination, false);
	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void pressureDataupload(VelocityVector* pressures) {
	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	void* pressureMapped = SDL_MapGPUTransferBuffer(GPUDevice, pressureUpload, false);
	SDL_memcpy(pressureMapped, pressures, vertexCount * sizeof(VelocityVector));
	SDL_UnmapGPUTransferBuffer(GPUDevice, pressureUpload);

	SDL_GPUCopyPass* copy;
	Uint32 offset = 0;

	SDL_GPUTransferBufferLocation pressureSource;
	pressureSource.transfer_buffer = pressureUpload;
	pressureSource.offset = offset;

	SDL_GPUBufferRegion pressureDestination;
	pressureDestination.buffer = gpuPressureForceBuf;
	pressureDestination.offset = offset;
	pressureDestination.size = vertexCount * sizeof(VelocityVector);

	copy = SDL_BeginGPUCopyPass(cmd);
	SDL_UploadToGPUBuffer(copy, &pressureSource, &pressureDestination, false);
	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);;
}

void viscosityDataupload(VelocityVector* viscosities) {
	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	void* viscosityMapped = SDL_MapGPUTransferBuffer(GPUDevice, viscosityUpload, false);
	SDL_memcpy(viscosityMapped, viscosities, vertexCount * sizeof(VelocityVector));
	SDL_UnmapGPUTransferBuffer(GPUDevice, viscosityUpload);

	SDL_GPUCopyPass* copy;
	Uint32 offset = 0;

	SDL_GPUTransferBufferLocation viscositySource;
	viscositySource.transfer_buffer = viscosityUpload;
	viscositySource.offset = offset;

	SDL_GPUBufferRegion viscosityDestination;
	viscosityDestination.buffer = gpuViscosityForceBuf;
	viscosityDestination.offset = offset;
	viscosityDestination.size = vertexCount * sizeof(VelocityVector);

	copy = SDL_BeginGPUCopyPass(cmd);
	SDL_UploadToGPUBuffer(copy, &viscositySource, &viscosityDestination, false);
	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);;
}

SDL_GPUFence* downloadVertices(PositionVector* vertexStorage) {

	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);

	SDL_GPUBufferRegion vertexSource = {};
	vertexSource.buffer = gpuVertexBuf;
	vertexSource.offset = 0;
	vertexSource.size = vertexSize;

	SDL_GPUTransferBufferLocation vertexDestination = {};
	vertexDestination.transfer_buffer = vertexDownload;
	vertexDestination.offset = 0;

	SDL_DownloadFromGPUBuffer(
		copy,
		&vertexSource,
		&vertexDestination
	);
	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);

	// Simple/debug path. Later, replace with fences to avoid stalling every frame.

	void* verticesMapped = SDL_MapGPUTransferBuffer(
		GPUDevice,
		vertexDownload,
		false
	);

	if (verticesMapped != nullptr) {
		SDL_memcpy(vertexStorage, verticesMapped, vertexSize);
		SDL_UnmapGPUTransferBuffer(GPUDevice, vertexDownload);
	}
	else {
		SDL_Log("Vertex download map failed: %s", SDL_GetError());
	}
	return fence;
}

void prepareDownloadBuffers() {
	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo vertexDownloadBufInfo;
	vertexDownloadBufInfo.size = vertexSize;
	vertexDownloadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
	vertexDownloadBufInfo.props = 0;
	vertexDownload = SDL_CreateGPUTransferBuffer(GPUDevice, &vertexDownloadBufInfo);
	if (vertexDownload == nullptr) {
		SDL_Log("Vertex download buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo velocityDownloadBufInfo;
	velocityDownloadBufInfo.size = velocitySize;
	velocityDownloadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
	velocityDownloadBufInfo.props = 0;
	velocityDownload = SDL_CreateGPUTransferBuffer(GPUDevice, &velocityDownloadBufInfo);
	if (velocityDownload == nullptr) {
		SDL_Log("Velocity download buffer creation failed: %s", SDL_GetError());
	}
}

void downloadData(
	float* densities,
	VelocityVector* pressureForces,
	VelocityVector* viscosityForces
) {
	const Uint32 densitySize = vertexCount * sizeof(float);
	//const Uint32 forceSize = vertexCount * sizeof(VelocityVector);

	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}


	SDL_GPUBufferRegion densitySource = {};
	densitySource.buffer = gpuDensityBuf;
	densitySource.offset = 0;
	densitySource.size = densitySize;

	SDL_GPUTransferBufferLocation densityDestination = {};
	densityDestination.transfer_buffer = densityDownload;
	densityDestination.offset = 0;


	SDL_GPUBufferRegion pressureSource = {};
	pressureSource.buffer = gpuPressureForceBuf;
	pressureSource.offset = 0;
	pressureSource.size = vertexCount * sizeof(VelocityVector);

	SDL_GPUTransferBufferLocation pressureDestination = {};
	pressureDestination.transfer_buffer = pressureForceDownload;
	pressureDestination.offset = 0;


	SDL_GPUBufferRegion viscositySource = {};
	viscositySource.buffer = gpuViscosityForceBuf;
	viscositySource.offset = 0;
	viscositySource.size = vertexCount * sizeof(VelocityVector);

	SDL_GPUTransferBufferLocation viscosityDestination = {};
	viscosityDestination.transfer_buffer = viscosityForceDownload;
	viscosityDestination.offset = 0;


	SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);

	SDL_DownloadFromGPUBuffer(
		copy,
		&densitySource,
		&densityDestination
	);

	SDL_DownloadFromGPUBuffer(
		copy,
		&pressureSource,
		&pressureDestination
	);

	SDL_DownloadFromGPUBuffer(
		copy,
		&viscositySource,
		&viscosityDestination
	);

	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
	//SDL_SubmitGPUCommandBuffer(cmd);

	// Simple/debug path. Later, replace with fences to avoid stalling every frame.

	void* densityMapped = SDL_MapGPUTransferBuffer(
		GPUDevice,
		densityDownload,
		true
	);

	if (densityMapped != nullptr) {
		SDL_memcpy(densities, densityMapped, densitySize);
		SDL_UnmapGPUTransferBuffer(GPUDevice, densityDownload);
	}
	else {
		SDL_Log("Density download map failed: %s", SDL_GetError());
	}

	void* pressureMapped = SDL_MapGPUTransferBuffer(
		GPUDevice,
		pressureForceDownload,
		false
	);

	if (pressureMapped != nullptr) {
		SDL_memcpy(pressureForces, pressureMapped, vertexCount * sizeof(VelocityVector));
		SDL_UnmapGPUTransferBuffer(GPUDevice, pressureForceDownload);
	}
	else {
		SDL_Log("Pressure force download map failed: %s", SDL_GetError());
	}

	void* viscosityMapped = SDL_MapGPUTransferBuffer(
		GPUDevice,
		viscosityForceDownload,
		false
	);

	if (viscosityMapped != nullptr) {
		SDL_memcpy(viscosityForces, viscosityMapped, vertexCount * sizeof(VelocityVector));
		SDL_UnmapGPUTransferBuffer(GPUDevice, viscosityForceDownload);
	}
	else {
		SDL_Log("Viscosity force download map failed: %s", SDL_GetError());
	}
}

SDL_GPUFence* const downloadHashes(HashEntry* hashesStorage) {

	const Uint32 hashSize = vertexCount * sizeof(HashEntry);

	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);

	SDL_GPUBufferRegion hashSource = {};
	hashSource.buffer = gpuHashesBuf;
	hashSource.offset = 0;
	hashSource.size = hashSize;

	SDL_GPUTransferBufferLocation hashDestination = {};
	hashDestination.transfer_buffer = hashesDownload;
	hashDestination.offset = 0;

	SDL_DownloadFromGPUBuffer(
		copy,
		&hashSource,
		&hashDestination
	);
	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);

	// Simple/debug path. Later, replace with fences to avoid stalling every frame.

	void* hashesMapped = SDL_MapGPUTransferBuffer(
		GPUDevice,
		hashesDownload,
		false
	);

	if (hashesMapped != nullptr) {
		SDL_memcpy(hashesStorage, hashesMapped, hashSize);
		SDL_UnmapGPUTransferBuffer(GPUDevice, hashesDownload);
	}
	else {
		SDL_Log("Hash download map failed: %s", SDL_GetError());
	}
	return fence;
}

void downloadStartIdxs(int* startidxsdownloaded) {

	const Uint32 startIdxsSize = cellCount * sizeof(int);

	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);

	SDL_GPUBufferRegion startIdxsSource = {};
	startIdxsSource.buffer = gpuStartIdxsBuf;
	startIdxsSource.offset = 0;
	startIdxsSource.size = startIdxsSize;

	SDL_GPUTransferBufferLocation startIdxsDestination = {};
	startIdxsDestination.transfer_buffer = startIdxsDownload;
	startIdxsDestination.offset = 0;

	SDL_DownloadFromGPUBuffer(
		copy,
		&startIdxsSource,
		&startIdxsDestination
	);

	SDL_EndGPUCopyPass(copy);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
	//SDL_SubmitGPUCommandBuffer(cmd);

	// Simple/debug path. Later, replace with fences to avoid stalling every frame.

	void* startIdxsMapped = SDL_MapGPUTransferBuffer(
		GPUDevice,
		startIdxsDownload,
		false
	);

	if (startIdxsMapped != nullptr) {
		SDL_memcpy(startidxsdownloaded, startIdxsMapped, startIdxsSize);
		SDL_UnmapGPUTransferBuffer(GPUDevice, startIdxsDownload);
	}
	else {
		SDL_Log("Hash download map failed: %s", SDL_GetError());
	}
}

void prepareGPUBuffers() {
	gpuPredVertexBuf = createGPUBuffer(
		vertexSize,
		SDL_GPU_BUFFERUSAGE_VERTEX |
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ |
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE
	);

	gpuPropertiesBuf = createGPUBuffer(
		vertexCount * sizeof(Properties),
		SDL_GPU_BUFFERUSAGE_VERTEX |
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ
	);

	gpuHashesBuf = createGPUBuffer(
		vertexCount * sizeof(HashEntry),
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ |
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE
	);

	gpuStartIdxsBuf = createGPUBuffer(
		cellCount * sizeof(int),
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ |
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE
	);

	gpuDensityBuf = createGPUBuffer(
		vertexCount * sizeof(float),
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE |
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ
	);

	gpuPressureForceBuf = createGPUBuffer(
		vertexCount * sizeof(VelocityVector),
		SDL_GPU_BUFFERUSAGE_VERTEX |
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE |
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ
	);

	gpuViscosityForceBuf = createGPUBuffer(
		vertexCount * sizeof(VelocityVector),
		SDL_GPU_BUFFERUSAGE_VERTEX |
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE |
		SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ
	);

	SDL_SetGPUBufferName(GPUDevice, gpuPredVertexBuf, "gpuPredVertexBuf");
	SDL_SetGPUBufferName(GPUDevice, gpuPropertiesBuf, "gpuPropertiesBuf");
	SDL_SetGPUBufferName(GPUDevice, gpuHashesBuf, "gpuHashesBuf");
	SDL_SetGPUBufferName(GPUDevice, gpuStartIdxsBuf, "gpuStartIdxsBuf");
	SDL_SetGPUBufferName(GPUDevice, gpuDensityBuf, "gpuDensityBuf");
	SDL_SetGPUBufferName(GPUDevice, gpuPressureForceBuf, "gpuPressureForceBuf");
	SDL_SetGPUBufferName(GPUDevice, gpuViscosityForceBuf, "gpuViscosityForceBuf");
}

void prepareUploadBuffers() {
	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo predVertexUploadBufInfo;
	predVertexUploadBufInfo.size = vertexSize;
	predVertexUploadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	predVertexUploadBufInfo.props = 0;
	predVertexUpload = SDL_CreateGPUTransferBuffer(GPUDevice, &predVertexUploadBufInfo);
	if (predVertexUpload == nullptr) {
		SDL_Log("Predicted vertex upload buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo propertiesUploadBufInfo;
	propertiesUploadBufInfo.size = vertexCount * sizeof(Properties);
	propertiesUploadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	propertiesUploadBufInfo.props = 0;
	propertiesUpload = SDL_CreateGPUTransferBuffer(GPUDevice, &propertiesUploadBufInfo);
	if (propertiesUpload == nullptr) {
		SDL_Log("Properties upload buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo hashesUploadBufInfo;
	hashesUploadBufInfo.size = vertexCount * sizeof(HashEntry);
	hashesUploadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	hashesUploadBufInfo.props = 0;
	hashesUpload = SDL_CreateGPUTransferBuffer(GPUDevice, &hashesUploadBufInfo);
	if (hashesUpload == nullptr) {
		SDL_Log("Hashes upload buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo startIdxsUploadBufInfo;
	startIdxsUploadBufInfo.size = cellCount * sizeof(int);
	startIdxsUploadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	startIdxsUploadBufInfo.props = 0;
	startIdxsUpload = SDL_CreateGPUTransferBuffer(GPUDevice, &startIdxsUploadBufInfo);
	if (startIdxsUpload == nullptr) {
		SDL_Log("Start indices upload buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo densityUploadBufInfo;
	densityUploadBufInfo.size = vertexCount * sizeof(float);
	densityUploadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	densityUploadBufInfo.props = 0;
	densityUpload = SDL_CreateGPUTransferBuffer(GPUDevice, &densityUploadBufInfo);
	if (densityUpload == nullptr) {
		SDL_Log("Density upload buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo pressureUploadBufInfo;
	pressureUploadBufInfo.size = vertexCount * sizeof(VelocityVector);
	pressureUploadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	pressureUploadBufInfo.props = 0;
	pressureUpload = SDL_CreateGPUTransferBuffer(GPUDevice, &pressureUploadBufInfo);
	if (pressureUpload == nullptr) {
		SDL_Log("Pressure upload buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo viscosityUploadBufInfo;
	viscosityUploadBufInfo.size = vertexCount * sizeof(VelocityVector);
	viscosityUploadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	viscosityUploadBufInfo.props = 0;
	viscosityUpload = SDL_CreateGPUTransferBuffer(GPUDevice, &viscosityUploadBufInfo);
	if (viscosityUpload == nullptr) {
		SDL_Log("Viscosity upload buffer creation failed: %s", SDL_GetError());
	}
}

void prepareDownloadBuffers() {
	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo hashesDownloadBufInfo;
	hashesDownloadBufInfo.size = vertexCount * sizeof(HashEntry);
	hashesDownloadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
	hashesDownloadBufInfo.props = 0;
	hashesDownload = SDL_CreateGPUTransferBuffer(GPUDevice, &hashesDownloadBufInfo);
	if (hashesDownload == nullptr) {
		SDL_Log("Hashes download buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo startIdxsDownloadBufInfo;
	startIdxsDownloadBufInfo.size = cellCount * sizeof(int);
	startIdxsDownloadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
	startIdxsDownloadBufInfo.props = 0;
	startIdxsDownload = SDL_CreateGPUTransferBuffer(GPUDevice, &startIdxsDownloadBufInfo);
	if (startIdxsDownload == nullptr) {
		SDL_Log("Start index download buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo densityDownloadBufInfo;
	densityDownloadBufInfo.size = vertexCount * sizeof(float);
	densityDownloadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
	densityDownloadBufInfo.props = 0;
	densityDownload = SDL_CreateGPUTransferBuffer(GPUDevice, &densityDownloadBufInfo);
	if (densityDownload == nullptr) {
		SDL_Log("Density download buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo pressureForceDownloadBufInfo;
	pressureForceDownloadBufInfo.size = vertexCount * sizeof(VelocityVector);
	pressureForceDownloadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
	pressureForceDownloadBufInfo.props = 0;
	pressureForceDownload = SDL_CreateGPUTransferBuffer(GPUDevice, &pressureForceDownloadBufInfo);
	if (pressureForceDownload == nullptr) {
		SDL_Log("Pressure download buffer creation failed: %s", SDL_GetError());
	}

	SDL_ClearError();
	SDL_GPUTransferBufferCreateInfo viscosityForceDownloadBufInfo;
	viscosityForceDownloadBufInfo.size = vertexCount * sizeof(VelocityVector);
	viscosityForceDownloadBufInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
	viscosityForceDownloadBufInfo.props = 0;
	viscosityForceDownload = SDL_CreateGPUTransferBuffer(GPUDevice, &viscosityForceDownloadBufInfo);
	if (viscosityForceDownload == nullptr) {
		SDL_Log("Viscosity download buffer creation failed: %s", SDL_GetError());
	}

	SDL_GPUTransferBufferCreateInfo info = {};
	info.size = vertexCount * sizeof(VelocityVector);
	info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
	info.props = 0;

	pressureForceDownload = SDL_CreateGPUTransferBuffer(GPUDevice, &info);
	if (pressureForceDownload == nullptr) {
		SDL_Log("Pressure force download buffer creation failed: %s", SDL_GetError());
	}

	viscosityForceDownload = SDL_CreateGPUTransferBuffer(GPUDevice, &info);
	if (viscosityForceDownload == nullptr) {
		SDL_Log("Viscosity force download buffer creation failed: %s", SDL_GetError());
	}
}

SDL_GPUComputePipeline* createPositionUpdatePipeline() {
	size_t codeSize = 0;
	void* shaderData = SDL_LoadFile(
		"C:/Users/Jalt3/source/repos/Shaders/position_update_shader/position_update_shader.spv",
		&codeSize
	);

	SDL_ClearError();
	if (shaderData == nullptr) {
		SDL_Log("Position update compute shader loading failed: %s", SDL_GetError());
		return nullptr;
	}

	SDL_GPUComputePipelineCreateInfo info = {};
	info.code_size = codeSize;
	info.code = static_cast<Uint8*>(shaderData);
	info.entrypoint = "main";
	info.format = SDL_GPU_SHADERFORMAT_SPIRV;

	info.num_samplers = 0;
	info.num_readonly_storage_textures = 0;
	info.num_readonly_storage_buffers = 2;
	info.num_readwrite_storage_textures = 0;
	info.num_readwrite_storage_buffers = 1;
	info.num_uniform_buffers = 1;

	info.threadcount_x = 256;
	info.threadcount_y = 1;
	info.threadcount_z = 1;
	info.props = 0;

	SDL_GPUComputePipeline* result = SDL_CreateGPUComputePipeline(GPUDevice, &info);
	SDL_free(shaderData);

	SDL_ClearError();
	if (result == nullptr) {
		SDL_Log("Hash compute pipeline creation failed: %s", SDL_GetError());
	}

	return result;
}

SDL_GPUComputePipeline* createHashPipeline() {
	size_t codeSize = 0;
	void* shaderData = SDL_LoadFile(
		"C:/Users/Jalt3/source/repos/Shaders/hash_shader/hash_shader.spv",
		&codeSize
	);

	SDL_ClearError();
	if (shaderData == nullptr) {
		SDL_Log("Hash compute shader loading failed: %s", SDL_GetError());
		return nullptr;
	}

	SDL_GPUComputePipelineCreateInfo info = {};
	info.code_size = codeSize;
	info.code = static_cast<Uint8*>(shaderData);
	info.entrypoint = "main";
	info.format = SDL_GPU_SHADERFORMAT_SPIRV;

	info.num_samplers = 0;
	info.num_readonly_storage_textures = 0;
	info.num_readonly_storage_buffers = 1;
	info.num_readwrite_storage_textures = 0;
	info.num_readwrite_storage_buffers = 1;
	info.num_uniform_buffers = 1;

	info.threadcount_x = 256;
	info.threadcount_y = 1;
	info.threadcount_z = 1;
	info.props = 0;

	SDL_GPUComputePipeline* result = SDL_CreateGPUComputePipeline(GPUDevice, &info);
	SDL_free(shaderData);

	SDL_ClearError();
	if (result == nullptr) {
		SDL_Log("Hash compute pipeline creation failed: %s", SDL_GetError());
	}

	return result;
}

SDL_GPUComputePipeline* createStartIdxsPipeline() {
	size_t codeSize = 0;
	void* shaderData = SDL_LoadFile(
		"C:/Users/Jalt3/source/repos/Shaders/start_idx_shader/start_idx_shader.spv",
		&codeSize
	);

	SDL_ClearError();
	if (shaderData == nullptr) {
		SDL_Log("Start index compute shader loading failed: %s", SDL_GetError());
		return nullptr;
	}

	SDL_GPUComputePipelineCreateInfo info = {};
	info.code_size = codeSize;
	info.code = static_cast<Uint8*>(shaderData);
	info.entrypoint = "main";
	info.format = SDL_GPU_SHADERFORMAT_SPIRV;

	info.num_samplers = 0;
	info.num_readonly_storage_textures = 0;
	info.num_readonly_storage_buffers = 1;
	info.num_readwrite_storage_textures = 0;
	info.num_readwrite_storage_buffers = 1;
	info.num_uniform_buffers = 1;

	info.threadcount_x = 256;
	info.threadcount_y = 1;
	info.threadcount_z = 1;
	info.props = 0;

	SDL_GPUComputePipeline* result = SDL_CreateGPUComputePipeline(GPUDevice, &info);
	SDL_free(shaderData);

	SDL_ClearError();
	if (result == nullptr) {
		SDL_Log("Start index compute pipeline creation failed: %s", SDL_GetError());
	}

	return result;
}

SDL_GPUComputePipeline* createDensityPipeline() {
	size_t codeSize = 0;
	void* shaderData = SDL_LoadFile(
		"C:/Users/Jalt3/source/repos/Shaders/density_shader/density_shader.spv",
		&codeSize
	);

	SDL_ClearError();
	if (shaderData == nullptr) {
		SDL_Log("Density compute shader loading failed: %s", SDL_GetError());
		return nullptr;
	}

	SDL_GPUComputePipelineCreateInfo info = {};
	info.code_size = codeSize;
	info.code = static_cast<Uint8*>(shaderData);
	info.entrypoint = "main";
	info.format = SDL_GPU_SHADERFORMAT_SPIRV;

	info.num_samplers = 0;
	info.num_readonly_storage_textures = 0;
	info.num_readonly_storage_buffers = 3;
	info.num_readwrite_storage_textures = 0;
	info.num_readwrite_storage_buffers = 1;
	info.num_uniform_buffers = 1;

	info.threadcount_x = 256;
	info.threadcount_y = 1;
	info.threadcount_z = 1;
	info.props = 0;

	SDL_GPUComputePipeline* result = SDL_CreateGPUComputePipeline(GPUDevice, &info);
	SDL_free(shaderData);

	SDL_ClearError();
	if (result == nullptr) {
		SDL_Log("Density compute pipeline creation failed: %s", SDL_GetError());
	}

	return result;
}

SDL_GPUComputePipeline* createPressurePipeline() {
	size_t codeSize = 0;
	void* shaderData = SDL_LoadFile(
		"C:/Users/Jalt3/source/repos/Shaders/pressure_shader/pressure_shader.spv",
		&codeSize
	);

	SDL_ClearError();
	if (shaderData == nullptr) {
		SDL_Log("Pressure compute shader loading failed: %s", SDL_GetError());
		return nullptr;
	}

	SDL_GPUComputePipelineCreateInfo info = {};
	info.code_size = codeSize;
	info.code = static_cast<Uint8*>(shaderData);
	info.entrypoint = "main";
	info.format = SDL_GPU_SHADERFORMAT_SPIRV;

	info.num_samplers = 0;
	info.num_readonly_storage_textures = 0;
	info.num_readonly_storage_buffers = 4;
	info.num_readwrite_storage_textures = 0;
	info.num_readwrite_storage_buffers = 1;
	info.num_uniform_buffers = 1;

	info.threadcount_x = 256;
	info.threadcount_y = 1;
	info.threadcount_z = 1;
	info.props = 0;

	SDL_GPUComputePipeline* result = SDL_CreateGPUComputePipeline(GPUDevice, &info);
	SDL_free(shaderData);

	SDL_ClearError();
	if (result == nullptr) {
		SDL_Log("Pressure compute pipeline creation failed: %s", SDL_GetError());
	}

	return result;
}

SDL_GPUComputePipeline* createViscosityPipeline() {
	size_t codeSize = 0;

	void* shaderData = SDL_LoadFile(
		"C:/Users/Jalt3/source/repos/Shaders/viscosity_shader/viscosity_shader.spv",
		&codeSize
	);

	SDL_ClearError();
	if (shaderData == nullptr) {
		SDL_Log("Viscosity compute shader loading failed: %s", SDL_GetError());
		return nullptr;
	}

	SDL_GPUComputePipelineCreateInfo info = {};
	info.code_size = codeSize;
	info.code = static_cast<Uint8*>(shaderData);
	info.entrypoint = "main";
	info.format = SDL_GPU_SHADERFORMAT_SPIRV;

	info.num_samplers = 0;
	info.num_readonly_storage_textures = 0;
	info.num_readonly_storage_buffers = 5;
	info.num_readwrite_storage_textures = 0;
	info.num_readwrite_storage_buffers = 1;
	info.num_uniform_buffers = 1;

	info.threadcount_x = 256;
	info.threadcount_y = 1;
	info.threadcount_z = 1;
	info.props = 0;

	SDL_GPUComputePipeline* result = SDL_CreateGPUComputePipeline(GPUDevice, &info);
	SDL_free(shaderData);
	SDL_ClearError();
	if (result == nullptr) {
		SDL_Log("Viscosity compute pipeline creation failed: %s", SDL_GetError());
		return nullptr;
	}

	return result;
}

void dispatchPositionUpdateCompute() {
	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	SimParamsCPU params = {};

	params.particleCount = vertexCount;
	params.gridDivisor = gridDivisor;
	params.gridDivisorSquare = (gridDivisor * gridDivisor);
	params.gridDivisorCubed = (gridDivisor * gridDivisor * gridDivisor);

	params.influenceRadius = influenceRadius;
	params.densityVolume = densityVolume;
	params.viscosityVolume = viscosityVolume;
	params.viscosityForce = viscosityForce;

	params.derivativeScale = scale;
	params.targetDensity = targetDensity;
	params.pressureMultiplier = pressureMultiplier;
	params.epsilon = 0.000001f;

	SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

	SDL_GPUStorageBufferReadWriteBinding writeBindings = {};
	writeBindings.buffer = gpuPredVertexBuf;
	writeBindings.cycle = true;

	SDL_GPUComputePass* pass = SDL_BeginGPUComputePass(
		cmd,
		nullptr,
		0,
		&writeBindings,
		1
	);

	SDL_BindGPUComputePipeline(pass, positionUpdatePipeline);

	SDL_GPUBuffer* readonlyBuffers[2] = {
		gpuVertexBuf,
		gpuVelocityBuf
	};

	SDL_BindGPUComputeStorageBuffers(pass, 0, readonlyBuffers, 2);

	Uint32 groupCountX = (vertexCount + 255) / 256;
	Uint32 groupCountY = 1;
	Uint32 groupCountZ = 1;

	SDL_DispatchGPUCompute(pass, groupCountX, groupCountY, groupCountZ);

	SDL_EndGPUComputePass(pass);

	SDL_GPUFence* const fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void dispatchHashCompute() {
	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	SimParamsCPU params = {};

	params.particleCount = vertexCount;
	params.gridDivisor = gridDivisor;
	params.gridDivisorSquare = (gridDivisor * gridDivisor);
	params.gridDivisorCubed = (gridDivisor * gridDivisor * gridDivisor);

	params.influenceRadius = influenceRadius;
	params.densityVolume = densityVolume;
	params.viscosityVolume = viscosityVolume;
	params.viscosityForce = viscosityForce;

	params.derivativeScale = scale;
	params.targetDensity = targetDensity;
	params.pressureMultiplier = pressureMultiplier;
	params.epsilon = 0.000001f;

	SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

	SDL_GPUStorageBufferReadWriteBinding writeBindings = {};
	writeBindings.buffer = gpuHashesBuf;
	writeBindings.cycle = true;

	SDL_GPUComputePass* pass = SDL_BeginGPUComputePass(
		cmd,
		nullptr,
		0,
		&writeBindings,
		1
	);

	SDL_BindGPUComputePipeline(pass, hashPipeline);
	if (hashPipeline == nullptr) {
		SDL_CancelGPUCommandBuffer(cmd);
		SDL_Log("hashPipeline nullptr");
		return;
	}

	SDL_GPUBuffer* readonlyBuffers[1] = {
		gpuPredVertexBuf
	};

	SDL_BindGPUComputeStorageBuffers(pass, 0, readonlyBuffers, 1);

	Uint32 groupCountX = (vertexCount + 255) / 256;
	Uint32 groupCountY = 1;
	Uint32 groupCountZ = 1;

	SDL_DispatchGPUCompute(pass, groupCountX, groupCountY, groupCountZ);

	SDL_EndGPUComputePass(pass);

	SDL_GPUFence* const fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void dispatchStartIdxCompute() {
	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	SimParamsCPU params = {};

	params.particleCount = vertexCount;
	params.gridDivisor = gridDivisor;
	params.gridDivisorSquare = (gridDivisor * gridDivisor);
	params.gridDivisorCubed = (gridDivisor * gridDivisor * gridDivisor);

	params.influenceRadius = influenceRadius;
	params.densityVolume = densityVolume;
	params.viscosityVolume = viscosityVolume;
	params.viscosityForce = viscosityForce;

	params.derivativeScale = scale;
	params.targetDensity = targetDensity;
	params.pressureMultiplier = pressureMultiplier;
	params.epsilon = 0.000001f;

	SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

	SDL_GPUStorageBufferReadWriteBinding writeBindings = {};
	writeBindings.buffer = gpuStartIdxsBuf;
	writeBindings.cycle = true;

	SDL_GPUComputePass* pass = SDL_BeginGPUComputePass(
		cmd,
		nullptr,
		0,
		&writeBindings,
		1
	);

	SDL_BindGPUComputePipeline(pass, startIdxsPipeline);
	if (startIdxsPipeline == nullptr) {
		SDL_CancelGPUCommandBuffer(cmd);
		SDL_Log("startIdxsPipeline nullptr");
		return;
	}

	SDL_GPUBuffer* buffers[1] = {
		gpuHashesBuf
	};

	SDL_BindGPUComputeStorageBuffers(pass, 0, buffers, 1);

	Uint32 groupCountX = (vertexCount + 255) / 256;
	Uint32 groupCountY = 1;
	Uint32 groupCountZ = 1;

	SDL_DispatchGPUCompute(pass, groupCountX, groupCountY, groupCountZ);

	SDL_EndGPUComputePass(pass);

	SDL_GPUFence* const startidxfence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &startidxfence, 1);
	SDL_ReleaseGPUFence(GPUDevice, startidxfence);
}

void dispatchDensityCompute() {
	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	SimParamsCPU params = {};

	params.particleCount = vertexCount;
	params.gridDivisor = gridDivisor;
	params.gridDivisorSquare = (gridDivisor * gridDivisor);
	params.gridDivisorCubed = (gridDivisor * gridDivisor * gridDivisor);

	params.influenceRadius = influenceRadius;
	params.densityVolume = densityVolume;
	params.viscosityVolume = viscosityVolume;
	params.viscosityForce = viscosityForce;

	params.derivativeScale = scale;
	params.targetDensity = targetDensity;
	params.pressureMultiplier = pressureMultiplier;
	params.epsilon = 0.000001f;


	SDL_GPUStorageBufferReadWriteBinding writeBindings = {};
	writeBindings.buffer = gpuDensityBuf;
	writeBindings.cycle = true;

	//SDL_Log("HI %p", GPUDevice);
	//SDL_Log("Density buffer ptr %p", gpuDensityBuf);
	//SDL_Log("HI cmd buf %p", cmd);

	SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

	SDL_GPUComputePass* pass = SDL_BeginGPUComputePass(
		cmd,
		nullptr,
		0,
		&writeBindings,
		1
	);

	SDL_BindGPUComputePipeline(pass, densityPipeline);
	if (densityPipeline == nullptr) {
		SDL_CancelGPUCommandBuffer(cmd);
		SDL_Log("densityPipeline nullptr");
		return;
	}

	SDL_GPUBuffer* readonlyBuffers[3] = {
		gpuPredVertexBuf,
		gpuHashesBuf,
		gpuStartIdxsBuf
	};

	SDL_BindGPUComputeStorageBuffers(pass, 0, readonlyBuffers, 3);

	Uint32 groupCountX = (vertexCount + 255) / 256;
	Uint32 groupCountY = 1;
	Uint32 groupCountZ = 1;

	SDL_DispatchGPUCompute(pass, groupCountX, groupCountY, groupCountZ);

	SDL_EndGPUComputePass(pass);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void dispatchPressureCompute() {
	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	SimParamsCPU params = {};
	params.particleCount = vertexCount;
	params.gridDivisor = gridDivisor;
	params.gridDivisorSquare = gridDivisor * gridDivisor;
	params.gridDivisorCubed = gridDivisor * gridDivisor * gridDivisor;
	params.influenceRadius = influenceRadius;
	params.densityVolume = densityVolume;
	params.viscosityVolume = viscosityVolume;
	params.viscosityForce = viscosityForce;
	params.derivativeScale = scale;
	params.targetDensity = targetDensity;
	params.pressureMultiplier = pressureMultiplier;
	params.epsilon = 0.000001f;

	SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

	SDL_GPUStorageBufferReadWriteBinding writeBindings[1] = {};
	writeBindings[0].buffer = gpuPressureForceBuf;
	writeBindings[0].cycle = true;

	SDL_GPUComputePass* pass = SDL_BeginGPUComputePass(
		cmd,
		nullptr,
		0,
		writeBindings,
		1
	);

	SDL_BindGPUComputePipeline(pass, pressurePipeline);
	if (pressurePipeline == nullptr) {
		SDL_CancelGPUCommandBuffer(cmd);
		SDL_Log("pressurePipeline nullptr");
		return;
	}

	SDL_GPUBuffer* readonlyBuffers[4] = {
		gpuPredVertexBuf,
		gpuDensityBuf,
		gpuHashesBuf,
		gpuStartIdxsBuf
	};

	SDL_BindGPUComputeStorageBuffers(pass, 0, readonlyBuffers, 4);

	Uint32 groupCountX = (vertexCount + 255) / 256;
	Uint32 groupCountY = 1;
	Uint32 groupCountZ = 1;

	SDL_DispatchGPUCompute(pass, groupCountX, groupCountY, groupCountZ);

	SDL_EndGPUComputePass(pass);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}

void dispatchViscosityCompute() {
	SDL_ClearError();
	SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(GPUDevice);
	if (cmd == nullptr) {
		SDL_Log("GPU command buffer creation failed: %s", SDL_GetError());
	}

	SimParamsCPU params = {};
	params.particleCount = vertexCount;
	params.gridDivisor = gridDivisor;
	params.gridDivisorSquare = gridDivisor * gridDivisor;
	params.gridDivisorCubed = gridDivisor * gridDivisor * gridDivisor;
	params.influenceRadius = influenceRadius;
	params.densityVolume = densityVolume;
	params.viscosityVolume = viscosityVolume;
	params.viscosityForce = viscosityForce;
	params.derivativeScale = scale;
	params.targetDensity = targetDensity;
	params.pressureMultiplier = pressureMultiplier;
	params.epsilon = 0.000001f;

	SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

	SDL_GPUStorageBufferReadWriteBinding writeBindings[1] = {};
	writeBindings[0].buffer = gpuViscosityForceBuf;
	writeBindings[0].cycle = true;

	SDL_GPUComputePass* pass = SDL_BeginGPUComputePass(
		cmd,
		nullptr,
		0,
		writeBindings,
		1
	);

	SDL_BindGPUComputePipeline(pass, viscosityPipeline);

	SDL_GPUBuffer* readonlyBuffers[5] = {
		gpuPredVertexBuf,
		gpuVelocityBuf,
		gpuDensityBuf,
		gpuHashesBuf,
		gpuStartIdxsBuf
	};

	SDL_BindGPUComputeStorageBuffers(pass, 0, readonlyBuffers, 5);

	Uint32 groupCountX = (vertexCount + 255) / 256;
	Uint32 groupCountY = 1;
	Uint32 groupCountZ = 1;

	SDL_DispatchGPUCompute(pass, groupCountX, groupCountY, groupCountZ);

	SDL_EndGPUComputePass(pass);

	SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
	SDL_WaitForGPUFences(GPUDevice, true, &fence, 1);
	SDL_ReleaseGPUFence(GPUDevice, fence);
}*/

//inline void updateParticlesGPU(
//	Application* app,
//	PositionVector* mouseWorld,
//	bool repelParticles,
//	bool attractParticles,
//	ThreadPool* pool = nullptr
//) {
//	predictPositions(app, 0, app->vertexCount);
//	computeArrayOfHashes(app, 0, app->vertexCount);
//
//	//app->vertexDataupload();
//	//app->dispatchPositionUpdateCompute();
//	//PositionVector GPUPredictedVertices[app->vertexCount]; // = new PositionVector[app->vertexCount];
//	//app->downloadVertices(app->predVertices);
//	//for (int i = 0; i < app->vertexCount; i++) {
//		//std::cout << "GPU prediction for vertex " << i << ": " << std::endl;
//		//std::cout << "x: " << GPUPredictedVertices[i].x << std::endl;
//		//std::cout << "y: " << GPUPredictedVertices[i].y << std::endl;
//		//std::cout << "z: " << GPUPredictedVertices[i].z << std::endl << std::endl;
//
//		//std::cout << "Local prediction for vertex " << i << ": " << std::endl;
//		//std::cout << "x: " << app->predVertices[i].x << std::endl;
//		//std::cout << "y: " << app->predVertices[i].y << std::endl;
//		//std::cout << "z: " << app->predVertices[i].z << std::endl << std::endl;
//	//}
//
//	//exit(0);
//
//	//app->hashDataupload();
//	/*SDL_WaitForGPUIdle(app->GPUDevice);
//
//	app->dispatchHashCompute();
//
//	SDL_WaitForGPUIdle(app->GPUDevice);
//
//	SDL_GPUFence* const dfence = app->downloadHashes(app->hashes);
//
//	SDL_WaitForGPUIdle(app->GPUDevice);*/
//
//	//for (int i = 0; i < app->vertexCount; i++) {
//		//printf("\nCPU hash : %d\nGPU hash: %d\n", app->hashes[i].hash, hashesdownloaded[i].hash);
//		//std::cout << "\ni = " << i << "\nCPU hashes = \n" << app->hashes[i].hash << std::endl;
//	//}
//
//	//exit(0);
//
//	// Compute hashes and startIdxs
//	std::sort(
//		std::execution::par_unseq,
//		app->hashes,
//		app->hashes + app->vertexCount,
//		[](const HashEntry& a, const HashEntry& b) {
//			return a.hash < b.hash;
//		});
//
//	clearStartIdxs(app, 0, app->cellCount);
//
//	computeStartIdxs(app, 0, app->vertexCount);
//	
//
//	//int* startidxsdownloaded = new int[app->cellCount];
//
//	/*for (int i = 0; i < app->cellCount; i++) {
//		startidxsdownloaded[i] = -1;
//	}*/
//	//std::fill_n(app->startIdxs, -1, app->cellCount);
//	//app->startIdxsDataupload();
//	//app->dispatchStartIdxCompute();
//	//SDL_WaitForGPUIdle(app->GPUDevice);
//	//app->downloadStartIdxs(startidxsdownloaded);
//	//app->downloadStartIdxs(app->startIdxs);
//	//SDL_WaitForGPUIdle(app->GPUDevice);
//
//	//for (int i = 0; i < app->vertexCount; i++) {
//		//std::cout << "\ni = " << i << "\nCPU start index = \n" << app->startIdxs[i] << std::endl;
//	//}
//
//	//exit(0);
//
//	//app->startIdxsDataupload();
//	SDL_WaitForGPUIdle(app->GPUDevice);
//	//SDL_WaitForGPUIdle(app->GPUDevice);
//
//
//	app->utilityDataupload();
//	/*float densities[app->vertexCount];
//	SDL_WaitForGPUIdle(app->GPUDevice);
//	for (int i = 0; i < app->vertexCount; i++) {
//		densities[i] = 1;
//	}*/
//
//
//	//app->densityDataupload(app->densities);
//	//app->predVertexDataupload();
//	//app->hashDataupload();
//	//app->startIdxsDataupload();
//	app->dispatchDensityCompute();
//	SDL_WaitForGPUIdle(app->GPUDevice);
//	
//
//	//for (int i = 0; i < app->vertexCount; i++) {
//		//std::cout << "\ni: " << i << std::endl;
//		//std::cout << "\nCPU data: " << app->startIdxs[app->hashes[i].hash] << std::endl;
//		//std::cout << "\nCPU data: " << app->hashes[i].hash << std::endl;
//		//std::cout << "\nGPU data: " << densities[i] << std::endl;
//		//std::cout << "\nCPU data: " << calculateDensity(i, &app->predVertices[i], app, &app->hashes[i], app->startIdxs) << std::endl << std::endl;
//	//}
//	//exit(0);
//	app->dispatchPressureCompute();
//	//SDL_WaitForGPUIdle(app->GPUDevice);
//	app->dispatchViscosityCompute();
//	SDL_WaitForGPUIdle(app->GPUDevice);
//
//	app->downloadData(app->vertexDensities, app->pressureForces, app->viscosityForces);
//	
//	updatePositions(
//		app,
//		mouseWorld,
//		repelParticles,
//		attractParticles
//	);
//}