#pragma once

#include "structs.h"
#include "Application.h"
#include "grid.h"
#include <iostream>
#include <fstream>
#include <immintrin.h>
#include <vector>
#include <assert.h>
#include <process.h>

static inline __m256 precise_rsqrt_ps(
	const __m256& x
) {
	__m256 approx = _mm256_rsqrt_ps(x); // 1-cycle throughput on Haswell!
	__m256 muls = _mm256_mul_ps(_mm256_mul_ps(approx, approx), x);
	return _mm256_mul_ps(_mm256_set1_ps(0.5f),
		_mm256_mul_ps(approx, _mm256_sub_ps(_mm256_set1_ps(3.0f), muls)));
}

static inline constexpr float densitySmoothing(
	const Application& app,
	const float& distance
) {
	constexpr float influenceRadius = app.influenceRadius;
	if (distance >= influenceRadius) { return 0; }

	constexpr float densityVolume = app.densityVolume;
	return (influenceRadius - distance) * (influenceRadius - distance) / densityVolume;
}

static inline __m256 densitySmoothingSIMD(
	const Application& app,
	const __m256& distance
) {
	const __m256 influenceRadius = _mm256_set1_ps(app.influenceRadius);
	const __m256 influenceRadiusSq = _mm256_set1_ps(app.influenceRadius * app.influenceRadius);

	const __m256 densityVolume = _mm256_set1_ps(app.densityVolume);

	__m256 diff = _mm256_sub_ps(influenceRadius, distance);
	__m256 diffSq = _mm256_mul_ps(diff, diff);

	return _mm256_div_ps(diffSq, densityVolume);
}

static inline __m256 densitySmoothingSIMDv2(
	const Application& app,
	const __m256& distanceSq
) {
	//__m256 influenceRadiusSq = _mm256_set1_ps(app->influenceRadius * app->influenceRadius);
	//__m256 densityVolume = _mm256_set1_ps(app->densityVolume * app->densityVolume);
	__m256 diffSq = _mm256_sub_ps(app.influenceRadiusSqVec, distanceSq);

	return _mm256_div_ps(diffSq, app.densityVolumeSqVec);
}

static inline __m256 densitySmoothingSIMDv3(
	const Application& app,
	const __m256& distanceSq
) {
	//__m256 influenceRadiusSq = _mm256_set1_ps(app->influenceRadius * app->influenceRadius);
	//__m256 densityVolume = _mm256_set1_ps(app->densityVolume * app->densityVolume);
	__m256 diffSq = _mm256_sub_ps(app.influenceRadiusSqVec, distanceSq);

	__m256 rcpDensityVolumeSqVec = app.rcpDensityVolumeSqVec;

	return _mm256_mul_ps(diffSq, rcpDensityVolumeSqVec);
}

static inline constexpr float densitySmoothingDerivative(
	const Application& app,
	const float& distance
) {
	constexpr float influenceRadius = app.influenceRadius;
	if (distance >= influenceRadius) { return 0; }

	return app.scale * (distance - influenceRadius);
}

static inline __m256 densitySmoothingDerivativeSIMD(
	const Application& app,
	const __m256& distances
) {
	const __m256 influenceRadius = _mm256_set1_ps(app.influenceRadius);
	const __m256 scale = _mm256_set1_ps(app.scale);

	return _mm256_mul_ps(scale, _mm256_sub_ps(distances, influenceRadius));
}

static inline __m256 densitySmoothingDerivativeSIMDv2(
	const Application& app,
	const __m256& distances
) {
	constexpr float influenceRadius = app.influenceRadius;
	return _mm256_mul_ps(app.scaleVec, _mm256_sub_ps(distances, _mm256_set1_ps(influenceRadius)));
}

static inline __m256 densitySmoothingDerivativeSIMDv3(
	const Application& app,
	const __m256& distancesSq
) {
	return _mm256_mul_ps(app.scaleVec, _mm256_sub_ps(distancesSq, app.influenceRadiusSqVec));
}

static inline constexpr float viscositySmoothing(
	const Application& app,
	const float& distance
) {
	constexpr float influenceRadius = app.influenceRadius;
	if (distance >= influenceRadius) { return 0; }

	constexpr float viscosityVolume = app.viscosityVolume;
	float value = influenceRadius * influenceRadius - distance * distance;
	return value * value * value / viscosityVolume;
}

static inline __m256 viscositySmoothingSIMD(
	const Application& app,
	const __m256& distances
) {
	__m256 dstSq = _mm256_mul_ps(distances, distances);
	__m256 value = _mm256_fmsub_ps(app.influenceRadiusVec, app.influenceRadiusVec, dstSq);

	return _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(value, value), value), app.viscosityVolumeVec);
}

static inline __m256 viscositySmoothingSIMDv2(
	const Application& app,
	const __m256& distancesSq
) {
	__m256 value = _mm256_sub_ps(app.influenceRadiusSqVec, distancesSq);

	return _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(value, value), value), app.viscosityVolumeVec);
}

static inline __m256 viscositySmoothingSIMDv3(
	const Application& app,
	const __m256& distancesSq
) {
	__m256 value = _mm256_sub_ps(app.influenceRadiusSqVec, distancesSq);
	__m256 rcpViscosityVolumeVec = _mm256_rcp_ps(app.viscosityVolumeVec);
	return _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(value, value), value), rcpViscosityVolumeVec);
}

static inline constexpr float convertDensityToPressure(
	const Application& app,
	const int index
) {
	//float densityError = app->vertexDensities[app->hashes[index].index] - app->targetDensity;
	//if (app.sortedVertexDensities[index] <= 0) {
	//	std::cout << "Density at index " << index << " = " << app.sortedVertexDensities[index] << std::endl;
	//	exit(1);
	//}
	float densityError = app.sortedVertexDensities[index] - app.targetDensity;
	//float pressure = std::fmax(0.0f, pressureMultiplier * densityError);
	float pressure = app.pressureMultiplier * densityError;
	return pressure;
}

static inline constexpr float convertDensityToPressureSIMD(
	const Application& app,
	const int& index
) {
	float densityError = app.vertexDensities[index] - app.targetDensity;
	//float pressure = std::fmax(0.0f, pressureMultiplier * densityError);
	float pressure = app.pressureMultiplier * densityError;
	return pressure;
}

static inline float calculateDensity(
	Application* app,
	int idx
) {
	int index = app->hashes[idx].index;
	//int index = idx;

	float density = 0.0f;
	constexpr int64_t gridDivisor = app->gridDivisor;
	constexpr float scalar = (2.0f / gridDivisor);
	constexpr float mass = 1.0f;

	constexpr float infRadiusSq = app->influenceRadius * app->influenceRadius;

	float refVertexX = app->predVerticesX[index];
	float refVertexY = app->predVerticesY[index];
	float refVertexZ = app->predVerticesZ[index];

	//PositionVector refVertex = app->predVertices[index];

	for (int i = 0; i < 27; i++) {

		int neighborHash = app->cellData[idx].hashes[i];
		int startIdx = app->startIdxs[neighborHash];

		if (startIdx < 0) {
			continue;
		}

		for (int i = startIdx; i < app->vertexCount && app->hashes[i].hash == neighborHash; i++) {
			int particleIndex = app->hashes[i].index;
			//int particleIndex = i;

			float deltax = refVertexX - app->verticesX[particleIndex];
			float deltay = refVertexY - app->verticesY[particleIndex];
			float deltaz = refVertexZ - app->verticesZ[particleIndex];
					
			/*PositionVector point = app->predVertices[particleIndex];

			float deltax = refVertex.x - point.x;
			float deltay = refVertex.y - point.y;
			float deltaz = refVertex.z - point.z;*/

			float dstSq = (deltax) * (deltax)+(deltay) * (deltay)+(deltaz) * (deltaz);

			if (dstSq > infRadiusSq) {
				continue;
			}

			float dst = std::sqrt(dstSq);

			float influence = densitySmoothing(*app, dst);
			density += mass * influence;
		}
	}
	//std::cout << density << std::endl;
	return density;
}

static inline VelocityVector calculatePressureForce(
	Application* app,
	int idx
) {
	float xGradient = 0.0f;
	float yGradient = 0.0f;
	float zGradient = 0.0f;

	constexpr int64_t gridDivisor = app->gridDivisor;
	constexpr float radiusSq = app->influenceRadius * app->influenceRadius;
	constexpr float scalar = (2.0f / gridDivisor);

	int index = app->hashes[idx].index;
	//int index = idx;

	float refVertexX = app->predVerticesX[index];
	float refVertexY = app->predVerticesY[index];
	float refVertexZ = app->predVerticesZ[index];

	//PositionVector refVertex = app->predVertices[index];

	for (int i = 0; i < 27; i++) {

		int neighborHash = app->cellData[idx].hashes[i];
		int startIdx = app->startIdxs[neighborHash];

		if (startIdx < 0) {
			continue;
		}
		// Debug bruteforce

		//for (int i = 0; i < app->vCount; i++) {
		for (int i = startIdx; i < app->vertexCount && app->hashes[i].hash == neighborHash; i++) {
			int particleIndex = app->hashes[i].index;
			//int particleIndex = i;

			float deltax = refVertexX - app->verticesX[particleIndex];
			float deltay = refVertexY - app->verticesY[particleIndex];
			float deltaz = refVertexZ - app->verticesZ[particleIndex];

			float dstSq = (deltax) * (deltax)+(deltay) * (deltay)+(deltaz) * (deltaz);

			if (dstSq > radiusSq) {
				continue;
			}

			if (index == particleIndex) {
				continue;
			}
					
			float density = app->vertexDensities[particleIndex];
			if (density <= 0.000001f) {
				continue;
			}

			float dst = std::sqrt(dstSq);

			float dir[3] = { 0.0f, 0.0f, 0.0f };
					
			if (dst <= 0.0f) {
				for (short i = 0; i < 2; i++) {
					dir[i] += app->randZeroToOne() / 2000.0f;
				}
				//continue;
			}
			else {
				dir[0] = (deltax) / dst;
				dir[1] = (deltay) / dst;
				dir[2] = (deltaz) / dst;
			}

			float influence = densitySmoothingDerivative(*app, dst);

			float mass = app->properties[particleIndex].mass;

			float pressureA = app->vertexPressures[index];
			float pressureB = app->vertexPressures[particleIndex];
			float sharedPressure = (pressureA + pressureB) / 2;
					
			xGradient -= sharedPressure * dir[0] * influence * mass / density;
			yGradient -= sharedPressure * dir[1] * influence * mass / density;
			zGradient -= sharedPressure * dir[2] * influence * mass / density;
		}
	}
	return { xGradient, yGradient, zGradient };
}

static inline VelocityVector calculateViscosity(
	Application* app,
	int idx
) {
	float xGradient = 0.0f;
	float yGradient = 0.0f;
	float zGradient = 0.0f;

	constexpr int64_t gridDivisor = app->gridDivisor;
	constexpr float radiusSq = app->influenceRadius * app->influenceRadius;
	constexpr float scalar = (2.0f / gridDivisor);
	float viscosityForce = app->viscosityForce;

	int index = app->hashes[idx].index;
	//int index = idx;

	float refVertexX = app->predVerticesX[index];
	float refVertexY = app->predVerticesY[index];
	float refVertexZ = app->predVerticesZ[index];

	//PositionVector refVertex = app->predVertices[index];

	float refVeloX = app->velocitiesX[index];
	float refVeloY = app->velocitiesY[index];
	float refVeloZ = app->velocitiesZ[index];

	//VelocityVector refVelocity = app->velocities[index];

	for (int i = 0; i < 27; i++) {

		int neighborHash = app->cellData[idx].hashes[i];
		int startIdx = app->startIdxs[neighborHash];

		if (startIdx < 0) {
			continue;
		}

		// Debug bruteforce
		// for (int particleIndex = 0; particleIndex < app->vCount; particleIndex++) {
		for (int i = startIdx; i < app->vertexCount && app->hashes[i].hash == neighborHash; i++) {
			int particleIndex = app->hashes[i].index;
			//int particleIndex = i;

			float deltax = refVertexX - app->verticesX[particleIndex];
			float deltay = refVertexY - app->verticesY[particleIndex];
			float deltaz = refVertexZ - app->verticesZ[particleIndex];

			float dstSq = (deltax) * (deltax)+(deltay) * (deltay)+(deltaz) * (deltaz);

			if (dstSq > radiusSq) {
				continue;
			}

			if (index == particleIndex) {
				continue;
			}

			float density = app->vertexDensities[particleIndex];
			if (density <= 0.000001f) {
				continue;
			}

			float pVeloX = app->velocitiesX[particleIndex];
			float pVeloY = app->velocitiesY[particleIndex];
			float pVeloZ = app->velocitiesZ[particleIndex];

			float dst = std::sqrt(dstSq);

			if (dst <= 0.009f) {
				/*xGradient += app->randZeroToOne() / 1000.0f;
				yGradient += app->randZeroToOne() / 1000.0f;
				zGradient += app->randZeroToOne() / 1000.0f;*/
				continue;
			}

			float influence = viscositySmoothing(*app, dst);
			float influenceFactor = influence * viscosityForce;

			xGradient -= (refVeloX - pVeloX) * influenceFactor;
			yGradient -= (refVeloY - pVeloY) * influenceFactor;
			zGradient -= (refVeloZ - pVeloZ) * influenceFactor;
		}
	}
	return { xGradient, yGradient, zGradient };
}

//void windTunnelParticleReset(int i, Application* app, PositionVector* pos, VelocityVector* velo);

static inline VelocityVector calculateDensityGradient(int index, PositionVector* vertex, Application* app, float divisor, float influenceRadius, HashEntry* hashes, int* startIdxs) {
	if (app->debug) {
		std::cout << "Computing density gradient:" << std::endl;
	}
	const float stepSize = 0.001f;

	PositionVector vertexXCpy = {};
	vertexXCpy.x = vertex->x + vertex->x * stepSize;
	vertexXCpy.y = vertex->y;
	vertexXCpy.z = vertex->z;
	float deltaX = calculateDensity(app, index) - app->properties[index].density;

	PositionVector vertexYCpy = *vertex;
	vertexXCpy.x = vertex->x;
	vertexYCpy.y = vertex->y + vertex->y * stepSize;
	vertexYCpy.z = vertex->z;
	float deltaY = calculateDensity(app, index) - app->properties[index].density;

	return { (deltaX / stepSize), (deltaY / stepSize) , 0.0f };
}

static inline float hsum_256_ps(
	const __m256& v
) {
	// Extract high 128-bit lane and add to low 128-bit lane
	__m128 vlow = _mm256_castps256_ps128(v);
	__m128 vhigh = _mm256_extractf128_ps(v, 1);
	__m128 v128 = _mm_add_ps(vlow, vhigh);

	// Collapsing 4 lanes to 2
	__m128 shuf = _mm_shuffle_ps(v128, v128, _MM_SHUFFLE(2, 3, 0, 1));
	__m128 sums = _mm_add_ps(v128, shuf);

	// Collapsing 2 lanes to 1
	shuf = _mm_movehl_ps(shuf, sums);
	sums = _mm_add_ss(sums, shuf);

	return _mm_cvtss_f32(sums);
}

static inline float calculateDensitySIMD(
	Application* app,
	int idx
) {
	//int index = app->hashes[idx].index;
	int index = idx;

	float density = 0.0f;
	constexpr float mass = 1.0f;
	constexpr int64_t gridDivisor = app->gridDivisor;
	constexpr float scalar = (2.0f / gridDivisor);

	constexpr float infRadiusSq = app->influenceRadius * app->influenceRadius;

	__m256 infRadiusSqVec = _mm256_set1_ps(infRadiusSq);
	__m256 zeros = _mm256_setzero_ps();
	__m256 masses = _mm256_set1_ps(mass);

	float refVertexX = app->sortedPredVerticesX[index];
	float refVertexY = app->sortedPredVerticesY[index];
	float refVertexZ = app->sortedPredVerticesZ[index];

	__m256 refXs = _mm256_set1_ps(refVertexX);
	__m256 refYs = _mm256_set1_ps(refVertexY);
	__m256 refZs = _mm256_set1_ps(refVertexZ);

	__m256 acc = _mm256_set1_ps(0.0f);

	for (int i = 0; i < 27; i++) {

		int neighborHash = app->cellData[idx].hashes[i];
		int startIdx = app->startIdxs[neighborHash];

		[[unlikely]] if (startIdx < 0) {
			continue;
		}

		__m256i refHash = _mm256_set1_epi32(neighborHash);

		for (int i = startIdx; i < app->vertexCount && app->hashes[i].hash == neighborHash; i += app->SIMDFactor) {
			int particleIndex = i;
			//app->hashes[i].index;

			//__m256i particleIndices = _mm256_setr_epi32(i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7);

			__m256i rawInts = _mm256_load_si256(reinterpret_cast<const __m256i*>(&app->hashValues[particleIndex]));

			__m256 particleHashes = _mm256_cvtepi32_ps(rawInts);

			__m256 hashSkip = _mm256_cmp_ps(_mm256_cvtepi32_ps(refHash), particleHashes, _CMP_EQ_OQ);

			__m256 xs = _mm256_load_ps(&app->sortedVerticesX[i]);
			__m256 ys = _mm256_load_ps(&app->sortedVerticesY[i]);
			__m256 zs = _mm256_load_ps(&app->sortedVerticesZ[i]);

			__m256 deltaXs = _mm256_sub_ps(refXs, xs);
			__m256 deltaYs = _mm256_sub_ps(refYs, ys);
			__m256 deltaZs = _mm256_sub_ps(refZs, zs);

			__m256 deltaSquaredXs = _mm256_mul_ps(deltaXs, deltaXs);
			__m256 deltaSquaredYs = _mm256_mul_ps(deltaYs, deltaYs);
			__m256 deltaSquaredZs = _mm256_mul_ps(deltaZs, deltaZs);

			__m256 dstSquared = _mm256_add_ps(_mm256_add_ps(deltaSquaredXs, deltaSquaredYs), deltaSquaredZs);

			__m256 cmpMask = _mm256_cmp_ps(dstSquared, infRadiusSqVec, _CMP_LE_OS);

			// Set values that dont pass cmp to 0

			__m256 dst = _mm256_sqrt_ps(dstSquared);

			//__m256 rsqrt = _mm256_rsqrt_ps(dstSquared);

			//__m256 dst = _mm256_mul_ps(dstSquared, rsqrt);

			__m256 influence = densitySmoothingSIMD(*app, dst);

			__m256 densities = _mm256_mul_ps(masses, influence);

			__m256 intRes = _mm256_blendv_ps(zeros, densities, hashSkip);

			__m256 result = _mm256_blendv_ps(zeros, intRes, cmpMask);

			acc = _mm256_add_ps(acc, result);
		}
	}
	density += hsum_256_ps(acc);

	return density;
}

static inline VelocityVector calculatePressureForceSIMD(
	Application* app,
	int idx
) {
	float xGradient = 0.0f;
	float yGradient = 0.0f;
	float zGradient = 0.0f;

	constexpr int64_t gridDivisor = app->gridDivisor;
	constexpr float scalar = (2.0f / gridDivisor);

	//int index = app->hashes[idx].index;
	int index = idx;

	float refVertexX = app->sortedPredVerticesX[index];
	float refVertexY = app->sortedPredVerticesY[index];
	float refVertexZ = app->sortedPredVerticesZ[index];

	float pressureA = app->sortedVertexPressures[index];

	constexpr float infRadiusSq = app->influenceRadius * app->influenceRadius;

	__m256 infRadiusSqVec = _mm256_set1_ps(infRadiusSq);

	__m256 zeros = _mm256_setzero_ps();
	__m256 masses = _mm256_set1_ps(1.0f);
	__m256 twos = _mm256_set1_ps(2.0f);
	__m256 epsilon = _mm256_set1_ps(app->epsilon);

	__m256i indices = _mm256_set1_epi32(index);

	__m256 dirbase = _mm256_set1_ps(0.0001f);

	__m256 pressuresA = _mm256_set1_ps(pressureA);

	__m256 refXs = _mm256_set1_ps(refVertexX);
	__m256 refYs = _mm256_set1_ps(refVertexY);
	__m256 refZs = _mm256_set1_ps(refVertexZ);

	__m256 xAcc = _mm256_set1_ps(0.0f);
	__m256 yAcc = _mm256_set1_ps(0.0f);
	__m256 zAcc = _mm256_set1_ps(0.0f);

	for (int i = 0; i < 27; i++) {

		int neighborHash = app->cellData[idx].hashes[i];
		int startIdx = app->startIdxs[neighborHash];

		[[unlikely]] if (startIdx < 0) {
			continue;
		}
				
		__m256i refHash = _mm256_set1_epi32(neighborHash);

		for (int i = startIdx; i < app->vertexCount && app->hashes[i].hash == neighborHash; i += app->SIMDFactor) {
			int particleIndex = i;

			__m256i particleIndices = _mm256_setr_epi32(i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7);

			__m256i rawInts = _mm256_load_si256(reinterpret_cast<const __m256i*>(&app->hashValues[particleIndex]));

			__m256 particleHashes = _mm256_cvtepi32_ps(rawInts);

			__m256 hashSkip = _mm256_cmp_ps(_mm256_cvtepi32_ps(refHash), particleHashes, _CMP_EQ_OQ);

			__m256 xs = _mm256_load_ps(&app->sortedPredVerticesX[particleIndex]);
			__m256 ys = _mm256_load_ps(&app->sortedPredVerticesY[particleIndex]);
			__m256 zs = _mm256_load_ps(&app->sortedPredVerticesZ[particleIndex]);

			__m256 deltaXs = _mm256_sub_ps(refXs, xs);
			__m256 deltaYs = _mm256_sub_ps(refYs, ys);
			__m256 deltaZs = _mm256_sub_ps(refZs, zs);

			__m256 deltaSquaredXs = _mm256_mul_ps(deltaXs, deltaXs);
			__m256 deltaSquaredYs = _mm256_mul_ps(deltaYs, deltaYs);
			__m256 deltaSquaredZs = _mm256_mul_ps(deltaZs, deltaZs);

			__m256 dstSquared = _mm256_add_ps(_mm256_add_ps(deltaSquaredXs, deltaSquaredYs), deltaSquaredZs);
			
			__m256 dst = _mm256_sqrt_ps(dstSquared);

			//__m256 rsqrt = _mm256_rsqrt_ps(dstSquared);

			//__m256 dst = _mm256_mul_ps(dstSquared, rsqrt);

			__m256 densities = _mm256_load_ps(&app->sortedVertexDensities[i]);

			// Ensure no division by 0
			__m256 zeroDstSkip = _mm256_cmp_ps(dst, zeros, _CMP_EQ_OQ);
			__m256 safeDivisor = _mm256_blendv_ps(dst, _mm256_set1_ps(1.0f), zeroDstSkip);

			__m256 rawDivX = _mm256_div_ps(deltaXs, safeDivisor);
			__m256 rawDivY = _mm256_div_ps(deltaYs, safeDivisor);
			__m256 rawDivZ = _mm256_div_ps(deltaZs, safeDivisor);

			__m256 dirXs = _mm256_blendv_ps(rawDivX, dirbase, zeroDstSkip);
			__m256 dirYs = _mm256_blendv_ps(rawDivY, dirbase, zeroDstSkip);
			__m256 dirZs = _mm256_blendv_ps(rawDivZ, dirbase, zeroDstSkip);

			__m256 influences = densitySmoothingDerivativeSIMD(*app, dst);

			__m256 pressuresB = _mm256_load_ps(&app->sortedVertexPressures[particleIndex]);

			__m256 pressureSum = _mm256_add_ps(pressuresA, pressuresB);
			__m256 pressureAvg = _mm256_div_ps(pressureSum, twos);

			__m256 xGradients = _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(pressureAvg, dirXs), influences), masses), densities);
			__m256 yGradients = _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(pressureAvg, dirYs), influences), masses), densities);
			__m256 zGradients = _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(pressureAvg, dirZs), influences), masses), densities);

			__m256 notSameParticle = _mm256_cmp_ps(_mm256_cvtepi32_ps(indices), _mm256_cvtepi32_ps(particleIndices), _CMP_NEQ_OQ);
			__m256 dstSkip = _mm256_cmp_ps(dstSquared, infRadiusSqVec, 1);
			__m256 densitySkip = _mm256_cmp_ps(epsilon, densities, 1);

			// Apply skips
			__m256 masterMask = _mm256_and_ps(_mm256_and_ps(_mm256_and_ps(dstSkip, densitySkip), notSameParticle), hashSkip);

			__m256 xGradientsSkipped = _mm256_and_ps(xGradients, masterMask);
			__m256 yGradientsSkipped = _mm256_and_ps(yGradients, masterMask);
			__m256 zGradientsSkipped = _mm256_and_ps(zGradients, masterMask);

			xAcc = _mm256_add_ps(xAcc, xGradientsSkipped);
			yAcc = _mm256_add_ps(yAcc, yGradientsSkipped);
			zAcc = _mm256_add_ps(zAcc, zGradientsSkipped);
		}
	}

	xGradient -= hsum_256_ps(xAcc);
	yGradient -= hsum_256_ps(yAcc);
	zGradient -= hsum_256_ps(zAcc);

	return { xGradient, yGradient, zGradient };
}

static inline VelocityVector calculateViscositySIMD(
	Application* app,
	int idx
) {
	float xGradient = 0.0f;
	float yGradient = 0.0f;
	float zGradient = 0.0f;

	constexpr int64_t gridDivisor = app->gridDivisor;
	constexpr float radiusSq = app->influenceRadius * app->influenceRadius;
	constexpr float scalar = (2.0f / gridDivisor);
	float viscosityForce = app->viscosityForce;

	//int index = app->hashes[idx].index;
	int index = idx;

	float refVertexX = app->sortedPredVerticesX[index];
	float refVertexY = app->sortedPredVerticesY[index];
	float refVertexZ = app->sortedPredVerticesZ[index];

	float refVelocityX = app->sortedVelocitiesX[index];
	float refVelocityY = app->sortedVelocitiesY[index];
	float refVelocityZ = app->sortedVelocitiesZ[index];

	constexpr float infRadiusSq = app->influenceRadius * app->influenceRadius;

	__m256 infRadiusSqVec = _mm256_set1_ps(infRadiusSq);

	__m256 epsilon = _mm256_set1_ps(app->epsilon);

	__m256 masses = _mm256_set1_ps(1.0f);

	__m256 zeros = _mm256_setzero_ps();

	__m256i indices = _mm256_set1_epi32(index);

	__m256 dirbase = _mm256_set1_ps(0.001f);

	__m256 refXs = _mm256_set1_ps(refVertexX);
	__m256 refYs = _mm256_set1_ps(refVertexY);
	__m256 refZs = _mm256_set1_ps(refVertexZ);

	__m256 refVelocityXs = _mm256_set1_ps(refVelocityX);
	__m256 refVelocityYs = _mm256_set1_ps(refVelocityY);
	__m256 refVelocityZs = _mm256_set1_ps(refVelocityZ);

	__m256 xAcc = _mm256_set1_ps(0.0f);
	__m256 yAcc = _mm256_set1_ps(0.0f);
	__m256 zAcc = _mm256_set1_ps(0.0f);

	for (int i = 0; i < 27; i++) {
		int neighborHash = app->cellData[idx].hashes[i];
		int startIdx = app->startIdxs[neighborHash];

		[[unlikely]] if (startIdx < 0) {
			continue;
		}

		__m256i refHash = _mm256_set1_epi32(neighborHash);

		// Debug bruteforce
		// for (int particleIndex = 0; particleIndex < app->vCount; particleIndex++) {
		for (int i = startIdx; i < app->vertexCount && app->hashes[i].hash == neighborHash; i += app->SIMDFactor) {
			//int particleIndex = app->hashes[i].index;
			int particleIndex = i;

			__m256i particleIndices = _mm256_setr_epi32(i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7);

			__m256i rawInts = _mm256_load_si256(reinterpret_cast<const __m256i*>(&app->hashValues[particleIndex]));

			__m256 particleHashes = _mm256_cvtepi32_ps(rawInts);

			__m256 hashSkip = _mm256_cmp_ps(_mm256_cvtepi32_ps(refHash), particleHashes, _CMP_EQ_OQ);

			__m256 xs = _mm256_load_ps(&app->sortedPredVerticesX[particleIndex]);
			__m256 ys = _mm256_load_ps(&app->sortedPredVerticesY[particleIndex]);
			__m256 zs = _mm256_load_ps(&app->sortedPredVerticesZ[particleIndex]);

			__m256 deltaXs = _mm256_sub_ps(refXs, xs);
			__m256 deltaYs = _mm256_sub_ps(refYs, ys);
			__m256 deltaZs = _mm256_sub_ps(refZs, zs);

			__m256 deltaSquaredXs = _mm256_mul_ps(deltaXs, deltaXs);
			__m256 deltaSquaredYs = _mm256_mul_ps(deltaYs, deltaYs);
			__m256 deltaSquaredZs = _mm256_mul_ps(deltaZs, deltaZs);

			__m256 dstSquared = _mm256_add_ps(_mm256_add_ps(deltaSquaredXs, deltaSquaredYs), deltaSquaredZs);
			
			__m256 dst = _mm256_sqrt_ps(dstSquared);

			//__m256 rsqrt = _mm256_rsqrt_ps(dstSquared);

			//__m256 dst = _mm256_mul_ps(dstSquared, rsqrt);

			__m256 densities = _mm256_load_ps(&app->sortedVertexDensities[i]);

			// Ensure no division by 0
			__m256 zeroDstSkip = _mm256_cmp_ps(dst, zeros, _CMP_EQ_OQ);

			__m256 pVelocityXs = _mm256_load_ps(&app->sortedVelocitiesX[particleIndex]);
			__m256 pVelocityYs = _mm256_load_ps(&app->sortedVelocitiesY[particleIndex]);
			__m256 pVelocityZs = _mm256_load_ps(&app->sortedVelocitiesZ[particleIndex]);

			__m256 notSameParticle = _mm256_cmp_ps(_mm256_cvtepi32_ps(indices), _mm256_cvtepi32_ps(particleIndices), _CMP_NEQ_OQ);
			__m256 dstSkip = _mm256_cmp_ps(dstSquared, infRadiusSqVec, _CMP_LE_OS);
			__m256 densitySkip = _mm256_cmp_ps(epsilon, densities, 1);

			__m256 influences = viscositySmoothingSIMD(*app, dst);

			__m256 influenceFactors = _mm256_mul_ps(influences, _mm256_set1_ps(viscosityForce));

			__m256 xGradients = _mm256_mul_ps(_mm256_sub_ps(pVelocityXs, refVelocityXs), influenceFactors);
			__m256 yGradients = _mm256_mul_ps(_mm256_sub_ps(pVelocityYs, refVelocityYs), influenceFactors);
			__m256 zGradients = _mm256_mul_ps(_mm256_sub_ps(pVelocityZs, refVelocityZs), influenceFactors);

			__m256 masterMask = _mm256_and_ps(_mm256_and_ps(_mm256_and_ps(dstSkip, densitySkip), notSameParticle), hashSkip);

			__m256 xGradientsSkipped = _mm256_and_ps(xGradients, masterMask);
			__m256 yGradientsSkipped = _mm256_and_ps(yGradients, masterMask);
			__m256 zGradientsSkipped = _mm256_and_ps(zGradients, masterMask);

			xAcc = _mm256_add_ps(xAcc, xGradientsSkipped);
			yAcc = _mm256_add_ps(yAcc, yGradientsSkipped);
			zAcc = _mm256_add_ps(zAcc, zGradientsSkipped);
		}
	}
	xGradient -= hsum_256_ps(xAcc);
	yGradient -= hsum_256_ps(yAcc);
	zGradient -= hsum_256_ps(zAcc);
	return { xGradient, yGradient, zGradient };
}


static inline __m256 calculateDensitySIMDv2(
	const Application& app,
	const __m256& dst,
	const __m256& cmpMask,
	const __m256& hashSkip,
	const __m256& zeros,
	const __m256& masses
) {
	__m256 influence = densitySmoothingSIMD(app, dst);

	__m256 densities = _mm256_mul_ps(masses, influence);

	__m256 intRes = _mm256_blendv_ps(zeros, densities, hashSkip);

	return _mm256_blendv_ps(zeros, intRes, cmpMask);
}

static inline __m256 calculateDensitySIMDv3(
	const Application& app,
	const __m256& dstSq,
	const __m256& masterMask,
	const __m256& zeros,
	const __m256& masses
) {
	__m256 influence = densitySmoothingSIMDv2(app, dstSq);

	__m256 densities = _mm256_mul_ps(masses, influence);

	return _mm256_blendv_ps(zeros, densities, masterMask);
}

static inline __m256 calculateDensitySIMDv4(
	const Application& app,
	const __m256& dstSq,
	const __m256& masterMask,
	const __m256& zeros,
	const __m256& masses
) {
	__m256 influence = densitySmoothingSIMDv3(app, dstSq);

	__m256 densities = _mm256_mul_ps(masses, influence);

	return _mm256_blendv_ps(zeros, densities, masterMask);
}

static inline VelocityVectorsSIMD calculatePressureForceSIMDv2(
	const Application& app,
	const __m256& pressureAvg,
	const __m256& densities,
	const __m256& dirXs,
	const __m256& dirYs,
	const __m256& dirZs,
	const __m256& dst,
	const __m256& masterMask,
	const __m256& masses
) {
	__m256 influences = densitySmoothingDerivativeSIMDv2(app, dst);

	__m256 finalFactor = _mm256_mul_ps(_mm256_mul_ps(pressureAvg, influences), masses);

	__m256 xGradients = _mm256_div_ps(_mm256_mul_ps(finalFactor, dirXs), densities);
	__m256 yGradients = _mm256_div_ps(_mm256_mul_ps(finalFactor, dirYs), densities);
	__m256 zGradients = _mm256_div_ps(_mm256_mul_ps(finalFactor, dirZs), densities);

	__m256 xGradientsSkipped = _mm256_and_ps(xGradients, masterMask);
	__m256 yGradientsSkipped = _mm256_and_ps(yGradients, masterMask);
	__m256 zGradientsSkipped = _mm256_and_ps(zGradients, masterMask);

	return { xGradientsSkipped, yGradientsSkipped, zGradientsSkipped };
}

static inline VelocityVectorsSIMD calculatePressureForceSIMDv3(
	const Application& app,
	const __m256 pressureAvg,
	const __m256 densities,
	const __m256 dirXs,
	const __m256 dirYs,
	const __m256 dirZs,
	const __m256 dst,
	const __m256 masterMask
) {
	__m256 influences = densitySmoothingDerivativeSIMDv2(app, dst);

	__m256 finalFactor = _mm256_mul_ps(_mm256_mul_ps(pressureAvg, influences), app.masses);

	__m256 rcpDensity = _mm256_rcp_ps(densities);

	__m256 xGradients = _mm256_mul_ps(_mm256_mul_ps(finalFactor, dirXs), rcpDensity);
	__m256 yGradients = _mm256_mul_ps(_mm256_mul_ps(finalFactor, dirYs), rcpDensity);
	__m256 zGradients = _mm256_mul_ps(_mm256_mul_ps(finalFactor, dirZs), rcpDensity);

	__m256 xGradientsSkipped = _mm256_and_ps(xGradients, masterMask);
	__m256 yGradientsSkipped = _mm256_and_ps(yGradients, masterMask);
	__m256 zGradientsSkipped = _mm256_and_ps(zGradients, masterMask);

	return { xGradientsSkipped, yGradientsSkipped, zGradientsSkipped };
}

static inline VelocityVectorsSIMD calculateViscositySIMDv2(
	const Application& app,
	const __m256& dst,
	const __m256& masterMask,
	const __m256& refVelocityXs,
	const __m256& refVelocityYs,
	const __m256& refVelocityZs,
	const __m256& pVelocityXs,
	const __m256& pVelocityYs,
	const __m256& pVelocityZs
) {
	__m256 influences = viscositySmoothingSIMDv2(app, dst);

	__m256 influenceFactors = _mm256_mul_ps(influences, _mm256_set1_ps(app.viscosityForce));

	__m256 xGradients = _mm256_mul_ps(_mm256_sub_ps(pVelocityXs, refVelocityXs), influenceFactors);
	__m256 yGradients = _mm256_mul_ps(_mm256_sub_ps(pVelocityYs, refVelocityYs), influenceFactors);
	__m256 zGradients = _mm256_mul_ps(_mm256_sub_ps(pVelocityZs, refVelocityZs), influenceFactors);

	__m256 xGradientsSkipped = _mm256_and_ps(xGradients, masterMask);
	__m256 yGradientsSkipped = _mm256_and_ps(yGradients, masterMask);
	__m256 zGradientsSkipped = _mm256_and_ps(zGradients, masterMask);

	return { xGradientsSkipped, yGradientsSkipped, zGradientsSkipped };
}

static inline VelocityVectorsSIMD calculateViscositySIMDv3(
	const Application& app,
	const __m256& dst,
	const __m256& masterMask,
	const __m256& refVelocityXs,
	const __m256& refVelocityYs,
	const __m256& refVelocityZs,
	const __m256& pVelocityXs,
	const __m256& pVelocityYs,
	const __m256& pVelocityZs
) {
	__m256 influences = viscositySmoothingSIMDv3(app, dst);

	__m256 influenceFactors = _mm256_mul_ps(influences, _mm256_set1_ps(app.viscosityForce));

	__m256 xGradients = _mm256_mul_ps(_mm256_sub_ps(pVelocityXs, refVelocityXs), influenceFactors);
	__m256 yGradients = _mm256_mul_ps(_mm256_sub_ps(pVelocityYs, refVelocityYs), influenceFactors);
	__m256 zGradients = _mm256_mul_ps(_mm256_sub_ps(pVelocityZs, refVelocityZs), influenceFactors);

	__m256 xGradientsSkipped = _mm256_and_ps(xGradients, masterMask);
	__m256 yGradientsSkipped = _mm256_and_ps(yGradients, masterMask);
	__m256 zGradientsSkipped = _mm256_and_ps(zGradients, masterMask);

	return { xGradientsSkipped, yGradientsSkipped, zGradientsSkipped };
}

