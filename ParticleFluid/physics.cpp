#include "structs.hpp"
#include "physics.hpp"
#include "Application.hpp"
#include "grid.hpp"
#include <iostream>
#include <fstream>
#include <immintrin.h>
#include <vector>
#include <assert.h>

float calculateDensity(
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

VelocityVector calculatePressureForce(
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

VelocityVector calculateViscosity(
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

float calculateDensitySIMD(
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

VelocityVector calculatePressureForceSIMD(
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

VelocityVector calculateViscositySIMD(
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


//struct ListNode {
//    int val;
//    ListNode *next;
//    ListNode() : val(0), next(nullptr) {}
//    ListNode(int x) : val(x), next(nullptr) {}
//    ListNode(int x, ListNode *next) : val(x), next(next) {}
//};
// 
//class Solution {
//public:
//	ListNode* addTwoNumbers(ListNode* l1, ListNode* l2) {
//		return helper(l1, l2, 0);
//	}
//
//	ListNode* helper(ListNode* l1, ListNode* l2, int carry) {
//		static ListNode* res;
//
//		if (l1->next == nullptr && l2->next == nullptr && carry == 1) {
//			res = &ListNode(1);
//			return res;
//		}
//
//		int res_val = l1->val + l2->val + carry;
//		int mod_10 = res_val % 10;
//		int local_carry = res_val == mod_10 ? 0 : 1;
//
//		if (l1->next == nullptr && l2->next == nullptr) {
//			res = &ListNode(mod_10);
//			return res;
//		}
//		if (l1->next == nullptr && l2->next != nullptr) {
//			res = &ListNode(mod_10, helper(&ListNode(), l2->next, local_carry));
//			return res;
//		}
//		if (l1->next != nullptr && l2->next == nullptr) {
//			res = &ListNode(mod_10, helper(l1->next, &ListNode(), local_carry));
//			return res;
//		}
//		if (l1->next != nullptr && l2->next != nullptr) {
//			res = &ListNode(mod_10, helper(l1->next, l2->next, local_carry));
//			return res;
//		}
//	}
//};