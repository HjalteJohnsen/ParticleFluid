#pragma once

#ifndef PARTICLES_H

#define PARTICLES_H

#include <vector>
#include <iostream>
#include <fstream>
#include <string>
#include <algorithm>
#include <execution>
#include <chrono>
#include <assert.h>
#include <cstdlib>
#include <chrono>
#include "structs.hpp"
#include "threading.hpp"
#include "physics.hpp"
#include "Application.hpp"
#include "grid.hpp"
//#include "multithread.h"
#include "multithreadNew.hpp"
#include "position.hpp"

void updateDensitiesSIMD(
	const Application& app,
	const int& i_start,
	const int& i_end,
	float* workingFloatArray
) {
	for (int particleIndex = i_start; particleIndex <= i_end; particleIndex++) {
		__m256 dRefAcc = _mm256_set1_ps(0.0f);

		__m256 refXs = _mm256_set1_ps(app.sortedPredVerticesX[particleIndex]);
		__m256 refYs = _mm256_set1_ps(app.sortedPredVerticesY[particleIndex]);
		__m256 refZs = _mm256_set1_ps(app.sortedPredVerticesZ[particleIndex]);

		for (int k = 0; k < 27; k++) {
			int startIdx = app.cellData[particleIndex].startIdxs[k];
			int endIdx = app.cellData[particleIndex].endIdxs[k];
			
			int acc = 0;

			__m256i endIndex = _mm256_set1_epi32(endIdx);

			for (int l = startIdx + acc; l <= endIdx; l += app.SIMDFactor) {
				//if (particleIndex == 57) {
				//	printf("hi");
				//}
				__m256i particleIndices = _mm256_add_epi32(_mm256_set1_epi32(l), app.SIMDindices);

				__m256i temp_mask1 = _mm256_cmpgt_epi32(endIndex, particleIndices);
				__m256i temp_mask2 = _mm256_cmpeq_epi32(endIndex, particleIndices);
				
				__m256i mask = _mm256_or_si256(temp_mask1, temp_mask2);
				//mask = temp_mask1;

				__m256 xs = _mm256_maskload_ps(&app.sortedPredVerticesX[l], mask);
				__m256 ys = _mm256_maskload_ps(&app.sortedPredVerticesY[l], mask);
				__m256 zs = _mm256_maskload_ps(&app.sortedPredVerticesZ[l], mask);

				__m256 deltaXs = _mm256_sub_ps(refXs, xs);
				__m256 deltaYs = _mm256_sub_ps(refYs, ys);
				__m256 deltaZs = _mm256_sub_ps(refZs, zs);

				__m256 deltaSquaredXs = _mm256_mul_ps(deltaXs, deltaXs);
				__m256 deltaSquaredYs = _mm256_mul_ps(deltaYs, deltaYs);
				__m256 deltaSquaredZs = _mm256_mul_ps(deltaZs, deltaZs);

				__m256 dstSquared = _mm256_add_ps(_mm256_add_ps(deltaSquaredXs, deltaSquaredYs), deltaSquaredZs);

				//__m256 cmpMask = _mm256_set1_ps(1.0f);
				//__m256 cmpMask = _mm256_cmp_ps(dstSquared, app.influenceRadiusSqVec, _CMP_LE_OQ);
				__m256 cmpMask = _mm256_and_ps(_mm256_cmp_ps(dstSquared, app.influenceRadiusSqVec, _CMP_LE_OQ), _mm256_cvtepi32_ps(mask));
				
				__m256 densities = calculateDensitySIMDv4(app, dstSquared, cmpMask, app.zeros, app.masses);
				//__m256 densities = calculateDensitySIMDv4(app, dstSquared, _mm256_cvtepi32_ps(mask), app.zeros, app.masses);
			
				// SIMD impl
				//if (app.multithread) {
				//	_mm256_maskstore_ps(&workingFloatArray[l], mask, _mm256_add_ps(_mm256_maskload_ps(&workingFloatArray[l], mask), densities));
				//}
				//else {
				//	_mm256_maskstore_ps(&app.sortedVertexDensities[l], mask, _mm256_add_ps(_mm256_maskload_ps(&app.sortedVertexDensities[l], mask), densities));
				//}				
				//_mm256_maskstore_ps(&workingFloatArray[l], _mm256_cvtps_epi32(cmpMask), _mm256_add_ps(_mm256_maskload_ps(&workingFloatArray[l], _mm256_cvtps_epi32(cmpMask)), densities));
				//acc++;

				dRefAcc = _mm256_add_ps(dRefAcc, densities);
			}
		}

		// Scalar impl
		app.sortedVertexDensities[particleIndex] = hsum_256_ps(dRefAcc);
		//printf("Particle Index: %i Density: %f \n", particleIndex, hsum_256_ps(dRefAcc));
	}
	//exit(0);
}

void updateGradientVectorsSIMD(
	const Application& app,
	const int i_start,
	const int i_end,
	float* workingFloatArray
) {
	const __m256 ones = _mm256_set1_ps(1.0f);

	const __m256 half = _mm256_set1_ps(0.5f);

	const float offsetVal = 3.0;

	//VelocityVectorsSIMD* pAccS = new VelocityVectorsSIMD[pNum];
	//VelocityVectorsSIMD* vAccS = new VelocityVectorsSIMD[pNum];

	thread_local VelocityVectorsSIMD pAcc;
	thread_local VelocityVectorsSIMD vAcc;

	for (int particleIndex = i_start; particleIndex <= i_end && particleIndex < app.particleCount; particleIndex++) {

		pAcc.x = _mm256_set1_ps(0.0f);
		pAcc.y = _mm256_set1_ps(0.0f);
		pAcc.z = _mm256_set1_ps(0.0f);

		vAcc.x = _mm256_set1_ps(0.0f);
		vAcc.y = _mm256_set1_ps(0.0f);
		vAcc.z = _mm256_set1_ps(0.0f);

		__m256i indices = _mm256_set1_epi32(particleIndex);

		__m256 refXs = _mm256_set1_ps(app.sortedPredVerticesX[particleIndex]);
		__m256 refYs = _mm256_set1_ps(app.sortedPredVerticesY[particleIndex]);
		__m256 refZs = _mm256_set1_ps(app.sortedPredVerticesZ[particleIndex]);

		__m256 refVelocityXs = _mm256_set1_ps(app.sortedVelocitiesX[particleIndex]);
		__m256 refVelocityYs = _mm256_set1_ps(app.sortedVelocitiesY[particleIndex]);
		__m256 refVelocityZs = _mm256_set1_ps(app.sortedVelocitiesZ[particleIndex]);

		__m256 pressuresA = _mm256_set1_ps(app.sortedVertexPressures[particleIndex]);

		for (int k = 0; k < 27; k++) {
			//int startIdx = 0;
			//int endIdx = app.vertexCount;
			//int startIdx = app.startIdxs[hash];
			//int endIdx = app.endIdxs[hash];
			int startIdx = app.cellData[particleIndex].startIdxs[k];
			int endIdx = app.cellData[particleIndex].endIdxs[k];

			//bool invalidIndices = (startIdx < 0 || startIdx > app.vertexCount || endIdx < 0 || endIdx >= app.vertexCount);

			//if (invalidIndices) {
			//	//std::cout << "StartIdx: " << startIdx << "\n" << std::endl;
			//	//std::cout << "EndIdx: " << endIdx << "\n" << std::endl;
			//	//exit(1);
			//	continue;
			//}

			__m256i endIndex = _mm256_set1_epi32(endIdx);

			for (int l = startIdx; l <= endIdx; l += app.SIMDFactor) {
				__m256i particleIndices = _mm256_add_epi32(_mm256_set1_epi32(l), app.SIMDindices);

				__m256i temp_mask1 = _mm256_cmpgt_epi32(endIndex, particleIndices);
				__m256i temp_mask2 = _mm256_cmpeq_epi32(endIndex, particleIndices);

				__m256i notSameParticle = _mm256_andnot_si256(_mm256_cmpeq_epi32(indices, particleIndices), _mm256_set1_epi32(-1));

				__m256i mask = _mm256_and_si256(_mm256_or_si256(temp_mask1, temp_mask2), notSameParticle);
				
				__m256 densities = _mm256_maskload_ps(&app.sortedVertexDensities[l], mask);

				__m256 xs = _mm256_maskload_ps(&app.sortedPredVerticesX[l], mask);
				__m256 ys = _mm256_maskload_ps(&app.sortedPredVerticesY[l], mask);
				__m256 zs = _mm256_maskload_ps(&app.sortedPredVerticesZ[l], mask);

				__m256 deltaXs = _mm256_sub_ps(refXs, xs);
				__m256 deltaYs = _mm256_sub_ps(refYs, ys);
				__m256 deltaZs = _mm256_sub_ps(refZs, zs);

				__m256 deltaSquaredXs = _mm256_mul_ps(deltaXs, deltaXs);
				__m256 deltaSquaredYs = _mm256_mul_ps(deltaYs, deltaYs);
				__m256 deltaSquaredZs = _mm256_mul_ps(deltaZs, deltaZs);

				__m256 dstSquared = _mm256_add_ps(_mm256_add_ps(deltaSquaredXs, deltaSquaredYs), deltaSquaredZs);

				__m256 dstSkip = _mm256_cmp_ps(dstSquared, app.influenceRadiusSqVec, 1);
				__m256 densitySkip = _mm256_cmp_ps(app.epsilonVec, densities, _CMP_LT_OQ);

				// Apply skips
				__m256 masterMask = _mm256_and_ps(_mm256_and_ps(dstSkip, densitySkip), _mm256_cvtepi32_ps(mask));
				//__m256 masterMask = _mm256_and_ps(dstSkip, notSameParticle);
				
				__m256 rsqrt = _mm256_rsqrt_ps(dstSquared);

				__m256 dst = _mm256_mul_ps(dstSquared, rsqrt);

				__m256 zeroDstSkip = _mm256_cmp_ps(dstSquared, app.zeros, _CMP_EQ_UQ);
				__m256 safeDivisor = _mm256_rcp_ps(_mm256_blendv_ps(dst, ones, zeroDstSkip));

				__m256 rawDivX = _mm256_mul_ps(deltaXs, safeDivisor);
				__m256 rawDivY = _mm256_mul_ps(deltaYs, safeDivisor);
				__m256 rawDivZ = _mm256_mul_ps(deltaZs, safeDivisor);

				__m256 dirXs = _mm256_blendv_ps(rawDivX, app.dirbase, zeroDstSkip);
				__m256 dirYs = _mm256_blendv_ps(rawDivY, app.dirbase, zeroDstSkip);
				__m256 dirZs = _mm256_blendv_ps(rawDivZ, app.dirbase, zeroDstSkip);

				__m256 pressuresB = _mm256_maskload_ps(&app.sortedVertexPressures[l], _mm256_cvtps_epi32(masterMask));

				__m256 pressureSum = _mm256_add_ps(pressuresA, pressuresB);
				__m256 pressureAvg = _mm256_mul_ps(pressureSum, half);

				VelocityVectorsSIMD pRes = calculatePressureForceSIMDv3(
					app,
					pressureAvg,
					densities,
					dirXs,
					dirYs,
					dirZs,
					dst,
					masterMask
				);

				//_mm256_maskstore_ps(&app.sortedPressureX[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedPressureX[l], _mm256_cvtps_epi32(masterMask)), pRes.x));
				//_mm256_maskstore_ps(&app.sortedPressureY[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedPressureY[l], _mm256_cvtps_epi32(masterMask)), pRes.y));
				//_mm256_maskstore_ps(&app.sortedPressureZ[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedPressureZ[l], _mm256_cvtps_epi32(masterMask)), pRes.z));

				//_mm256_maskstore_ps(&workingFloatArray[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedPressureX[l], _mm256_cvtps_epi32(masterMask)), pRes.x));
				//_mm256_maskstore_ps(&workingFloatArray[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedPressureY[l], _mm256_cvtps_epi32(masterMask)), pRes.y));
				//_mm256_maskstore_ps(&workingFloatArray[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedPressureZ[l], _mm256_cvtps_epi32(masterMask)), pRes.z));

				pAcc.x = _mm256_sub_ps(pAcc.x, pRes.x);
				pAcc.y = _mm256_sub_ps(pAcc.y, pRes.y);
				pAcc.z = _mm256_sub_ps(pAcc.z, pRes.z);

				__m256 pVelocityXs = _mm256_maskload_ps(&app.sortedVelocitiesX[l], _mm256_cvtps_epi32(masterMask));
				__m256 pVelocityYs = _mm256_maskload_ps(&app.sortedVelocitiesY[l], _mm256_cvtps_epi32(masterMask));
				__m256 pVelocityZs = _mm256_maskload_ps(&app.sortedVelocitiesZ[l], _mm256_cvtps_epi32(masterMask));

				VelocityVectorsSIMD vRes = calculateViscositySIMDv3(
					app,
					dstSquared,
					masterMask,
					refVelocityXs,
					refVelocityYs,
					refVelocityZs,
					pVelocityXs,
					pVelocityYs,
					pVelocityZs
				);

				//_mm256_maskstore_ps(&app.sortedViscosityX[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedViscosityX[l], _mm256_cvtps_epi32(masterMask)), vRes.x));
				//_mm256_maskstore_ps(&app.sortedViscosityY[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedViscosityY[l], _mm256_cvtps_epi32(masterMask)), vRes.y));
				//_mm256_maskstore_ps(&app.sortedViscosityZ[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedViscosityZ[l], _mm256_cvtps_epi32(masterMask)), vRes.z));

				//_mm256_maskstore_ps(&workingFloatArray[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedViscosityX[l], _mm256_cvtps_epi32(masterMask)), vRes.x));
				//_mm256_maskstore_ps(&workingFloatArray[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedViscosityY[l], _mm256_cvtps_epi32(masterMask)), vRes.y));
				//_mm256_maskstore_ps(&workingFloatArray[l], _mm256_cvtps_epi32(masterMask), _mm256_add_ps(_mm256_maskload_ps(&app.sortedViscosityZ[l], _mm256_cvtps_epi32(masterMask)), vRes.z));

				vAcc.x = _mm256_sub_ps(vAcc.x, vRes.x);
				vAcc.y = _mm256_sub_ps(vAcc.y, vRes.y);
				vAcc.z = _mm256_sub_ps(vAcc.z, vRes.z);
				//acc++;
			}
		}

		// Scalar impl
		app.pressureForces[app.indices[particleIndex]].Xvelocity = hsum_256_ps(pAcc.x);
		app.pressureForces[app.indices[particleIndex]].Yvelocity = hsum_256_ps(pAcc.y);
		app.pressureForces[app.indices[particleIndex]].Zvelocity = hsum_256_ps(pAcc.z);

		app.viscosityForces[app.indices[particleIndex]].Xvelocity = -hsum_256_ps(vAcc.x);
		app.viscosityForces[app.indices[particleIndex]].Yvelocity = -hsum_256_ps(vAcc.y);
		app.viscosityForces[app.indices[particleIndex]].Zvelocity = -hsum_256_ps(vAcc.z);

		//pAccS[particleIndex].x = pAcc.x;
		//pAccS[particleIndex].y = pAcc.y;
		//pAccS[particleIndex].z = pAcc.z;
		//vAccS[particleIndex] = vAcc;
	}
}

void updateAppStruct(
	const Application* app,
	const int& i_start,
	const int& i_end
) {
	for (int j = i_start; j <= i_end; j++) {
		app->sortedPredVerticesX[j] = app->predVerticesX[app->indices[j]];
		app->sortedPredVerticesY[j] = app->predVerticesY[app->indices[j]];
		app->sortedPredVerticesZ[j] = app->predVerticesZ[app->indices[j]];
		app->sortedVerticesX[j] = app->verticesX[app->indices[j]];
		app->sortedVerticesY[j] = app->verticesY[app->indices[j]];
		app->sortedVerticesZ[j] = app->verticesZ[app->indices[j]];
		app->sortedVelocitiesX[j] = app->velocitiesX[app->indices[j]];
		app->sortedVelocitiesY[j] = app->velocitiesY[app->indices[j]];
		app->sortedVelocitiesZ[j] = app->velocitiesZ[app->indices[j]];
		app->sortedCellCoordX[j] = app->cellCoordX[app->indices[j]];
		app->sortedCellCoordY[j] = app->cellCoordY[app->indices[j]];
		app->sortedCellCoordZ[j] = app->cellCoordZ[app->indices[j]];
		app->sortedHashes[j] = app->hashes[app->indices[j]];
		app->sortedHashValues[j] = app->hashValues[app->indices[j]];
	}
}

void singleThreadedParticleCompute(
	Application* app,
	PositionVector& mouseWorld,
	bool repelParticles,
	bool attractParticles
) {
	predictPositionsSIMD(app, 0, app->particleCount);

	computeArrayOfHashesSIMD(app, 0, app->particleCount);

	for (int i = 0; i < app->particleCount; i++) {
		app->indices[i] = i;
	}

	std::sort(
		app->indices,
		app->indices + app->particleCount,
		[app](const int& a, const int& b) {
			return app->hashValues[a] < app->hashValues[b];
		}
	);

	updateAppStruct(app, 0, app->particleCount);

	computeStartIdxs(app, 0, app->particleCount);

	computeEndIdxs(app, 0, app->particleCount);

	//for (int i = 0; i < app->vertexCount; i++) {
	//	prepareNeighborsNonSIMD(app, i);
	//}
	
	prepareNeighborsSIMD(app, 0, app->particleCount);

	for (int i = 0; i < app->particleCount; i++) {
		app->sortedVertexDensities[i] = calculateDensity(app, i);
	}

	for (int i = 0; i < app->particleCount; i++) {
		app->sortedVertexPressures[i] = convertDensityToPressure(*app, i);
	}
	
	//updateGradientVectorsSIMD(*app, 0, app->vertexCount);

	for (int i = 0; i < app->particleCount; i++) {
		app->pressureForces[app->indices[i]] = calculatePressureForce(app, i);
	}

	//for (int i = 0; i < app->vertexCount; i++) {
	//	app->viscosityForces[app->indices[i]] = calculateViscosity(app, i);
	//}

	updatePositionsSIMD(app, mouseWorld, repelParticles, attractParticles, 0, app->particleCount);
}


void multiThreadedParticleCompute(
	Application* app,
	PositionVector& mouseWorld,
	bool repelParticles,
	bool attractParticles,
	const int& i_start = 0,
	const int& i_end = 0,
	const int& cellStart = 0,
	const int& cellEnd = 0
) {
	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
			predictPositionsSIMD(app, app->i_start[i], app->i_end[i]);
			computeArrayOfHashesSIMD(app, app->i_start[i], app->i_end[i]);
			});
	}
	app->pool.wait();

	for (int i = 0; i < app->particleCount; i++) {
		app->indices[i] = i;
	}

	std::sort(
		std::execution::par_unseq,
		app->indices,
		app->indices + app->particleCount,
		[app](const int& a, const int& b) {
			return app->hashValues[a] < app->hashValues[b];
		}
	);

	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
			updateAppStruct(app, app->i_start[i], app->i_end[i]);
			});
	}
	app->pool.wait();

	clearStartIdxs(app, 0, app->cellCount);

	computeStartIdxs(app, 0, app->particleCount);

	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
				prepareNeighborsSIMD(app, app->i_start[i], app->i_end[i]);
			});
	}
	app->pool.wait();

	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
			for (int j = app->i_start[i]; j < app->i_end[i]; j++) {
				app->sortedVertexDensities[i] = calculateDensity(app, j);
			}
			});
	}
	app->pool.wait();

	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
			for (int j = app->i_start[i]; j < app->i_end[i]; j++) {
				app->sortedVertexPressures[i] = convertDensityToPressure(*app, j);
			}
			});
	}
	app->pool.wait();

	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
			for (int j = app->i_start[i]; j < app->i_end[i]; j++) {
				app->pressureForces[app->indices[i]] = calculatePressureForce(app, j);
			}
			});
	}
	app->pool.wait();

	//for (int i = 0; i < app->thread_divisor; i++) {
	//	app->pool.enqueue([app, i] {
	//		for (int j = app->i_start[i]; j < app->i_end[i]; j++) {
	//			//app->viscosityForces[app->hashes[j].index] = calculateViscosity(app, j);
	//		}
	//		});
	//}
	//app->pool.wait();

	updatePositionsSIMD(app, mouseWorld, repelParticles, attractParticles, 0, app->particleCount);
}

void singleThreadedParticleComputeSIMD(
	Application* app,
	PositionVector& mouseWorld,
	bool& repelParticles,
	bool& attractParticles
) {
	int i_start = 0;

	int i_end = app->particleCount - 1;

	predictPositionsSIMD(app, i_start, i_end);

	computeArrayOfHashesSIMDv2(app, i_start, i_end);

	__m256i i_end_v = _mm256_set1_epi32(app->particleCount);

	for (int j = i_start; j <= i_end; j += app->SIMDFactor) {
		const __m256i SIMDindices = _mm256_add_epi32(_mm256_set1_epi32(j), app->SIMDindices);

		__m256i mask = _mm256_cmpgt_epi32(i_end_v, SIMDindices);

		_mm256_maskstore_epi32(&app->indices[j], mask, SIMDindices);
	}

	std::sort(
		//std::execution::par_unseq,
		app->indices,
		app->indices + app->particleCount,
		[app](const int& a, const int& b) {
			return app->hashValues[a] < app->hashValues[b];
		}
	);

	updateAppStruct(app, i_start, i_end);

	computeStartIdxs(app, i_start, i_end);

	computeEndIdxs(app, i_start, i_end);

	prepareNeighborsSIMD(app, i_start, i_end);
	
	for (int j = i_start; j <= i_end; j++) {
		app->sortedVertexDensities[j] = 0;
		app->sortedVertexPressures[j] = 0;
	}

	updateDensitiesSIMD(*app, i_start, i_end, app->sortedVertexDensities);

	for (int j = i_start; j <= i_end; j++) {
		app->sortedVertexPressures[j] = convertDensityToPressure(*app, j);
	}

	updateGradientVectorsSIMD(*app, i_start, i_end, new float[app->particleCount]);
}

void multiThreadedParticleComputeSIMD(
	Application* app,
	float** workingFloatArrays,
	void (*thread_block)()
) {
	thread_block();
	//thread_block();
	thread_block();

	std::sort(
		std::execution::par_unseq,
		app->indices,
		app->indices + app->particleCount,
		[app](const int& a, const int& b) {
			return app->hashValues[a] < app->hashValues[b];
		}
	);

	//updateAppStruct(app, 0, app->vertexCount - 1);

	//computeStartIdxs(app, 0, app->vertexCount - 1);

	//computeEndIdxs(app, 0, app->vertexCount - 1);

	//prepareNeighborsSIMD(app, 0, app->vertexCount - 1);

	//thread_block();
	//thread_block();
	thread_block();
	thread_block();
	thread_block();
	thread_block();
	thread_block();

	// Accumulate Densities form all threads
	for (int i = 0; i < app->thread_divisor; i++) {
		for (int j = 0; j < app->particleCount; j++) {
			float* temp = workingFloatArrays[i];
			app->sortedVertexDensities[j] += temp[j];
		}
	}

	thread_block();
	thread_block();
	//thread_block();
}

#endif
