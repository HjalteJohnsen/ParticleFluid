#pragma once

#include <vector>
#include <iostream>
#include <fstream>
#include <string>
#include <algorithm>
#include <execution>
#include <chrono>
#include <assert.h>
#include <cstdlib>
#include "structs.hpp"
//#include "threading.h"
#include "physics.hpp"
#include "Application.hpp"
#include "grid.hpp"
//#include "multithread.h"
#include "multithreadNew.hpp"
#include "position.hpp"

static void updateDensitiesSIMD(
	const Application& app,
	const int& i_start,
	const int& i_end
) {
	for (int particleIndex = i_start; particleIndex <= i_end && particleIndex < app.vertexCount; particleIndex++) {
		__m256 dRefAcc = _mm256_set1_ps(0.0f);

		__m256 refXs = _mm256_set1_ps(app.sortedPredVerticesX[particleIndex]);
		__m256 refYs = _mm256_set1_ps(app.sortedPredVerticesY[particleIndex]);
		__m256 refZs = _mm256_set1_ps(app.sortedPredVerticesZ[particleIndex]);

		for (int k = 0; k < 27; k++) {

			int hash = app.cellData[particleIndex].hashes[k];
			//int startIdx = 0;
			//int endIdx = app.vertexCount;
			//int startIdx = app.startIdxs[hash];
			//int endIdx = app.endIdxs[hash];
			int startIdx = app.cellData[particleIndex].startIdxs[k];
			int endIdx = app.cellData[particleIndex].endIdxs[k];
			
			int acc = 0;

			//bool invalidIndices = (startIdx < 0 || startIdx > app.vertexCount || endIdx < 0 || endIdx >= app.vertexCount);

			//[[unlikely]] if (invalidIndices) {
			//	//std::cout << "StartIdx: " << startIdx << "\n" << std::endl;
			//	//std::cout << "EndIdx: " << endIdx << "\n" << std::endl;
			//	//exit(1);
			//	continue;
			//}

			__m256i endIndex = _mm256_set1_epi32(endIdx);

			for (int l = startIdx + acc; l <= endIdx; l += app.SIMDFactor) {
				
				__m256i particleIndices = _mm256_add_epi32(_mm256_set1_epi32(l), app.SIMDindices);

				__m256i temp_mask1 = _mm256_cmpgt_epi32(endIndex, particleIndices);
				__m256i temp_mask2 = _mm256_cmpeq_epi32(endIndex, particleIndices);
				
				__m256i mask = _mm256_or_si256(temp_mask1, temp_mask2);
				//__m256i mask = temp_mask1;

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

				__m256 cmpMask = _mm256_cmp_ps(dstSquared, app.influenceRadiusSqVec, _CMP_LE_OQ);
				
				__m256 densities = calculateDensitySIMDv4(app, dstSquared, cmpMask, app.zeros, app.masses);
			
				// SIMD impl
				//_mm256_maskstore_ps(&app.sortedVertexDensities[l], mask, _mm256_add_ps(_mm256_maskload_ps(&app.sortedVertexDensities[l], mask), densities));
				//acc++;

				dRefAcc = _mm256_add_ps(dRefAcc, densities);
			}
		}

		// Scalar impl
		app.sortedVertexDensities[particleIndex] = hsum_256_ps(dRefAcc);
		//std::cout << hsum_256_ps(dRefAcc) << std::endl;
	}
	//exit(0);
	for (int particleIndex = i_start; particleIndex < i_end; particleIndex++) {
		app.sortedVertexPressures[particleIndex] = convertDensityToPressure(app, particleIndex);
		//std::cout << app.sortedVertexPressures[particleIndex] << std::endl;
	}
}

static void updateGradientVectorsSIMD(
	const Application& app,
	const int i_start,
	const int i_end
) {
	const __m256 ones = _mm256_set1_ps(1.0f);

	const __m256 half = _mm256_set1_ps(0.5f);

	const float offsetVal = 3.0;

	VelocityVectorsSIMD pAcc;
	VelocityVectorsSIMD vAcc;

	for (int particleIndex = i_start; particleIndex <= i_end && particleIndex < app.vertexCount; particleIndex++) {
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

			int hash = app.cellData[particleIndex].hashes[k];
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

			for (int l = startIdx; l <= endIdx && l < app.vertexCount; l += app.SIMDFactor) {
				__m256i particleIndices = _mm256_add_epi32(_mm256_set1_epi32(l), app.SIMDindices);

				__m256i temp_mask1 = _mm256_cmpgt_epi32(endIndex, particleIndices);
				__m256i temp_mask2 = _mm256_cmpeq_epi32(endIndex, particleIndices);

				__m256i mask = _mm256_or_si256(temp_mask1, temp_mask2);
				//__m256i mask = temp_mask1;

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

				__m256 pressuresB = _mm256_maskload_ps(&app.sortedVertexPressures[l], mask);

				__m256 pressureSum = _mm256_add_ps(pressuresA, pressuresB);
				__m256 pressureAvg = _mm256_mul_ps(pressureSum, half);

				__m256 notSameParticle = _mm256_cmp_ps(_mm256_cvtepi32_ps(indices), _mm256_cvtepi32_ps(particleIndices), _CMP_NEQ_OQ);
				__m256 dstSkip = _mm256_cmp_ps(dstSquared, app.influenceRadiusSqVec, 1);
				__m256 densitySkip = _mm256_cmp_ps(app.epsilonVec, densities, _CMP_LT_OQ);

				// Apply skips
				__m256 masterMask = _mm256_and_ps(_mm256_and_ps(dstSkip, densitySkip), notSameParticle);
				//__m256 masterMask = _mm256_and_ps(dstSkip, notSameParticle);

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

				//_mm256_maskstore_ps(&app->sortedPressureX[l], mask, _mm256_add_ps(_mm256_maskload_ps(&app->sortedPressureX[l], mask), pRes.x));
				//_mm256_maskstore_ps(&app->sortedPressureY[l], mask, _mm256_add_ps(_mm256_maskload_ps(&app->sortedPressureY[l], mask), pRes.y));
				//_mm256_maskstore_ps(&app->sortedPressureZ[l], mask, _mm256_add_ps(_mm256_maskload_ps(&app->sortedPressureZ[l], mask), pRes.z));

				pAcc.x = _mm256_sub_ps(pAcc.x, pRes.x);
				pAcc.y = _mm256_sub_ps(pAcc.y, pRes.y);
				pAcc.z = _mm256_sub_ps(pAcc.z, pRes.z);

				__m256 pVelocityXs = _mm256_maskload_ps(&app.sortedVelocitiesX[l], mask);
				__m256 pVelocityYs = _mm256_maskload_ps(&app.sortedVelocitiesY[l], mask);
				__m256 pVelocityZs = _mm256_maskload_ps(&app.sortedVelocitiesZ[l], mask);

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

				//_mm256_maskstore_ps(&app->sortedViscosityX[l], mask, vRes.x);
				//_mm256_maskstore_ps(&app->sortedViscosityY[l], mask, vRes.y);
				//_mm256_maskstore_ps(&app->sortedViscosityZ[l], mask, vRes.z);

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
	}
	//for (int particleIndex = i_start; particleIndex < i_end; particleIndex++) {
		//app->pressureForces[app->indices[particleIndex]].Xvelocity = app->sortedPressureX[particleIndex];
		//app->pressureForces[app->indices[particleIndex]].Yvelocity = app->sortedPressureY[particleIndex];
		//app->pressureForces[app->indices[particleIndex]].Zvelocity = app->sortedPressureZ[particleIndex];
	//}
}

inline void updateAppStruct(
	const Application* app,
	const int& i_start,
	const int& i_end
) {
	for (int j = i_start; j < i_end; j++) {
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

inline void singleThreadedParticleCompute(
	Application* app,
	PositionVector& mouseWorld,
	bool repelParticles,
	bool attractParticles
) {
	predictPositionsSIMD(app);
	computeArrayOfHashesSIMD(app);

	for (int i = 0; i < app->vertexCount; i++) {
		app->indices[i] = i;
	}

	std::sort(
		app->indices,
		app->indices + app->vertexCount,
		[app](const int& a, const int& b) {
			return app->hashes[a].hash < app->hashes[b].hash;
		}
	);

	std::sort(
		app->hashes,
		app->hashes + app->vertexCount,
		[](const HashEntry& a, const HashEntry& b) {
			return a.hash < b.hash;
		});

	updateAppStruct(app, 0, app->vertexCount);

	computeStartIdxs(app, 0, app->vertexCount);

	computeEndIdxs(app, 0, app->vertexCount);

	for (int i = 0; i < app->vertexCount; i++) {
		prepareNeighbors(app, i);
	}

	for (int i = 0; i < app->vertexCount; i++) {
		app->vertexDensities[app->hashes[i].index] = calculateDensity(app, i);
		app->vertexPressures[app->hashes[i].index] = convertDensityToPressure(*app, i);
	}
	
	for (int i = 0; i < app->vertexCount; i++) {
		app->pressureForces[app->hashes[i].index] = calculatePressureForce(app, i);
	}

	for (int i = 0; i < app->vertexCount; i++) {
		app->viscosityForces[app->hashes[i].index] = calculateViscosity(app, i);
	}

	updatePositionsSIMD(app, mouseWorld, repelParticles, attractParticles, 0, app->vertexCount);
}


inline void multiThreadedParticleCompute(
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

	for (int i = 0; i < app->vertexCount; i++) {
		app->indices[i] = i;
	}

	std::sort(
		std::execution::par_unseq,
		app->indices,
		app->indices + app->vertexCount,
		[app](const int& a, const int& b) {
			return app->hashes[a].hash < app->hashes[b].hash;
		}
	);

	std::sort(
		std::execution::par_unseq,
		app->hashes,
		app->hashes + app->vertexCount,
		[](const HashEntry& a, const HashEntry& b) {
			return a.hash < b.hash;
		});

	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
			for (int j = app->i_start[i]; j < app->i_end[i]; j++) {
				app->sortedPredVerticesX[j] = app->predVerticesX[app->indices[j]];
				app->sortedPredVerticesY[j] = app->predVerticesY[app->indices[j]];
				app->sortedPredVerticesZ[j] = app->predVerticesZ[app->indices[j]];
				app->sortedVerticesX[j] = app->verticesX[app->indices[j]];
				app->sortedVerticesY[j] = app->verticesY[app->indices[j]];
				app->sortedVerticesZ[j] = app->verticesZ[app->indices[j]];
				app->sortedVelocitiesX[j] = app->velocitiesX[app->indices[j]];
				app->sortedVelocitiesY[j] = app->velocitiesY[app->indices[j]];
				app->sortedVelocitiesZ[j] = app->velocitiesZ[app->indices[j]];
				app->hashValues[j] = app->hashes[j].hash;
			}
			});
	}
	app->pool.wait();

	clearStartIdxs(app, 0, app->cellCount);

	computeStartIdxs(app, 0, app->vertexCount);

	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
			for (int j = app->i_start[i]; j < app->i_end[i]; j++) {
				prepareNeighbors(app, j);
			}
			});
	}
	app->pool.wait();

	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
			for (int j = app->i_start[i]; j < app->i_end[i]; j++) {
				app->vertexDensities[app->hashes[j].index] = calculateDensity(app, j);
				app->vertexPressures[app->hashes[j].index] = convertDensityToPressure(*app, j);
			}
			});
	}
	app->pool.wait();

	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
			for (int j = app->i_start[i]; j < app->i_end[i]; j++) {
				app->pressureForces[app->hashes[j].index] = calculatePressureForce(app, j);
			}
			});
	}
	app->pool.wait();

	for (int i = 0; i < app->thread_divisor; i++) {
		app->pool.enqueue([app, i] {
			for (int j = app->i_start[i]; j < app->i_end[i]; j++) {
				app->viscosityForces[app->hashes[j].index] = calculateViscosity(app, j);
			}
			});
	}
	app->pool.wait();

	updatePositionsSIMD(app, mouseWorld, repelParticles, attractParticles, 0, app->vertexCount);
}

inline void singleThreadedParticleComputeSIMD(
	Application* app,
	PositionVector& mouseWorld,
	bool& repelParticles,
	bool& attractParticles,
	const int& i_start = 0,
	const int& i_end = 0,
	const int& cellStart = 0,
	const int& cellEnd = 0
) {
	
	predictPositionsSIMD(app, 0, app->vertexCount);

	computeArrayOfHashesSIMDv2(app, 0, app->vertexCount);

	for (int i = 0; i < app->vertexCount; i++){
		app->indices[i] = i;
	}

	//for (int i = 0; i < app->vertexCount; i += app->SIMDFactor) {
	//	const __m256i sequence = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
	//	const __m256i SIMDindices = _mm256_add_epi32(_mm256_set1_epi32(i), sequence);

	//	__m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(app->vertexCount), SIMDindices);

	//	_mm256_maskstore_epi32(&app->indices[i], mask, SIMDindices);
	//}

	std::sort(
		//std::execution::par_unseq,
		app->indices,
		app->indices + app->vertexCount,
		[app](const int& a, const int& b) {
			return app->hashValues[a] < app->hashValues[b];
		}
	);

	updateAppStruct(app, 0, app->vertexCount);
	
	clearStartIdxs(app, 0, app->cellCount);

	clearEndIdxs(app, 0, app->cellCount);

	computeStartIdxs(app, 0, app->vertexCount);

	computeEndIdxs(app, 0, app->vertexCount);

	prepareNeighborsSIMD(app, 0, app->vertexCount);

	updateDensitiesSIMD(*app, 0, app->vertexCount);

	updateGradientVectorsSIMD(*app, 0, app->vertexCount);

	updatePositionsSIMD(app, mouseWorld, repelParticles, attractParticles, 0, app->vertexCount);
}

inline void multiThreadedParticleComputeSIMD(
	Application* app,
	void (*thread_block)()
) {
	thread_block();
	//thread_block();
	thread_block();

	//for (int i = 0; i < app.vertexCount; i++){
	//	app.indices[i] = i;
	//}

	//for (int j = 0; j < app.vertexCount; j += app.SIMDFactor) {
	//	__m256i vals = _mm256_add_epi32(_mm256_set1_epi32(j), app.SIMDindices);
	//	if ((j + app.SIMDFactor) > app.vertexCount) {
	//		__m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(app.vertexCount), vals);
	//		_mm256_maskstore_epi32(&app.indices[j], mask, vals);
	//	}
	//	_mm256_store_si256(reinterpret_cast<__m256i*>(&app.indices[j]), vals);
	//}

	//thread_block();

	//for (int j = 0; j < app.vertexCount; j++) {
	//	app.sortedHashes[j] = app.hashes[app.indices[j]];
	//	//app->hashValues[j] = app->hashes[j].hash;
	//}

	//for (int j = 0; j < app.vertexCount; j++) {
	//	app.hashes[j] = app.sortedHashes[j];
	//}
	
	//static const Application* app_ref = &app;

	std::sort(
		std::execution::par_unseq,
		app->indices,
		app->indices + app->vertexCount,
		[app](const int& a, const int& b) {
			return app->hashValues[a] < app->hashValues[b];
		}
	);

	//for (int j = 0; j < app_ref->vertexCount; j++) {
	//	app_ref->sortedHashes[j] = app_ref->hashes[app_ref->indices[j]];
	//	app_ref->sortedHashValues[j] = app_ref->hashValues[app_ref->indices[j]];
	//}

	//thread_block();
	//thread_block();
	thread_block();
	thread_block();
	thread_block();
	thread_block();
	thread_block();
	thread_block();
	thread_block();
	//thread_block();
}
