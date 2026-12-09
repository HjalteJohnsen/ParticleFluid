#pragma once

#ifndef POSITION_H

#define POSITION_H

#include <chrono>
#include "structs.hpp"
#include "Application.hpp"
#include <stdexcept>

using namespace std::chrono_literals;

static void clearNeighbors(
	Application* app,
	int idx
) {
	for (int dz = -1; dz <= 1; dz++) {
		for (int dy = -1; dy <= 1; dy++) {
			for (int dx = -1; dx <= 1; dx++) {
				int neighborIdx = (dx + 1) + (dy + 1) * 3 + (dz + 1) * 9;
				//app->cellData[idx].hashes[neighborIdx] = -1;
			}
		}
	}
}

static void prepareNeighbors(
	Application* app,
	int idx
) {
	constexpr float stepSize = (2.0f / app->gridDivisor);

	for (int i = 0; i < 27; i++) {

		PositionVector neighborCoords = {
			app->sortedPredVerticesX[idx] + app->Xoffsets[i],
			app->sortedPredVerticesY[idx] + app->Yoffsets[i],
			app->sortedPredVerticesZ[idx] + app->Zoffsets[i]
		};

		CellCoord cellCoords = computeCellCoord(app, neighborCoords);

		/*if (!isCellInBounds(app, &cellCoords)) {
			continue;
		}*/

		int neighborHash = computeGridHashkey(app, &cellCoords);

		//app->cellData[idx].hashes[i] = neighborHash;
	}
}

static void prepareNeighborsNonSIMD(
	Application* app,
	int idx
) {
	for (int i = 0; i < 27; i++) {

		PositionVector neighborCoords = {
			app->sortedPredVerticesX[idx] + app->Xoffsets[i],
			app->sortedPredVerticesY[idx] + app->Yoffsets[i],
			app->sortedPredVerticesZ[idx] + app->Zoffsets[i]
		};

		CellCoord cellCoords = computeCellCoord(app, neighborCoords);

		if (!isCellInBounds(app, &cellCoords)) {
			continue;
		}

		int neighborHash = computeGridHashkey(app, &cellCoords);

		//app->cellData[idx].hashes[i] = neighborHash;
		app->cellData[app->indices[idx]].startIdxs[i] = app->startIdxs[neighborHash];
		app->cellData[app->indices[idx]].endIdxs[i] = app->endIdxs[neighborHash];
	}
}

static void prepareNeighborsSIMD(
	Application* app,
	const int& i_start,
	const int& i_end
) {
	const float offsetVal = 3.0f;

	alignas (32) int hashes[app->SIMDFactor];	

	for (int idx = i_start; idx <= i_end; idx++) {
		__m256 xs = _mm256_set1_ps(offsetVal + app->sortedPredVerticesX[idx]);
		__m256 ys = _mm256_set1_ps(offsetVal + app->sortedPredVerticesY[idx]);
		__m256 zs = _mm256_set1_ps(offsetVal + app->sortedPredVerticesZ[idx]);

		for (int i = 0; i < 27; i += app->SIMDFactor) {

			__m256i SIMDindices = _mm256_add_epi32(_mm256_set1_epi32(i), app->SIMDindices);
			__m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(27), SIMDindices);

			__m256 offsetXs = _mm256_add_ps(xs, _mm256_maskload_ps(&app->Xoffsets[i], mask));
			__m256 offsetYs = _mm256_add_ps(ys, _mm256_maskload_ps(&app->Yoffsets[i], mask));
			__m256 offsetZs = _mm256_add_ps(zs, _mm256_maskload_ps(&app->Zoffsets[i], mask));

			CellCoordSIMD cellCoords = computeCellCoordSIMDv2(app, offsetXs, offsetYs, offsetZs);

			__m256i rawNeighborHash = computeGridHashkeySIMD(app, &cellCoords);

			//__m256i neighborHash = _mm256_blend_epi32(rawNeighborHash, _mm256_cvtps_epi32(app->zeros), );

			_mm256_maskstore_epi32(hashes, mask, rawNeighborHash);
		
			for (int j = 0; j < app->SIMDFactor && (i + j) < 27; j++) {
				// We use hashes as indices, so negative signs are not allowed
				//std::cout << "Hi" << std::endl;
				//std::cout << app->startIdxs[hashes[j]] << std::endl;
				//std::cout << app->endIdxs[hashes[j]] << std::endl << std::endl;
				//if (hashes[j] < 0) {
				//	std::cout << "Negative Hash " << hashes[j] << std::endl;
				//	throw "Computed hash was negative!";
				//}

				app->cellData[idx].startIdxs[i + j] = app->startIdxs[hashes[j]];
				app->cellData[idx].endIdxs[i + j] = app->endIdxs[hashes[j]];
			}
		}
	}
}

static void prepareNeighborsSIMDv2(
	Application* app,
	int idx
) {
	__m256i xs = _mm256_set1_epi32(app->sortedCellCoordX[idx]);
	__m256i ys = _mm256_set1_epi32(app->sortedCellCoordY[idx]);
	__m256i zs = _mm256_set1_epi32(app->sortedCellCoordZ[idx]);
	
	alignas (32) int hashes[app->SIMDFactor];		

	for (int i = 0; i <= 27; i += app->SIMDFactor) {
		__m256i SIMDindices = _mm256_setr_epi32(i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7);
		__m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(27), SIMDindices);

		__m256i offsetXs = _mm256_add_epi32(xs, _mm256_maskload_epi32(&app->XCellOffsets[i], mask));
		__m256i offsetYs = _mm256_add_epi32(ys, _mm256_maskload_epi32(&app->YCellOffsets[i], mask));
		__m256i offsetZs = _mm256_add_epi32(zs, _mm256_maskload_epi32(&app->ZCellOffsets[i], mask));

		/*__m256i offsetXs = _mm256_add_epi32(xs, _mm256_load_si256(reinterpret_cast<__m256i*>(&app->XCellOffsets[i])));
		__m256i offsetYs = _mm256_add_epi32(ys, _mm256_load_si256(reinterpret_cast<__m256i*>(&app->YCellOffsets[i])));
		__m256i offsetZs = _mm256_add_epi32(zs, _mm256_load_si256(reinterpret_cast<__m256i*>(&app->ZCellOffsets[i])));*/

		//CellCoordSIMD cellCoords = computeCellCoordSIMDv2(app, offsetXs, offsetYs, offsetZs);

		CellCoordSIMD cellCoords;
		cellCoords.x = offsetXs;
		cellCoords.y = offsetYs;
		cellCoords.z = offsetZs;

		__m256i rawNeighborHash = computeGridHashkeySIMD(app, &cellCoords);

		//alignas (32) int hashes[app->SIMDFactor];
		//alignas (32) float offsets[app->SIMDFactor];
		_mm256_maskstore_epi32(hashes, mask, rawNeighborHash);
		//_mm256_maskstore_epi32(&app->cellData[idx].hashes[i], mask, rawNeighborHash);

		//_mm256_maskstore_epi32(hashes, mask, _mm256_maskload_epi32(&app->XCellOffsets[i], mask));
		//_mm256_maskstore_ps(offsets, mask, _mm256_maskload_ps(&app->Xoffsets[i], mask));

		//for (int j = 0; j < app->SIMDFactor && (i + j) < 27; j++) {
		//	//if (i + j == 13) {
		//		std::cout << hashes[j] << std::endl;
		//		std::cout << offsets[j] << std::endl;
		//	//}
		//}
		
		for (int j = 0; j < app->SIMDFactor && (i + j) < 27; j++) {
			//app->cellData[idx].hashes[i + j] = hashes[j];
			app->cellData[idx].startIdxs[i + j] = app->startIdxs[hashes[j]];
			//app->cellData[idx].endIdxs[i + j] = app->endIdxs[hashes[j]];
	
			/*if (i + j == 13) {
				std::cout << hashes[j] << std::endl;
				std::cout << app->sortedHashValues[idx] << std::endl;
			}*/
			
			//app->cellData[idx].hashes[i + j] = app->hashValues[j];
			//app->cellData[idx].startIdxs[i + j] = app->startIdxs[app->hashValues[j]];
			//app->cellData[idx].endIdxs[i + j] = app->endIdxs[app->hashValues[j]];
		}
	}
}

static void normalizeVelocity(
	const Application* app,
	int idx
) {
	float speed = sqrt((app->velocitiesX[idx] * app->velocitiesX[idx]) + (app->velocitiesY[idx] * app->velocitiesY[idx]) + (app->velocitiesZ[idx] * app->velocitiesZ[idx]));
	if (speed > 1) {
		app->velocitiesX[idx] /= speed;
		app->velocitiesY[idx] /= speed;
		app->velocitiesZ[idx] /= speed;
	}
}

static void checkBoundarySIMD(
	const Application* app,
	int index,
	float collisionLoss
) {

	float posX = app->verticesX[index];
	float posY = app->verticesY[index];
	float posZ = app->verticesZ[index];

	float veloX = app->velocitiesX[index];
	float veloY = app->velocitiesY[index];
	float veloZ = app->velocitiesZ[index];

	if (abs(posX + veloX) > 1) {
		app->velocitiesX[index] *= -collisionLoss;
	}
	if (abs(posY + veloY) > 1) {
		app->velocitiesY[index] *= -collisionLoss;
	}
	if (abs(posZ + veloZ) > 1) {
		app->velocitiesZ[index] *= -collisionLoss;
	}
}

static void posAdd(PositionVector* orig, PositionVector* add) {
	float x_int = abs((*orig).x + (*add).x);
	float y_int = abs((*orig).y + (*add).y);
	float z_int = abs((*orig).z + (*add).z);
	
	if (x_int < -1) {
		orig->x = -1;
	}
	else { orig->x = x_int; }

	if (y_int < -1) {
		orig->y = -1;
	}
	else { orig->y = y_int; }

	if (z_int < -1) {
		orig->z = -1;
	} else if (z_int > 1) {
		orig->z = 1;
	} else { orig->z = z_int; }
}

static void posAddSIMD(Application* app, float* orig, float* add) {
	constexpr __m256 minVal = { -1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f };
	constexpr __m256 maxVal = { 1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f };

	__m256 intVal = _mm256_add_ps(_mm256_load_ps(orig), _mm256_load_ps(add));
	__m256 topClamp = _mm256_min_ps(intVal, maxVal);
	__m256 bottomClamp = _mm256_max_ps(topClamp, minVal);
	_mm256_store_ps(orig, bottomClamp);
}

static void posChange(PositionVector* pos, VelocityVector* velo) {
	float x_int = (*pos).x + (*velo).Xvelocity;
	if (x_int < -1) {
		pos->x = -1;
	}
	else if (x_int > 1) {
		pos->x = 1;
	}
	else {
		pos->x = x_int;
	}

	float y_int = (*pos).y + (*velo).Yvelocity;
	if (y_int < -1) {
		pos->y = -1;
	}
	else if (y_int > 1) {
		pos->y = 1;
	}
	else {
		pos->y = y_int;
	}

	float z_int = (*pos).z + (*velo).Zvelocity;
	if (z_int < -1) {
		pos->y = -1;
	} else if (z_int > 1) {
		pos->y = 1;
	} else { pos->z = z_int; }
}

static void posChangeSIMD(
	const Application* app,
	int index,
	std::chrono::nanoseconds deltaTime = 1000000000ns
) {
	//float timeScalar = (1000000000.0f)ns / deltaTime;
	float timeScalar = app->deltaTime * std::chrono::duration<float>(deltaTime).count();
	float x_int = app->verticesX[index] + (app->velocitiesX[index] * timeScalar);
	float y_int = app->verticesY[index] + (app->velocitiesY[index] * timeScalar);
	float z_int = app->verticesZ[index] + (app->velocitiesZ[index] * timeScalar);

	//float x_int = app->verticesX[index] + app->velocitiesX[index];
	//float y_int = app->verticesY[index] + app->velocitiesY[index];
	//float z_int = app->verticesZ[index] + app->velocitiesZ[index];

	int idx = index;
	//int idx = app->hashes[index].index;

	if (x_int < -1) {
		app->verticesX[idx] = -1;
	}
	else if (x_int > 1) {
		app->verticesX[idx] = 1;
	}
	else {
		app->verticesX[idx] = x_int;
	}

	if (y_int < -1) {
		app->verticesY[idx] = -1;
	}
	else if (y_int > 1) {
		app->verticesY[idx] = 1;
	}
	else {
		app->verticesY[idx] = y_int;
	}

	/*if (z_int < -1) {
		app->verticesZ[idx] = -1;
	}
	else if (z_int > 1) {
		app->verticesZ[idx] = 1;
	}
	else {
		app->verticesZ[idx] = z_int;
	}*/
}

static void veloChange(Application* app, int index, VelocityVector* change) {
	//constexpr float predictionFactor = app->predictionFactor;
	constexpr float windtunnel_accel = app->windtunnel_speed;
	constexpr bool windtunnel = app->windtunnel;
	VelocityVector* ref = &app->velocities[index];

	/*if (debug) {
		std::cout << "i: " << index << std::endl;
		std::cout << "change->Xvelocity: " << change->Xvelocity << std::endl;
		std::cout << "change->Yvelocity: " << change->Yvelocity << std::endl << std::endl;
	}*/

	// X velocity depends on windtunnel 
	if (windtunnel && ref->Xvelocity < windtunnel_accel) {
		ref->Xvelocity += windtunnel_accel / 5;
		return;
	}

	//float length1 = velomagnitude(ref);
	//if (length1 >= 1) {
	//	return;
	//}

	//VelocityVector temp;
	//temp.Xvelocity = ref->Xvelocity + change->Xvelocity;
	//temp.Yvelocity = ref->Yvelocity + change->Yvelocity;
	////temp.Zvelocity = ref->Zvelocity + change->Zvelocity;
	//float length2 = velomagnitude(&temp);
	//
	//if (length2 >= 1) {
	//	float length3 = velomagnitude(change);
	//	ref->Xvelocity += (change->Xvelocity / length3) * predictionFactor;
	//	ref->Yvelocity += (change->Yvelocity / length3) * predictionFactor;
	//	//ref->Zvelocity += (change->Zvelocity / length3) * predictionFactor;
	//}




	if (1 < (change->Xvelocity + ref->Xvelocity)) {
		ref->Xvelocity = 1;
		/*return;*/
	}
	if (-1 > (change->Xvelocity + ref->Xvelocity)) {
		ref->Xvelocity = -1;
		/*return;*/
	}

	if (1 < (change->Yvelocity + ref->Yvelocity)) {
		ref->Yvelocity = 1;
		/*return;*/
	}
	if (-1 > (change->Yvelocity + ref->Yvelocity)) {
		ref->Yvelocity = -1;
		/*return;*/
	}

	if (1 < (change->Zvelocity + ref->Zvelocity)) {
		ref->Zvelocity = 1;
	}
	if (-1 > (change->Zvelocity + ref->Zvelocity)) {
		ref->Zvelocity = -1;
	}

	ref->Xvelocity += change->Xvelocity;
	ref->Yvelocity += change->Yvelocity;
	ref->Zvelocity += change->Zvelocity;
}

static void veloChangeSIMD(
	const Application* app,
	int index,
	const VelocityVector* change
) {
	float predictionFactor = app->predictionFactor;
	constexpr float windtunnel_accel = app->windtunnel_speed;
	constexpr bool windtunnel = app->windtunnel;

	int idx = index;
	//int idx = app->hashes[index].index;

	// X velocity depends on windtunnel 
	if (windtunnel && app->velocitiesX[idx] < windtunnel_accel) {
		app->velocitiesX[idx] += windtunnel_accel / 5;
	}

	//float length1 = velomagnitude(ref);
	//if (length1 >= 1) {
	//	return;
	//}

	//VelocityVector temp;
	//temp.Xvelocity = ref->Xvelocity + change->Xvelocity;
	//temp.Yvelocity = ref->Yvelocity + change->Yvelocity;
	////temp.Zvelocity = ref->Zvelocity + change->Zvelocity;
	//float length2 = velomagnitude(&temp);
	//
	//if (length2 >= 1) {
	//	float length3 = velomagnitude(change);
	//	ref->Xvelocity += (change->Xvelocity / length3) * predictionFactor;
	//	ref->Yvelocity += (change->Yvelocity / length3) * predictionFactor;
	//	//ref->Zvelocity += (change->Zvelocity / length3) * predictionFactor;
	//}




	//if (1 < (change->Xvelocity + app->velocitiesX[index])) {
	//	app->velocitiesX[idx] = 1;
	//	/*return;*/
	//}
	//if (-1 > (change->Xvelocity + app->velocitiesX[index])) {
	//	app->velocitiesX[idx] = -1;
	//	/*return;*/
	//}
	//
	//if (1 < (change->Yvelocity + app->velocitiesY[index])) {
	//	app->velocitiesY[idx] = 1;
	//	/*return;*/
	//}
	//if (-1 > (change->Yvelocity + app->velocitiesY[index])) {
	//	app->velocitiesY[idx] = -1;
	//	/*return;*/
	//}


	/*if (1 < (change->Zvelocity + ref->Zvelocity)) {
		app->velocitiesZ[index] = 1;
	}
	else if (-1 > (change->Zvelocityt + ref->Zvelocity)) {
		app->velocitiesZ[index] = -1;
	} else { ref->Zvelocity += change->Zvelocity; }*/
	app->velocitiesX[idx] += change->Xvelocity;
	app->velocitiesY[idx] += change->Yvelocity;
	//app->velocitiesZ[idx] += change->Zvelocity;
}

static void mouseInteraction(
	const Application* app,
	int i,
	const PositionVector& mouseWorld,
	bool repelParticles,
	bool attractParticles
) {
	//printf("%d\n", mouseWorld->x);
	if (repelParticles || attractParticles) {
		float dx = app->verticesX[i] - mouseWorld.x;
		float dy = (app->verticesY[i] - mouseWorld.y) / app->aspect_ratio;
		float dz = app->verticesZ[i] - mouseWorld.z;

		float dstSq = dx * dx + dy * dy + dz * dz;
		float radiusSq = app->interactionRadius * app->interactionRadius;

		if (dstSq < radiusSq && dstSq > 0.0001f) {
			float dst = std::sqrt(dstSq);

			float dirX = dx / dst;
			float dirY = dy / dst;
			float dirZ = dz / dst;

			float centreT = 1.0f - dst / app->interactionRadius;

			if (attractParticles) {
				app->velocitiesX[i] -= (dirX * app->interactionStrength) * centreT;
				app->velocitiesY[i] -= (dirY * app->interactionStrength) * (centreT / app->aspect_ratio);
				app->velocitiesZ[i] -= (dirZ * app->interactionStrength) * centreT;
			}

			if (repelParticles) {
				app->velocitiesX[i] += (dirX * app->interactionStrength) * centreT;
				app->velocitiesY[i] += (dirY * app->interactionStrength) * (centreT / app->aspect_ratio);
				app->velocitiesZ[i] += (dirZ * app->interactionStrength) * centreT;
			}
		}
	}
}

void predictPositionsSIMD(
	const Application* app,
	const int& i_start = 0,
	const int& i_end = 0
) {
	for (int i = i_start; i <= i_end; i++) {
		app->predVerticesX[i] = app->verticesX[i] + (app->velocitiesX[i] * app->predictionFactor);
		app->predVerticesY[i] = app->verticesY[i] + (app->velocitiesY[i] * app->predictionFactor);
		app->predVerticesZ[i] = app->verticesZ[i] + (app->velocitiesZ[i] * app->predictionFactor);
	}
}

static void predictPositionsSIMDv2(
	Application* app,
	int i_start = 0,
	int i_end = 0
) {
	for (int i = i_start; i < i_end; i += app->SIMDFactor) {
		__m256i SIMDindices = _mm256_setr_epi32(i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7);
		__m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(i_end), SIMDindices);

		__m256 xs = _mm256_maskload_ps(&app->verticesX[i], mask);
		__m256 ys = _mm256_maskload_ps(&app->verticesY[i], mask);
		__m256 zs = _mm256_maskload_ps(&app->verticesZ[i], mask);

		__m256 Xvelocities = _mm256_maskload_ps(&app->velocitiesX[i], mask);
		__m256 Yvelocities = _mm256_maskload_ps(&app->velocitiesY[i], mask);
		__m256 Zvelocities = _mm256_maskload_ps(&app->velocitiesZ[i], mask);

		__m256 resXs = _mm256_fmadd_ps(Xvelocities, _mm256_set1_ps(app->predictionFactor), xs);
		__m256 resYs = _mm256_fmadd_ps(Yvelocities, _mm256_set1_ps(app->predictionFactor), ys);
		__m256 resZs = _mm256_fmadd_ps(Zvelocities, _mm256_set1_ps(app->predictionFactor), zs);

		_mm256_maskstore_ps(&app->predVerticesX[i], mask, resXs);
		_mm256_maskstore_ps(&app->predVerticesY[i], mask, resYs);
		_mm256_maskstore_ps(&app->predVerticesZ[i], mask, resZs);
	}
}

static void updatePositionsSIMD(
	const Application* app,
	const PositionVector& mouseWorld,
	bool repelParticles,
	bool attractParticles,
	const int& i_start = 0,
	const int& i_end = 0,
	std::chrono::nanoseconds deltaTime = 1000000000ns
) {
	for (int i = i_start; i <= i_end; i++) {
		VelocityVector change = { 0.0f, 0.0f, 0.0f };

		// Pressure
		VelocityVector pressureGradient = app->pressureForces[i];
		if (std::isfinite(pressureGradient.Xvelocity)) {
			change.Xvelocity += pressureGradient.Xvelocity;
		}
		//else {
		//	app->velocitiesX[i] = 0.0f;
		//}
		if (std::isfinite(pressureGradient.Yvelocity)) {
			change.Yvelocity += pressureGradient.Yvelocity;
		}
		//else {
		//	app->velocitiesY[i] = 0.0f;
		//}
		if (std::isfinite(pressureGradient.Zvelocity)) {
			change.Zvelocity += pressureGradient.Zvelocity;
		}
		//else {
		//	app->velocitiesZ[i] = 0.0f;
		//}

		// Viscosity
		VelocityVector viscosityGradient = app->viscosityForces[i];
		if (std::isfinite(viscosityGradient.Xvelocity) ) {
			change.Xvelocity += viscosityGradient.Xvelocity;
		}
		//else {
		//	app->velocitiesX[i] = 0.0f;
		//}
		if (std::isfinite(viscosityGradient.Yvelocity)) {
			change.Yvelocity += viscosityGradient.Yvelocity;
		}
		//else {
		//	app->velocitiesY[i] = 0.0f;
		//}
		if (std::isfinite(viscosityGradient.Zvelocity)) {
			change.Zvelocity += viscosityGradient.Zvelocity;
		}
		//else {
		//	app->velocitiesZ[i] = 0.0f;
		//}
		veloChangeSIMD(app, i, &change);
		veloChangeSIMD(app, i, &app->gravity);

		checkBoundarySIMD(app, i, app->collisionLossFactor);

		mouseInteraction(app, i, mouseWorld, repelParticles, attractParticles);

		posChangeSIMD(app, i, deltaTime);
	}
}

#endif
