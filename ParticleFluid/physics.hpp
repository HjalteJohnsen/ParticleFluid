#pragma once

#ifndef PHYSICS_H

#define PHYSICS_H

#include "structs.hpp"
#include "Application.hpp"
//#include "grid.h"
//#include <iostream>
//#include <fstream>
#include <immintrin.h>
//#include <vector>
//#include <assert.h>

static __m256 precise_rsqrt_ps(
	const __m256& x
) {
	__m256 approx = _mm256_rsqrt_ps(x); // 1-cycle throughput on Haswell!
	__m256 muls = _mm256_mul_ps(_mm256_mul_ps(approx, approx), x);
	return _mm256_mul_ps(_mm256_set1_ps(0.5f),
		_mm256_mul_ps(approx, _mm256_sub_ps(_mm256_set1_ps(3.0f), muls)));
}

static constexpr float densitySmoothing(
	const Application& app,
	const float& distance
) {
	constexpr float influenceRadius = app.influenceRadius;
	if (distance >= influenceRadius) { return 0; }

	constexpr float densityVolume = app.densityVolume;
	return (influenceRadius - distance) * (influenceRadius - distance) / densityVolume;
}

static __m256 densitySmoothingSIMD(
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

static __m256 densitySmoothingSIMDv2(
	const Application& app,
	const __m256& distanceSq
) {
	//__m256 influenceRadiusSq = _mm256_set1_ps(app->influenceRadius * app->influenceRadius);
	//__m256 densityVolume = _mm256_set1_ps(app->densityVolume * app->densityVolume);
	__m256 diffSq = _mm256_sub_ps(app.influenceRadiusSqVec, distanceSq);

	return _mm256_div_ps(diffSq, app.densityVolumeSqVec);
}

static __m256 densitySmoothingSIMDv3(
	const Application& app,
	const __m256& distanceSq
) {
	//__m256 influenceRadiusSq = _mm256_set1_ps(app->influenceRadius * app->influenceRadius);
	//__m256 densityVolume = _mm256_set1_ps(app->densityVolume * app->densityVolume);
	__m256 diffSq = _mm256_sub_ps(app.influenceRadiusSqVec, distanceSq);

	__m256 rcpDensityVolumeSqVec = app.rcpDensityVolumeSqVec;

	return _mm256_mul_ps(diffSq, rcpDensityVolumeSqVec);
}


static constexpr float densitySmoothingDerivative(
	const Application& app,
	const float& distance
) {
	constexpr float influenceRadius = app.influenceRadius;
	if (distance >= influenceRadius) { return 0; }

	return app.scale * (distance - influenceRadius);
}

static __m256 densitySmoothingDerivativeSIMD(
	const Application& app,
	const __m256& distances
) {
	const __m256 influenceRadius = _mm256_set1_ps(app.influenceRadius);
	const __m256 scale = _mm256_set1_ps(app.scale);

	return _mm256_mul_ps(scale, _mm256_sub_ps(distances, influenceRadius));
}

static __m256 densitySmoothingDerivativeSIMDv2(
	const Application& app,
	const __m256& distances
) {
	constexpr float influenceRadius = app.influenceRadius;
	return _mm256_mul_ps(app.scaleVec, _mm256_sub_ps(distances, _mm256_set1_ps(influenceRadius)));
}

static __m256 densitySmoothingDerivativeSIMDv3(
	const Application& app,
	const __m256& distancesSq
) {
	return _mm256_mul_ps(app.scaleVec, _mm256_sub_ps(distancesSq, app.influenceRadiusSqVec));
}

static constexpr float viscositySmoothing(
	const Application& app,
	const float& distance
) {
	constexpr float influenceRadius = app.influenceRadius;
	if (distance >= influenceRadius) { return 0; }

	constexpr float viscosityVolume = app.viscosityVolume;
	float value = influenceRadius * influenceRadius - distance * distance;
	return value * value * value / viscosityVolume;
}

static __m256 viscositySmoothingSIMD(
	const Application& app,
	const __m256& distances
) {
	__m256 dstSq = _mm256_mul_ps(distances, distances);
	__m256 value = _mm256_fmsub_ps(app.influenceRadiusVec, app.influenceRadiusVec, dstSq);

	return _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(value, value), value), app.viscosityVolumeVec);
}

static __m256 viscositySmoothingSIMDv2(
	const Application& app,
	const __m256& distancesSq
) {
	__m256 value = _mm256_sub_ps(app.influenceRadiusSqVec, distancesSq);

	return _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(value, value), value), app.viscosityVolumeVec);
}

static __m256 viscositySmoothingSIMDv3(
	const Application& app,
	const __m256& distancesSq
) {
	__m256 value = _mm256_sub_ps(app.influenceRadiusSqVec, distancesSq);
	__m256 rcpViscosityVolumeVec = _mm256_rcp_ps(app.viscosityVolumeVec);
	return _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(value, value), value), rcpViscosityVolumeVec);
}

static constexpr float convertDensityToPressure(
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

static constexpr float convertDensityToPressureSIMD(
	const Application& app,
	const int& index
) {
	float densityError = app.vertexDensities[index] - app.targetDensity;
	//float pressure = std::fmax(0.0f, pressureMultiplier * densityError);
	float pressure = app.pressureMultiplier * densityError;
	return pressure;
}

float calculateDensity(
	Application* app,
	int idx
);

VelocityVector calculatePressureForce(
	Application* app,
	int idx
);

VelocityVector calculateViscosity(
	Application* app,
	int idx
);

static VelocityVector calculateDensityGradient(int index, PositionVector* vertex, Application* app, float divisor, float influenceRadius, HashEntry* hashes, int* startIdxs) {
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

static float hsum_256_ps(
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

float calculateDensitySIMD(
	Application* app,
	int idx
);

VelocityVector calculatePressureForceSIMD(
	Application* app,
	int idx
);

VelocityVector calculateViscositySIMD(
	Application* app,
	int idx
);

static __m256 calculateDensitySIMDv2(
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

static __m256 calculateDensitySIMDv3(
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

static __m256 calculateDensitySIMDv4(
	const Application& app,
	const __m256& dstSq,
	const __m256& masterMask,
	const __m256& zeros,
	const __m256& masses
) {
	__m256 influence = densitySmoothingSIMDv3(app, dstSq);

	__m256 densities = _mm256_mul_ps(masses, influence);

	//return _mm256_andnot_ps(densities, masterMask);
	return _mm256_blendv_ps(zeros, densities, masterMask);
	//return _mm256_blendv_ps(zeros, densities, _mm256_andnot_ps(masterMask, _mm256_set1_ps(-1)));
	//return _mm256_blendv_ps(zeros, densities, _mm256_andnot_ps(masterMask, _mm256_set1_ps(1)));
}

static VelocityVectorsSIMD calculatePressureForceSIMDv2(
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

	// This is correct, but masses are all 1 atm.
	//__m256 finalFactor = _mm256_mul_ps(_mm256_mul_ps(pressureAvg, influences), app.masses);

	__m256 finalFactor = _mm256_mul_ps(pressureAvg, influences);

	__m256 rcpDensity = _mm256_rcp_ps(densities);

	__m256 xGradients = _mm256_mul_ps(_mm256_mul_ps(finalFactor, dirXs), rcpDensity);
	__m256 yGradients = _mm256_mul_ps(_mm256_mul_ps(finalFactor, dirYs), rcpDensity);
	__m256 zGradients = _mm256_mul_ps(_mm256_mul_ps(finalFactor, dirZs), rcpDensity);

	__m256 xGradientsSkipped = _mm256_and_ps(xGradients, masterMask);
	__m256 yGradientsSkipped = _mm256_and_ps(yGradients, masterMask);
	__m256 zGradientsSkipped = _mm256_and_ps(zGradients, masterMask);

	return { xGradientsSkipped, yGradientsSkipped, zGradientsSkipped };
}

static VelocityVectorsSIMD calculateViscositySIMDv2(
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

#endif
