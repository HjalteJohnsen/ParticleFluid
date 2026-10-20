#pragma once

#ifndef STRUCTS_H

#define STRUCTS_H

#include <cstdint>
#include <immintrin.h>

struct VelocityVector {
	float Xvelocity = 0.0f;
	float Yvelocity = 0.0f;
	float Zvelocity = 0.0f;
	//float pad = 0.0f;
};

struct VelocityVectorsSIMD {
	__m256 x = { 0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f };
	__m256 y = { 0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f };
	__m256 z = { 0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f };
};

struct PositionVector {
	float x = 0.0f;
	float y = 0.0f;
	float z = 0.0f;
	//float pad = 0.0f;
};

struct PositionVectorsSIMD {
	__m256 x = { 0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f };
	__m256 y = { 0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f };
	__m256 z = { 0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f };
};

struct alignas(16) HashEntry {
	int32_t hash = 0;
	int32_t index = 0;
	int32_t pad1 = 0;
	int32_t pad2 = 0;
};

struct HashEntrySIMD {
	__m256i hash = { 0 };
	__m256i indices;
};


struct CellCoord {
	int x = 0;
	int y = 0;
	int z = 0;
};

struct CellCoordSIMD {
	__m256i x{0};
	__m256i y{0};
	__m256i z{0};
};

struct NeighborhoodSearch {
	int hashes[27]{ 0 };
	int startIdxs[27]{ 0 };
	int endIdxs[27]{ 0 };
};

struct Properties {
	float density = 0.0f;
	float pressure = 0.0f;
	float mass = 1.0f;
};

struct PropertiesSIMD {
	__m256 density = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
	__m256 pressure = { 0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f ,0.0f };
	__m256 mass = { 1.0f,1.0f ,1.0f ,1.0f ,1.0f ,1.0f ,1.0f ,1.0f };
};

struct SimParamsCPU {
	int particleCount;
	int gridDivisor;
	int gridDivisorSquare;
	int gridDivisorCubed;

	float influenceRadius;
	float densityVolume;
	float viscosityVolume;
	float viscosityForce;

	float derivativeScale;
	float targetDensity;
	float pressureMultiplier;
	float epsilon;
};

#endif STRUCTS_H