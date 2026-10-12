#pragma once

#include <iostream>
#include <fstream>
#include <string>
#include <algorithm>
#include <immintrin.h>
#include <cmath>
#include "structs.h"
#include "Application.h"

// Sometimes compilers will stop inlining, because it deems the function too big.
// This forces inlining always when the "inline" keyword is used.

#ifdef _MSC_VER
#define FORCE_INLINE __forceinline
#else
#define FORCE_INLINE __attribute__((always_inline)) inline
#endif

inline float clamp(float value, float minValue, float maxValue) {
	if (value < minValue) {
		return minValue;
	}

	if (value > maxValue) {
		return maxValue;
	}

	return value;
}



inline CellCoord computeCellCoord(const Application* app, const PositionVector& coords) {
	// Cache the runtime divisor
	const float gridDivisorF = static_cast<float>(app->gridDivisor);
	const float scale = gridDivisorF * 0.5f;
	const float maxGrid = gridDivisorF - 1.0f;

	// Use FMA (Fused Multiply-Add) logic: (coords * scale) + scale
	// Clamp using float boundaries to delay costly integer conversions
	int gridX = static_cast<int>(coords.x * scale + scale);//, 0.0f, maxGrid);
	int gridY = static_cast<int>(coords.y * scale + scale);//, 0.0f, maxGrid);
	int gridZ = static_cast<int>(coords.z * scale + scale);//, 0.0f, maxGrid);

	return { gridX, gridY, gridZ };
}


inline CellCoord computeCellCoordSIMD(
	const Application* app,
	int index
) {
	constexpr uint32_t gridDivisor = static_cast<uint32_t>(app->gridDivisor);

	constexpr float scale = static_cast<float>(gridDivisor) / 2.0f;
	constexpr int maxGrid = gridDivisor - 1;


	int gridX = static_cast<int>((app->predVerticesX[index] + 1.0f) * scale);
	int gridY = static_cast<int>((app->predVerticesY[index] + 1.0f) * scale);
	int gridZ = static_cast<int>((app->predVerticesZ[index] + 1.0f) * scale);

	CellCoord res = { 0 };
	res.x = gridX;
	res.y = gridY;
	res.z = gridZ;
	return res;
}

inline CellCoordSIMD computeCellCoordSIMDv2(
	const Application* app,
	__m256 xs,
	__m256 ys,
	__m256 zs
) {
	static constexpr float gridDivisorF = static_cast<float>(app->gridDivisor);
	static constexpr float scaleV = gridDivisorF * 0.5f;
	static constexpr float maxGridV = gridDivisorF - 1.0f;

	__m256 halfStep = _mm256_mul_ps(_mm256_set1_ps(app->stepSize), _mm256_set1_ps(2.0f));

	__m256 scale = _mm256_set1_ps(scaleV);

	__m256i resultX = _mm256_cvtps_epi32(_mm256_fmadd_ps(xs, scale, scale));
	__m256i resultY = _mm256_cvtps_epi32(_mm256_fmadd_ps(ys, scale, scale));
	__m256i resultZ = _mm256_cvtps_epi32(_mm256_fmadd_ps(zs, scale, scale));

	// Convert to integers in one shot
	CellCoordSIMD res = { 0 };
	res.x = resultX;
	res.y = resultY;
	res.z = resultZ;
	return res;
}


	// Brug std::clamp med rå floats ligesom i GLSL, og cast bagefter til int/uint
	/*
	int gridX = static_cast<int>(static_cast<int>((coords.x + 1.0f) * scale));
	int gridY = static_cast<int>(static_cast<int>((coords.y + 1.0f) * scale));
	int gridZ = static_cast<int>(static_cast<int>((coords.z + 1.0f) * scale));
	*/

	/*int maxIdx = gridDivisor - 1;
	gridX = clamp(gridX, 0, maxIdx);
	gridY = clamp(gridY, 0, maxIdx);
	gridZ = clamp(gridZ, 0, maxIdx);*/



inline CellCoord computeCellCoordSIMDv3(Application* app, int index) {
	constexpr uint32_t gridDivisor = static_cast<uint32_t>(app->gridDivisor);

	constexpr float scale = static_cast<float>(gridDivisor) / 2.0f;

	int gridX = static_cast<int>((app->sortedPredVerticesX[index] + 1.0f) * scale);
	int gridY = static_cast<int>((app->sortedPredVerticesY[index] + 1.0f) * scale);
	int gridZ = static_cast<int>((app->sortedPredVerticesZ[index] + 1.0f) * scale);

	CellCoord res = { 0 };
	res.x = gridX;
	res.y = gridY;
	res.z = gridZ;
	return res;
}

inline void computeCellCoordSIMDv4(Application* app, int index) {
	static constexpr uint32_t gridDivisor = static_cast<uint32_t>(app->gridDivisor);

	static constexpr float scale = static_cast<float>(gridDivisor) / 2.0f;

	app->cellCoordX[index] = static_cast<int>((app->sortedPredVerticesX[index] + 1.0f) * scale);
	app->cellCoordY[index] = static_cast<int>((app->sortedPredVerticesY[index] + 1.0f) * scale);
	app->cellCoordZ[index] = static_cast<int>((app->sortedPredVerticesZ[index] + 1.0f) * scale);
}

inline void computeCellCoordSIMDv5(
	Application* app,
	int i_start,
	int i_end
) {
	constexpr float gridDivisorF = static_cast<float>(app->gridDivisor);
	constexpr float scaleV = gridDivisorF * 0.5f;
	constexpr float maxGridV = gridDivisorF - 1.0f;

	__m256 halfStep = _mm256_mul_ps(_mm256_set1_ps(app->stepSize), _mm256_set1_ps(2.0f));
	__m256 scale = _mm256_set1_ps(scaleV);
	__m256i i_ends = _mm256_set1_epi32(i_end);

	for (int i = i_start; i < i_end; i += app->SIMDFactor) {
		__m256i SIMDindices = _mm256_setr_epi32(i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7);
		__m256i mask = _mm256_cmpgt_epi32(i_ends, SIMDindices);

		__m256i resultX = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_maskload_ps(&app->predVerticesX[i], mask), scale, scale));
		__m256i resultY = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_maskload_ps(&app->predVerticesY[i], mask), scale, scale));
		__m256i resultZ = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_maskload_ps(&app->predVerticesZ[i], mask), scale, scale));

		_mm256_maskstore_epi32(&app->cellCoordX[i], mask, resultX);
		_mm256_maskstore_epi32(&app->cellCoordY[i], mask, resultY);
		_mm256_maskstore_epi32(&app->cellCoordZ[i], mask, resultZ);
	}
}



// Known bug: quickly run into overflow with int datatype.
// Needs vulkan extension to have shader side support.
inline int computeGridHashkey(
	const Application* app,
	CellCoord* coords
) {
	constexpr int gridDivisor = app->gridDivisor;

	//int hash = (coords->x * 19 + coords->y * 23 + coords->z * 37);
	//int res = (coords->x * 19 + coords->y * (19 * 19) + coords->z * (19 * 19 * 19));
	//int res = hash;
	//int res = 0;
	//if (hash < 0) {
		//res = -hash;// % (app->cellCount);
	//}
	//else {
		//res = hash;
	//}
	//return res;
	return coords->x + coords->y * gridDivisor + coords->z * gridDivisor * gridDivisor;
}

inline __m256i computeGridHashkeySIMD(
	const Application* app,
	CellCoordSIMD* coords
) {
	__m256i divisorVector = _mm256_cvtps_epi32(app->gridDivisorVec);
	__m256i squareDivisorVector = _mm256_cvtps_epi32(app->gridDivisorSqVec);

	//__m256i zeros = _mm256_set1_epi32(0);

	__m256i x = coords->x;
	__m256i y = _mm256_mullo_epi32(coords->y, divisorVector);
	__m256i z = _mm256_mullo_epi32(coords->z, squareDivisorVector);

	//__m256i primeOne = _mm256_set1_epi32(1);
	//__m256i primeTwo = _mm256_set1_epi32(2);
	//__m256i primeThree = _mm256_set1_epi32(7);

	//__m256i x = _mm256_mullo_epi32(coords->x, primeOne);
	//__m256i y = _mm256_mullo_epi32(coords->y, primeTwo);
	//__m256i z = _mm256_mullo_epi32(coords->z, primeThree);

	__m256i res = _mm256_add_epi32(_mm256_add_epi32(x, y), z);

	//__m256i mask = _mm256_cmpgt_epi32(zeros, res);

	//res = _mm256_abs_epi32(res);

	return res;
}

inline void computeGridHashkeySIMDv2(
	Application* app,
	int i_start = 0,
	int i_end = 0
) {
	for (int i = i_start; i < i_end; i += app->SIMDFactor) {
		__m256i SIMDindices = _mm256_setr_epi32(i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7);
		__m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(i_end), SIMDindices);

		CellCoordSIMD temp;

		__m256i x = _mm256_maskload_epi32(&app->cellCoordX[i], mask);
		__m256i y = _mm256_maskload_epi32(&app->cellCoordY[i], mask);
		__m256i z = _mm256_maskload_epi32(&app->cellCoordZ[i], mask);

		temp.x = x;
		temp.y = y;
		temp.z = z;

		_mm256_maskstore_epi32(&app->hashValues[i], mask, computeGridHashkeySIMD(app, &temp));
	}
}

inline void clearStartIdxs(
	Application* app,
	int cellStart = 0,
	int cellEnd = 0
) {
	for (int i = cellStart; i < cellEnd; i++) {
		app->startIdxs[i] = -1;
	}
}

inline void clearEndIdxs(
	Application* app,
	int cellStart = 0,
	int cellEnd = 0
) {
	for (int i = cellStart; i < cellEnd; i++) {
		app->endIdxs[i] = -1;
	}
}

inline void clearStartIdxsSIMD(
	Application* app,
	int i_start = 0,
	int i_end = 0,
	int cellStart = 0,
	int cellEnd = 0
) {
	for (int i = cellStart; i < cellEnd; i++) {
		__m256i init = _mm256_set_epi32(-1, -1, -1, -1, -1, -1, -1, -1);
		_mm256_storeu_epi32(&app->startIdxs[i * 8], init);
	}
}

inline void clearEndIdxsSIMD(
	Application* app,
	const int& i_start = 0,
	const int& i_end = 0,
	const int& cellStart = 0,
	const int& cellEnd = 0
) {
	for (int i = cellStart; i < cellEnd; i++) {
		__m256i init = _mm256_set_epi32(-1, -1, -1, -1, -1, -1, -1, -1);
		_mm256_storeu_epi32(&app->startIdxs[i * 8], init);
	}
}

static inline void computeStartIdxs(
	Application* app,
	int i_start,
	int i_end
) {
	for (int i = i_start; i < i_end; i++) {
		int hash = app->sortedHashValues[i];

		//[[unlikely]] if (hash < 0 || hash >= app->cellCount) {
		//	//std::cout << "hi1" << std::endl;
		//	continue;
		//}

		[[unlikely]] if (i == 0) {
			//std::cout << "hi2" << std::endl;
			app->startIdxs[hash] = i;
			continue;
		}

		int lastHash = app->sortedHashValues[i - 1];

		if (hash != lastHash) {
			//std::cout << "hi3" << std::endl;
			app->startIdxs[hash] = i;
		}
	}
}

inline void computeStartIdxsv2(
	Application* app,
	int i_start = 0,
	int i_end = 0
) {
	__m256i i_end_v = _mm256_set1_epi32(i_end);

	for (int i = i_start; i < i_end; i++) {

		//[[unlikely]] if (hash < 0 || hash >= app->cellCount) {
		//	//std::cout << "hi1" << std::endl;
		//	continue;
		//}

		[[unlikely]] if (i == 0) {
			app->startIdxs[app->sortedHashValues[i]] = i;
			continue;
		}

		//__m256i temp = _mm256_maskload_epi32();
		__m256i hash = _mm256_set1_epi32(app->sortedHashValues[i]);

		__m256i particleIndices = _mm256_add_epi32(_mm256_set1_epi32(i), app->SIMDindices);

		__m256i idxMask = _mm256_cmpgt_epi32(i_end_v, particleIndices);

		__m256i hashMask = _mm256_cmpeq_epi32(_mm256_maskload_epi32(&app->sortedHashValues[i], idxMask), hash);

		if (_mm256_movemask_ps(_mm256_castsi256_ps(hashMask)) == 0xFF) {
			i += 7;
			continue;
		}
		for (int j = 0; j < 8 && ((i + j) < i_end); j++) {
			int hash = app->sortedHashValues[i + j];
			int lastHash = app->sortedHashValues[i + j - 1];

			if (hash != lastHash) {
				app->startIdxs[hash] = i + j;
			}
		}
	}
}

static inline void computeEndIdxs(
	const Application* app,
	const int& i_start = 0,
	const int& i_end = 0
) {
	for (int i = i_start; i < i_end; i++) {
		//int hash = app->hashes[i].hash;
		int hash = app->sortedHashValues[i];

		//[[unlikely]] if (hash < 0 || hash >= app->cellCount) {
		//	continue;
		//}

		[[unlikely]] if ((i == (app->vertexCount - 1)) ) {
			app->endIdxs[hash] = i;
			continue;
		}

		int nextHash = app->sortedHashValues[i + 1];

		if (hash != nextHash) {
			app->endIdxs[hash] = i;
		}
	}
}

inline void computeEndIdxsv2(
	Application* app,
	int i_start = 0,
	int i_end = 0
) {
	__m256i i_end_v = _mm256_set1_epi32(i_end);

	for (int i = i_start; i < i_end; i++) {
		//[[unlikely]] if (hash < 0 || hash >= app->cellCount) {
		//	continue;
		//}

		[[unlikely]] if (i == (app->vertexCount - 1)) {
			app->endIdxs[app->sortedHashValues[i]] = i;
			continue;
		}

		__m256i hash = _mm256_set1_epi32(app->sortedHashValues[i]);

		__m256i particleIndices = _mm256_add_epi32(_mm256_set1_epi32(i), app->SIMDindices);

		__m256i idxMask = _mm256_cmpgt_epi32(i_end_v, particleIndices);

		__m256i hashMask = _mm256_cmpeq_epi32(_mm256_maskload_epi32(&app->sortedHashValues[i], idxMask), hash);

		if (_mm256_movemask_ps(_mm256_castsi256_ps(hashMask)) == 0xFF) {
			i += 7;
			continue;
		}

		for (int j = 0; j < 8 && ((i + j) < i_end - 2); j++) {
			int hash = app->sortedHashValues[i + j];

			int nextHash = app->sortedHashValues[i + j + 1];

			if (hash != nextHash) {
				app->endIdxs[hash] = i + j;
			}
		}
	}
}

inline void computeStartIdxsSIMD(
	Application* app,
	int i_start = 0,
	int i_end = 0,
	int cellStart = 0,
	int cellEnd = 0
) {
	if (!app->multithread) {
		i_end = app->vertexCount;
		cellEnd = app->cellCount;
		for (int i = cellStart; i < cellEnd; i++) {
			app->startIdxs[i] = -1;
		}
	}

	// We want to recover affected particles from the hash
	// Assume the array of hashes is sorted!
	// Intuition: array mapping a hash value to an index i
	// start at "i" in the sorted hash list until
	// the hash value found at "i" is larger than the initial hash.
	for (int i = i_start; i < i_end; i++) {
		HashEntry hashEntry = app->hashes[i];
		int hash = hashEntry.hash;
		//int index = hashEntry.index;

		if (hash < 0 || hash >= app->cellCount) {
			continue;
		}

		if (i == 0) {
			app->startIdxs[hash] = i;
			continue;
		}

		int lastHash = app->hashes[i - 1].hash;

		if (hash != lastHash) {
			app->startIdxs[hash] = i;
		}
	}
}

inline void computeArrayOfHashes(
	Application* app,
	int i_start = 0,
	int i_end = 0
) {
	if (!app->multithread) {
		i_end = app->vertexCount;
	}
	for (int i = i_start; i < i_end; i++) {
		CellCoord coords = computeCellCoord(app, app->predVertices[i]);
		app->hashes[i].hash = computeGridHashkey(app, &coords);
		app->hashes[i].index = i;
	}
}

inline void computeArrayOfHashesSIMD(
	const Application* app,
	const int& i_start = 0,
	const int& i_end = 0
) {
	for (int i = i_start; i < i_end; i++) {
		CellCoord coords = computeCellCoordSIMD(app, i);
		app->hashValues[i] = computeGridHashkey(app, &coords);
		app->hashIndices[i] = i;
		//app->hashes[i].hash = computeGridHashkey(app, &coords);
		//app->hashes[i].index = i;
	}
}

inline void computeArrayOfHashesSIMDv2(
	Application* app,
	int i_start = 0,
	int i_end = 0
) {
	const __m256i sequence = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

	const float offsetVal = 3.0f;

	for (int i = i_start; i < i_end; i += app->SIMDFactor) {
		__m256i SIMDindices = _mm256_add_epi32(_mm256_set1_epi32(i), sequence);
		__m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(i_end), SIMDindices);

		__m256 xs = _mm256_maskload_ps(&app->predVerticesX[i], mask);
		__m256 ys = _mm256_maskload_ps(&app->predVerticesY[i], mask);
		__m256 zs = _mm256_maskload_ps(&app->predVerticesZ[i], mask);

		xs = _mm256_add_ps(_mm256_set1_ps(offsetVal), xs);
		ys = _mm256_add_ps(_mm256_set1_ps(offsetVal), ys);
		zs = _mm256_add_ps(_mm256_set1_ps(offsetVal), zs);

		CellCoordSIMD coords = computeCellCoordSIMDv2(app, xs, ys, zs);

		alignas (32) int hashVals[app->SIMDFactor];
		_mm256_maskstore_epi32(hashVals, mask, computeGridHashkeySIMD(app, &coords));
		
		//alignas (32) int cellCoordsX[app->SIMDFactor];
		//alignas (32) int cellCoordsY[app->SIMDFactor];
		//alignas (32) int cellCoordsZ[app->SIMDFactor];

		//_mm256_maskstore_epi32(cellCoordsX, mask, coords.x);
		//_mm256_maskstore_epi32(cellCoordsY, mask, coords.y);
		//_mm256_maskstore_epi32(cellCoordsZ, mask, coords.z);

		for (int j = 0; j < app->SIMDFactor && i + j < i_end; j++) {
			app->hashValues[i + j] = hashVals[j];
			app->hashIndices[i + j] = i + j;
		}
	}
}


inline bool isCellInBounds(Application* app, CellCoord* coords) {
	int divisor = app->gridDivisor;
	return coords->x >= 0 && coords->x < divisor
		&& coords->y >= 0 && coords->y < divisor
		&& coords->z >= 0 && coords->z < divisor;
}
