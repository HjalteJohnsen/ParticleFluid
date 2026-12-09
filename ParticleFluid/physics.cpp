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
	int index = idx;

	float density = 0.0f;
	constexpr int64_t gridDivisor = app->gridDivisor;
	constexpr float scalar = (2.0f / gridDivisor);
	constexpr float mass = 1.0f;

	constexpr float infRadiusSq = app->influenceRadius * app->influenceRadius;

	float refVertexX = app->sortedPredVerticesX[index];
	float refVertexY = app->sortedPredVerticesY[index];
	float refVertexZ = app->sortedPredVerticesZ[index];

	for (int i = 0; i < 27; i++) {
		int startIdx = app->cellData[idx].startIdxs[i];
		int endIdx = app->cellData[idx].endIdxs[i];

		//if (startIdx < 0) {
		//	continue;
		//}

		//for (int i = 0; i < app->vertexCount; i++) {
		for (int i = startIdx; i <= endIdx; i++) {
			int particleIndex = i;

			float deltax = refVertexX - app->sortedVerticesX[particleIndex];
			float deltay = refVertexY - app->sortedVerticesY[particleIndex];
			float deltaz = refVertexZ - app->sortedVerticesZ[particleIndex];

			float dstSq = (deltax) * (deltax)+(deltay) * (deltay)+(deltaz) * (deltaz);

			float dst = std::sqrt(dstSq);

			float influence = densitySmoothing(*app, dst);
			density += mass * influence;
		}
	}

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

	//int index = app->indices[idx];
	int index = idx;

	float refVertexX = app->sortedPredVerticesX[index];
	float refVertexY = app->sortedPredVerticesY[index];
	float refVertexZ = app->sortedPredVerticesZ[index];

	//PositionVector refVertex = app->predVertices[index];

	for (int i = 0; i < 27; i++) {

		int startIdx = app->cellData[idx].startIdxs[i];
		int endIdx = app->cellData[idx].endIdxs[i];

		//if (startIdx < 0) {
		//	continue;
		//}

		//for (int i = 0; i < app->vertexCount; i++) {
		for (int i = startIdx; i <= endIdx; i++) {
			//int particleIndex = app->indices[i];
			int particleIndex = i;

			float deltax = refVertexX - app->sortedVerticesX[particleIndex];
			float deltay = refVertexY - app->sortedVerticesY[particleIndex];
			float deltaz = refVertexZ - app->sortedVerticesZ[particleIndex];

			float dstSq = (deltax) * (deltax)+(deltay) * (deltay)+(deltaz) * (deltaz);

			if (dstSq > radiusSq) {
				continue;
			}

			if (index == particleIndex) {
				continue;
			}

			float density = app->sortedVertexDensities[particleIndex];
			//if (density <= 0.000001f) {
			//	continue;
			//}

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

			float mass = 1; //app->properties[particleIndex].mass;

			float pressureA = app->sortedVertexPressures[index];
			float pressureB = app->sortedVertexPressures[particleIndex];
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

	//int index = app->indices[idx];
	int index = idx;

	float refVertexX = app->sortedPredVerticesX[index];
	float refVertexY = app->sortedPredVerticesY[index];
	float refVertexZ = app->sortedPredVerticesZ[index];

	//PositionVector refVertex = app->predVertices[index];

	float refVeloX = app->sortedVelocitiesX[index];
	float refVeloY = app->sortedVelocitiesY[index];
	float refVeloZ = app->sortedVelocitiesZ[index];

	//VelocityVector refVelocity = app->velocities[index];

	for (int i = 0; i < 27; i++) {

		int startIdx = app->cellData[idx].startIdxs[i];
		int endIdx = app->cellData[idx].endIdxs[i];

		if (startIdx < 0) {
			continue;
		}

		for (int i = 0; i < app->particleCount; i++) {
		//for (int i = startIdx; i < endIdx; i++) {
			//int particleIndex = app->indices[i];
			int particleIndex = i;

			float deltax = refVertexX - app->sortedVerticesX[particleIndex];
			float deltay = refVertexY - app->sortedVerticesY[particleIndex];
			float deltaz = refVertexZ - app->sortedVerticesZ[particleIndex];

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

			float pVeloX = app->sortedVelocitiesX[particleIndex];
			float pVeloY = app->sortedVelocitiesY[particleIndex];
			float pVeloZ = app->sortedVelocitiesZ[particleIndex];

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