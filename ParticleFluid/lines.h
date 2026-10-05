#pragma once

inline float computeIntersectionScalar(
	float startPosX, float startPosY, float startPosZ,
	float endPosX, float endPosY, float endPosZ,
	float startVeloX, float startVeloY, float startVeloZ,
	float endVeloX, float endVeloY, float endVeloZ
) {
	// difference vector
	float dX = (endPosX - startPosX);
	float dY = (endPosY - startPosY);
	float dZ = (endPosZ - startPosZ);

	// dist X v_2
	float temp1x = dY * endVeloZ - dZ * endVeloY;
	float temp1y = dZ * endVeloX - dX * endVeloZ;
	float temp1z = dX * endVeloY - dY * endVeloX;

	// v_0 X v_2
	float temp2x = startVeloY * endVeloZ - startVeloZ * endVeloY;
	float temp2y = startVeloZ * endVeloX - startVeloX * endVeloZ;
	float temp2z = startVeloX * endVeloY - startVeloY * endVeloX;

	// Squared norm of the cross product of the velocity vectors
	float sqNorm = (temp2x * temp2x) + (temp2y * temp2y) + (temp2z * temp2z);

	if (sqNorm > 1e7f || sqNorm < 1e-4f) {
		// Linjerne er parallelle eller en hastighed er nul.
		// En god standardløsning er at returnere 0.5f, hvilket placerer 
		// kontrolpunktet P_1 præcis midt imellem start og slut.
		return 0.5f;
	}

	// Intersection Scalar
	float s = (temp1x * temp2x + temp1y * temp2y + temp1z * temp2z) / sqNorm;

	return s;
}

inline float bezierFormula(
	float p_0Val,
	float p_1Val,
	float p_2Val,
	float t
) {
	float oneMinusT = (1 - t);
	float oneMinusTSq = (1 - t) * (1 - t);
	float TSq = t * t;

	return oneMinusTSq * p_0Val + 2 * oneMinusT * t * p_1Val + TSq * p_2Val;
}