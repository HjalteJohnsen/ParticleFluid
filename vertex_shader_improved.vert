#version 450

layout(location = 0) in float inPositionX;
layout(location = 1) in float inPositionY;
layout(location = 2) in float inPositionZ;
layout(location = 3) in float inVelocityX;
layout(location = 4) in float inVelocityY;
layout(location = 5) in float inVelocityZ;

layout(location = 0) out vec3 outColor;

void main() {
    gl_Position = vec4(inPositionX, inPositionY, inPositionZ, 1.0);
    gl_PointSize = 5.0;

    float speed = length(vec3(inVelocityX, inVelocityY, inVelocityZ));

    // Juster denne værdi efter din simulation.
    // Lavere værdi gør partikler hurtigere røde.
    float maxVisibleSpeed = 0.02;
    float t = clamp(speed / maxVisibleSpeed, 0.0, 1.0);

    vec3 slowColor = vec3(0.05, 0.10, 0.75);
    vec3 fastColor = vec3(1.0, 1.0, 1.0);

    if (t < 0.5) {
        outColor = mix(slowColor, fastColor, t * 2.0);
    } else {
        outColor = mix(slowColor, fastColor, t * 2.0);
    }
}
