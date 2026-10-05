#version 450

layout(location = 0) in vec3 inColor;
layout(location = 0) out vec4 outColor;

void main() {
    vec2 pointCoord = gl_PointCoord * 2.0 - 1.0;
    float radiusSquared = dot(pointCoord, pointCoord);

    if (radiusSquared > 1.0) {
        discard;
    }

    outColor = vec4(inColor, 1.0);
}