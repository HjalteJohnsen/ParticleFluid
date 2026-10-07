#version 450

layout(location = 0) in float inColorR;
layout(location = 1) in float inColorG;
layout(location = 2) in float inColorB;
layout(location = 0) out vec4 outColor;

void main() {
    vec2 pointCoord = gl_PointCoord * 2.0 - 1.0;
    float radiusSquared = dot(pointCoord, pointCoord);

    if (radiusSquared > 1.0) {
        discard;
    }

    outColor = vec4(inColorR, inColorG, inColorB, 1.0);
}
