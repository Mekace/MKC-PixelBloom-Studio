#version 330 core

layout(location = 0) in vec2 aPos; // [-1, 1] quad

uniform mat4 uMVP;
uniform vec2 uWorldHalfSize;

out vec2 vUv;

void main() {
    vec3 worldPos = vec3(aPos.x * uWorldHalfSize.x, aPos.y * uWorldHalfSize.y, 0.0);
    gl_Position = uMVP * vec4(worldPos, 1.0);
    vUv = aPos * 0.5 + 0.5;
}
