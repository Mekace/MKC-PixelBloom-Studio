#version 330 core

layout(location = 0) in vec2 aUv;

uniform mat4 uMVP;
uniform sampler2D uDepthTex;
uniform vec2 uWorldHalfSize;
uniform float uDepthScale;
uniform float uTime;
uniform float uWaveSpeed;

out vec2 vUv;
out vec2 vWorldXY;

void main() {
    vUv = aUv;
    vec2 xy = (aUv * 2.0 - 1.0) * uWorldHalfSize;
    float depth = texture(uDepthTex, aUv).r - 0.5;
    float ripple = sin(aUv.x * 5.0 + aUv.y * 4.0 - uTime * uWaveSpeed * 1.4) * 0.025;

    // Duman katmanı elmas ızgarasının hemen arkasında 2.5D kabartma ile hareket eder
    vec3 pos = vec3(xy, depth * uDepthScale * 0.85 - 0.04 + ripple);
    vWorldXY = xy;
    gl_Position = uMVP * vec4(pos, 1.0);
}
