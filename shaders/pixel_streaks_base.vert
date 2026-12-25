#version 330 core

layout(location = 0) in vec2 aUv;

uniform mat4 uMVP;
uniform sampler2D uDepthTex;
uniform vec2 uWorldHalfSize;
uniform float uDepthScale;
uniform float uTime;
uniform float uStreakSpeed;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;

out vec2 vUv;
out vec2 vWorldXY;

void main() {
    vUv = aUv;
    vec2 xy = (aUv * 2.0 - 1.0) * uWorldHalfSize;
    float depth = texture(uDepthTex, aUv).r - 0.5;

    // Fare yaklaşımında hafif 2.5D kabartma dalgası
    vec2 diff = xy - uMouseWorld.xy;
    float dist = length(diff);
    float falloff = smoothstep(uMouseRadius, 0.0, dist);
    float repel = falloff * falloff * uMouseForce * uMouseActive;

    float wave = sin(aUv.y * 10.0 - uTime * uStreakSpeed * 1.2) * 0.012;
    vec3 pos = vec3(xy, depth * uDepthScale + wave + repel * 0.14);
    vWorldXY = xy;
    gl_Position = uMVP * vec4(pos, 1.0);
}
