#version 330 core

layout(location = 0) in vec2 aMeshUv; // -0.18 .. 1.18 (dışa taşan ipek duman alanı dahil!)

uniform mat4 uMVP;
uniform sampler2D uDepthTex;
uniform vec2 uWorldHalfSize;
uniform float uDepthScale;
uniform float uTime;
uniform float uSmokeSpeed;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;

out vec2 vImgUv;
out vec2 vWorldXY;

void main() {
    vImgUv = aMeshUv;
    vec2 xy = (aMeshUv * 2.0 - 1.0) * uWorldHalfSize;

    // Görsel sınırlarının içinde yumuşak 2.5D cam kabartma derinliği
    vec2 clampedUv = clamp(aMeshUv, 0.002, 0.998);
    float inBounds = step(0.0, aMeshUv.x) * step(aMeshUv.x, 1.0) * step(0.0, aMeshUv.y) * step(aMeshUv.y, 1.0);
    float depth = (texture(uDepthTex, clampedUv).r - 0.5) * inBounds;

    float t = uTime * uSmokeSpeed;
    float sway = sin(aMeshUv.y * 4.0 - t * 1.1) * 0.018;

    vec2 diff = xy - uMouseWorld.xy;
    float dist = length(diff);
    float repel = smoothstep(uMouseRadius, 0.0, dist);
    repel = repel * repel * uMouseForce * uMouseActive;

    vec3 pos = vec3(xy, depth * uDepthScale + sway + repel * 0.14);
    vWorldXY = xy;
    gl_Position = uMVP * vec4(pos, 1.0);
}
