#version 330 core

layout(location = 0) in vec2 aCellUv;
layout(location = 1) in vec2 aLocal;
layout(location = 2) in vec4 aRandom;

uniform mat4 uMVP;
uniform sampler2D uImageTex;
uniform sampler2D uDepthTex;
uniform vec2 uWorldHalfSize;
uniform float uTime;
uniform float uIntro;

uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;

uniform int uDirection;        // 0: Yatay, 1: Dikey, 2: Çift Eksen
uniform float uStreakThreshold;
uniform float uStreakLength;
uniform float uStreakSpeed;
uniform float uStreakThickness;
uniform float uDepthScale;
uniform float uCellStep;
uniform float uDensityEnergy;
uniform float uAudioBass;
uniform float uAudioMid;

out vec2 vLocal;
out vec3 vColor;
out float vAlpha;
out float vPhase;

void main() {
    vec4 img = texture(uImageTex, aCellUv);
    if (img.a < 0.12) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vAlpha = 0.0;
        vLocal = aLocal;
        vColor = vec3(0.0);
        vPhase = 0.0;
        return;
    }

    float lum = dot(img.rgb, vec3(0.299, 0.587, 0.114));
    // Yalnızca eşiğin ÜZERİNDEKİ parlak noktalardan ince kinetik ışık iplikçikleri fışkırır!
    float excess = smoothstep(uStreakThreshold, min(uStreakThreshold + 0.25, 1.0), lum);
    if (excess < 0.04) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vAlpha = 0.0;
        vLocal = aLocal;
        vColor = vec3(0.0);
        vPhase = 0.0;
        return;
    }

    float depth = texture(uDepthTex, aCellUv).r - 0.5;
    vec2 baseXY = (aCellUv * 2.0 - 1.0) * uWorldHalfSize;

    // Açılış akışı (uIntro)
    float delay = aRandom.x * 0.30;
    float prog = clamp((uIntro - delay) / max(1.0 - delay, 0.001), 0.0, 1.0);
    float ease = 1.0 - pow(1.0 - prog, 3.0);

    float t = uTime * uStreakSpeed;
    float pulse = 0.45 + 0.55 * sin(t * (2.0 + aRandom.y * 2.4) + aRandom.z * 6.283);

    bool isVertical = (uDirection == 1) || (uDirection == 2 && aRandom.w > 0.5);
    vec2 axis = isVertical ? vec2(0.0, 1.0) : vec2(1.0, 0.0);
    vec2 perp = vec2(-axis.y, axis.x);

    // Jilet gibi ince, zarif anamorfik ışık iplikçikleri (asla kareli örgü oluşturmaz)
    float halfLen = uStreakLength * 0.26 * excess * (0.45 + 0.90 * aRandom.z) * (0.60 + 0.55 * pulse) * ease * (1.0 + uAudioBass * 0.55);
    float halfThick = uCellStep * 0.22 * uStreakThickness * (0.55 + 0.45 * excess) * (1.0 + uAudioMid * 0.20);

    // Akış yönünde hafif kayma (pixel-sort uzaması)
    float drift = (0.35 + 0.35 * sin(t * 1.6 + aRandom.x * 6.283)) * halfLen * 0.55;
    vec3 center = vec3(baseXY + axis * drift, depth * uDepthScale + 0.03 + excess * 0.06);

    // Fare itme
    vec2 diff = center.xy - uMouseWorld.xy;
    float dist = length(diff);
    float falloff = smoothstep(uMouseRadius, 0.0, dist);
    float repel = falloff * falloff * (3.0 - 2.0 * falloff) * uMouseForce * uMouseActive;
    vec2 pushDir = dist > 0.0005 ? (diff / dist) : perp;
    center.xy += pushDir * (repel * 0.14);
    center.z += repel * 0.14;

    vec2 offset = axis * (aLocal.x * halfLen) + perp * (aLocal.y * halfThick);
    gl_Position = uMVP * vec4(center.xy + offset, center.z, 1.0);

    vec3 richCol = pow(max(img.rgb, vec3(0.0)), vec3(1.18));
    float energy = (0.55 + 0.65 * pulse + repel * 0.6) * excess * uDensityEnergy;
    vColor = richCol * energy;
    vAlpha = img.a * ease * excess;
    vLocal = aLocal;
    vPhase = aRandom.y * 6.283 + t * 3.2;
}
