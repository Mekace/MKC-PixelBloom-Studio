#version 330 core

layout(location = 0) in vec2 aWordCenterUv; // Kelime merkezinin görseldeki UV'si (intro/derinlik için)
layout(location = 1) in vec2 aPixelUv;      // Bu köşenin görseldeki gerçek piksel UV'si (keskin siluet için)
layout(location = 2) in vec2 aAtlasUv;      // Font atlasındaki kesin UV
layout(location = 3) in vec4 aRandom;       // Rastgelelik (faz, dağılma açısı, yarıçap, varyasyon)

uniform mat4 uMVP;
uniform sampler2D uImageTex;
uniform sampler2D uDepthTex;
uniform vec2 uWorldHalfSize;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;

uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;

uniform float uFontScale;
uniform float uDepthScale;
uniform float uWaveSpeed;
uniform float uWaveAmount;
uniform float uAudioBass;
uniform float uAudioMid;

out vec2 vAtlasUv;
out vec2 vPixelUv;
out float vEase;
out float vGlowBoost;

void main() {
    float depth = texture(uDepthTex, aWordCenterUv).r - 0.5;
    vec2 centerXY = (aWordCenterUv * 2.0 - 1.0) * uWorldHalfSize;
    vec2 cornerXY = (aPixelUv * 2.0 - 1.0) * uWorldHalfSize;
    vec2 localOffset = (cornerXY - centerXY) * uFontScale;

    // Seçilebilir 5 Sinematik Intro Modu
    vec3 center = vec3(centerXY, depth * uDepthScale);
    float ease = 1.0;
    float introGlow = 0.0;

    if (uIntro < 0.999) {
        if (uIntroMode == 0) {
            float delay = aRandom.x * 0.34;
            float prog = clamp((uIntro - delay) / max(1.0 - delay, 0.001), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            float scatter = 1.0 - ease;
            float ang = aRandom.y * 6.2831853 + scatter * 2.1 * (aRandom.w - 0.5);
            float rad = 0.40 + aRandom.z * 1.15;
            center.xy += vec2(cos(ang), sin(ang)) * rad * scatter;
            center.z += (aRandom.w - 0.5) * 1.6 * scatter;
        } else if (uIntroMode == 1) {
            float delay = aWordCenterUv.y * 0.62 + aRandom.x * 0.08;
            float prog = clamp((uIntro - delay) / max(0.32, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            center.x *= mix(0.75, 1.0, ease);
            center.y -= (1.0 - ease) * 0.14;
            introGlow = sin(prog * 3.14159265) * 0.55;
        } else if (uIntroMode == 2) {
            // Yatay Işık Akışı (arpita_techai tarzı satır satır yatay kayma!)
            float delay = (1.0 - aWordCenterUv.y) * 0.36 + aRandom.x * 0.18;
            float prog = clamp((uIntro - delay) / max(0.40, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.4);
            float side = (aWordCenterUv.x > 0.5) ? 1.0 : -1.0;
            center.x += side * (1.0 - ease) * (0.95 + aRandom.z * 0.45);
            introGlow = sin(prog * 3.14159265) * 0.50;
        } else if (uIntroMode == 3) {
            float radial = clamp(length(aWordCenterUv - 0.5) * 1.42, 0.0, 1.0);
            float delay = radial * 0.50 + aRandom.x * 0.10;
            float prog = clamp((uIntro - delay) / max(0.38, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            center.xy *= mix(0.25, 1.0, ease);
            introGlow = sin(prog * 3.14159265) * 0.55;
        } else {
            float delay = (aWordCenterUv.x * 0.45 + aWordCenterUv.y * 0.55) * 0.55 + aRandom.x * 0.12;
            float prog = clamp((uIntro - delay) / max(0.32, 1.0 - delay), 0.0, 1.0);
            ease = prog * prog * (3.0 - 2.0 * prog);
            introGlow = sin(prog * 3.14159265) * 0.75;
        }
    }

    // Organik 2.5D nefes ve hafif dalgalanma (satırlar dikeyde çakışmaz)
    float t = uTime * uWaveSpeed;
    float waveX = sin(aWordCenterUv.y * 5.0 + t * 1.15) * 0.008 * uWaveAmount;
    float waveY = cos(aWordCenterUv.x * 4.5 - t * 0.95) * 0.003 * uWaveAmount;
    float waveZ = sin((aWordCenterUv.x + aWordCenterUv.y) * 4.5 + t * 1.4) * 0.045 * uWaveAmount;
    center += vec3(waveX, waveY, waveZ) * ease * (1.0 + uAudioBass * 0.45);

    // Fare itme etkileşimi
    vec2 diff = center.xy - uMouseWorld.xy;
    float dist = length(diff);
    float falloff = smoothstep(uMouseRadius, 0.0, dist);
    float repel = falloff * falloff * (3.0 - 2.0 * falloff) * uMouseForce * uMouseActive;
    vec2 pushDir = dist > 0.0005 ? (diff / dist) : vec2(0.0, 1.0);
    center.xy += pushDir * (repel * 0.15);
    center.z += repel * 0.16;

    // Hafif ses / intro ölçeği
    float scaleDyn = mix(0.60, 1.0, ease) * (1.0 + uAudioMid * 0.14);
    vec3 worldPos = vec3(center.xy + localOffset * scaleDyn, center.z);
    gl_Position = uMVP * vec4(worldPos, 1.0);

    vAtlasUv = aAtlasUv;
    vPixelUv = aPixelUv;
    vEase = ease;
    vGlowBoost = 1.0 + introGlow + repel * 0.55 + 0.12 * sin(t * 1.9 + aRandom.z * 6.283);
}
