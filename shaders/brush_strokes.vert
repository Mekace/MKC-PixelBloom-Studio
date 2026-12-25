#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec3 aTangentEdge; // xy: birim kontur tanjantı, z: kenar şiddeti (0..1)
layout(location = 3) in vec2 aLocal;       // x: çizgi boyunca (-1..1), y: kalınlık (-1..1)
layout(location = 4) in vec4 aRandom;      // r0: faz, r1: uzunluk varyasyonu, r2: açı sapması, r3: intro/parıltı

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;
uniform vec2 uWorldHalfSize;

uniform float uStrokeLength;
uniform float uStrokeThickness;
uniform float uBristleJitter;
uniform float uSwayStrength;
uniform float uDepthScale;
uniform float uBrightness;

uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;

uniform float uAudioBass;
uniform float uAudioMid;
uniform float uAudioTreble;

out vec2 vLocal;
out vec3 vColor;
out float vAlpha;
out float vEdge;

void main() {
    float lum = dot(aColor, vec3(0.299, 0.587, 0.114));
    vec2 normUv = clamp((aPos.xy / max(uWorldHalfSize, vec2(0.001))) * 0.5 + 0.5, 0.0, 1.0);
    vec3 targetPos = vec3(aPos.xy, aPos.z * uDepthScale);

    // 5 Sinematik Intro Modu
    vec3 center = targetPos;
    float ease = 1.0;
    float introAlpha = 1.0;
    float introGlow = 0.0;

    if (uIntro < 0.999) {
        if (uIntroMode == 0) {
            float stagger = aRandom.x * 0.34;
            float prog = clamp((uIntro - stagger) / max(1.0 - stagger, 0.001), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.2);
            float sf = 1.0 - ease;
            float ang = aRandom.y * 6.2831853 + sf * 2.2;
            center += vec3(cos(ang), sin(ang), (aRandom.w - 0.5) * 1.8) * (0.45 + aRandom.z * 1.2) * sf;
            introAlpha = smoothstep(0.0, 0.20, prog);
        } else if (uIntroMode == 1) {
            float delay = normUv.y * 0.62 + abs(normUv.x - 0.5) * 0.12 + aRandom.x * 0.08;
            float prog = clamp((uIntro - delay) / max(0.32, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            center.x *= mix(0.68, 1.0, ease);
            center.y -= (1.0 - ease) * 0.16;
            introAlpha = smoothstep(0.0, 0.28, prog);
            introGlow = sin(prog * 3.14159265) * 0.45;
        } else if (uIntroMode == 2) {
            float delay = (1.0 - normUv.y) * 0.34 + aRandom.x * 0.18;
            float prog = clamp((uIntro - delay) / max(0.40, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.3);
            float side = (aRandom.y > 0.5) ? 1.0 : -1.0;
            center.x += side * (1.0 - ease) * (0.80 + aRandom.z * 0.50);
            introAlpha = smoothstep(0.0, 0.25, prog);
            introGlow = sin(prog * 3.14159265) * 0.40;
        } else if (uIntroMode == 3) {
            float rad = clamp(length(normUv - 0.5) * 1.42, 0.0, 1.0);
            float delay = rad * 0.50 + aRandom.x * 0.10;
            float prog = clamp((uIntro - delay) / max(0.38, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            center.xy *= mix(0.22, 1.0, ease);
            introAlpha = smoothstep(0.0, 0.25, prog);
            introGlow = sin(prog * 3.14159265) * 0.45;
        } else {
            float delay = (1.0 - lum) * 0.46 + (normUv.x * 0.45 + normUv.y * 0.55) * 0.24;
            float prog = clamp((uIntro - delay) / max(0.28, 1.0 - delay), 0.0, 1.0);
            ease = prog * prog * (3.0 - 2.0 * prog);
            introAlpha = ease;
            introGlow = sin(prog * 3.14159265) * 0.60;
        }
    }

    // Kokina tarzı alttan sabitlenen organik rüzgar / buket salınımı (gust)
    float heightFactor = normUv.y * normUv.y;
    float gustX = sin(uTime * 1.45 + normUv.y * 2.6 + aRandom.x * 1.5) * 0.032
                + cos(uTime * 2.30 + normUv.x * 3.2) * 0.014;
    float gustY = cos(uTime * 1.20 + normUv.x * 2.4) * 0.012;
    float audioGust = 1.0 + uAudioBass * 0.85;
    center.x += gustX * uSwayStrength * heightFactor * ease * audioGust;
    center.y += gustY * uSwayStrength * heightFactor * ease;
    center.z += sin(uTime * 1.1 + normUv.x * 3.5 + normUv.y * 2.5) * 0.022 * uSwayStrength * heightFactor;

    // Fare itme etkileşimi
    vec2 diff = center.xy - uMouseWorld.xy;
    float dist = length(diff);
    float falloff = smoothstep(uMouseRadius, 0.0, dist);
    float repel = falloff * falloff * (3.0 - 2.0 * falloff) * uMouseForce * uMouseActive;
    vec2 pushDir = dist > 0.0005 ? (diff / dist) : vec2(0.0, 1.0);
    center.xy += pushDir * (repel * 0.14);
    center.z += repel * 0.14;

    // Kontur tanjantı + kenarlarda hafif tüy/saçak açılımı (kokina dokusu!)
    vec2 tang = aTangentEdge.xy;
    float edgeMag = aTangentEdge.z;
    float jitterAng = (aRandom.z - 0.5) * uBristleJitter * (0.45 + 1.15 * edgeMag)
                    + sin(uTime * 2.2 + aRandom.x * 6.283) * 0.08 * uSwayStrength * (0.3 + edgeMag);
    float cj = cos(jitterAng);
    float sj = sin(jitterAng);
    vec2 dir = normalize(vec2(tang.x * cj - tang.y * sj, tang.x * sj + tang.y * cj));
    vec2 perp = vec2(-dir.y, dir.x);

    // Çizgi uzunluğu ve kalınlığı (kenar saçakları biraz daha ince ve zarif)
    float halfLen = uStrokeLength * 0.018 * (0.60 + 0.85 * aRandom.y) * (1.0 + 0.30 * edgeMag) * mix(0.25, 1.0, ease) * (1.0 + uAudioMid * 0.25);
    float halfThick = uStrokeThickness * 0.0026 * (0.72 + 0.55 * aRandom.w) * (1.0 - 0.20 * edgeMag);

    vec2 offset = dir * (aLocal.x * halfLen) + perp * (aLocal.y * halfThick);
    gl_Position = uMVP * vec4(center.xy + offset, center.z, 1.0);

    // Doğal ışık/gölge resimsel fırça tonlaması
    float shade = 0.80 + 0.34 * aRandom.w + 0.22 * lum;
    vec3 richCol = pow(max(aColor, vec3(0.0)), vec3(1.04)) * shade;
    vColor = richCol * uBrightness * (1.0 + introGlow + repel * 0.40 + uAudioTreble * 0.35);
    vAlpha = clamp(introAlpha * (0.74 + 0.26 * (1.0 - edgeMag)), 0.0, 1.0);
    vLocal = aLocal;
    vEdge = edgeMag;
}
