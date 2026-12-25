#version 330 core

layout(location = 0) in vec3 aPos;        // 3B buket kubbesindeki kıvrılmış konum
layout(location = 1) in vec2 aImgUv;      // Kullanıcının yüklediği görseldeki kesin piksel UV'si
layout(location = 2) in vec2 aLocalUv;    // Çiçek içi yerel koordinat (-1..1, yumuşak kenar için)
layout(location = 3) in vec2 aShadeSoft;  // x: 3B derinlik/ışık tonlaması, y: radyal yumuşatma gücü (0..1)
layout(location = 4) in vec4 aRandom;     // Çiçek bazlı faz ve intro rastgeleliği

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;
uniform float uSwayStrength;

uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;

uniform float uAudioBass;
uniform float uAudioMid;

out vec2 vImgUv;
out vec2 vLocalUv;
out float vShade;
out float vRadialSoft;
out float vIntroAlpha;
out float vIntroGlow;

void main() {
    vec3 center = aPos;
    vec2 normUv = clamp(vec2(aPos.x / 1.35 + 0.5, (aPos.y + 0.82) / 1.55), 0.0, 1.0);

    float ease = 1.0;
    float introAlpha = 1.0;
    float introGlow = 0.0;

    if (uIntro < 0.999) {
        if (uIntroMode == 0) {
            float stagger = aRandom.x * 0.34;
            float prog = clamp((uIntro - stagger) / max(1.0 - stagger, 0.001), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.2);
            float sf = 1.0 - ease;
            float ang = aRandom.y * 6.2831853 + sf * 2.0;
            center += vec3(cos(ang), sin(ang), (aRandom.w - 0.5) * 1.4) * (0.40 + aRandom.z * 0.95) * sf;
            introAlpha = smoothstep(0.0, 0.25, prog);
        } else if (uIntroMode == 1) {
            // Aşağıdan Büyüme: kraft külah ve kurdeleden sonra çiçekler zarifçe açılır
            float delay = normUv.y * 0.62 + aRandom.x * 0.08;
            float prog = clamp((uIntro - delay) / max(0.32, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            center.x *= mix(0.58, 1.0, ease);
            center.y -= (1.0 - ease) * 0.18;
            center.z *= mix(0.55, 1.0, ease);
            introAlpha = smoothstep(0.0, 0.28, prog);
            introGlow = sin(prog * 3.14159265) * 0.35;
        } else if (uIntroMode == 2) {
            float delay = (1.0 - normUv.y) * 0.34 + aRandom.x * 0.16;
            float prog = clamp((uIntro - delay) / max(0.40, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.3);
            float side = (aPos.x >= 0.0) ? 1.0 : -1.0;
            center.x += side * (1.0 - ease) * (0.75 + aRandom.z * 0.40);
            introAlpha = smoothstep(0.0, 0.25, prog);
            introGlow = sin(prog * 3.14159265) * 0.30;
        } else if (uIntroMode == 3) {
            float rad = clamp(length(aPos.xy - vec2(0.0, 0.16)) * 1.15, 0.0, 1.0);
            float delay = rad * 0.52 + aRandom.x * 0.10;
            float prog = clamp((uIntro - delay) / max(0.38, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            center *= mix(0.24, 1.0, ease);
            introAlpha = smoothstep(0.0, 0.25, prog);
            introGlow = sin(prog * 3.14159265) * 0.38;
        } else {
            float delay = normUv.y * 0.40 + aRandom.x * 0.20;
            float prog = clamp((uIntro - delay) / max(0.32, 1.0 - delay), 0.0, 1.0);
            ease = prog * prog * (3.0 - 2.0 * prog);
            introAlpha = ease;
            introGlow = sin(prog * 3.14159265) * 0.45;
        }
    }

    // Buketin sap tabanından (y=-0.78) sabitlenen birebir aynı rüzgar salınımı!
    float pivotY = -0.78;
    float hNorm = clamp((center.y - pivotY) / 1.45, 0.0, 1.2);
    float swayAng = sin(uTime * 1.35) * 0.042 * uSwayStrength * (1.0 + uAudioBass * 0.55);
    float cs = cos(swayAng * hNorm);
    float sn = sin(swayAng * hNorm);
    vec2 rel = vec2(center.x, center.y - pivotY);
    center.x = rel.x * cs - rel.y * sn;
    center.y = pivotY + rel.x * sn + rel.y * cs;

    // Taç yapraklarda hafif organik esinti ve ses nefesi
    float gust = sin(uTime * 2.1 + center.x * 3.4 + center.y * 2.2 + aRandom.x * 4.0)
               * 0.012 * uSwayStrength * hNorm * (1.0 + uAudioBass * 0.55);
    center.x += gust;
    center.z += cos(uTime * 1.7 + center.x * 2.6) * 0.009 * uSwayStrength * hNorm + uAudioMid * 0.025;

    // Fare itme
    vec2 diff = center.xy - uMouseWorld.xy;
    float dist = length(diff);
    float falloff = smoothstep(uMouseRadius, 0.0, dist);
    float repel = falloff * falloff * (3.0 - 2.0 * falloff) * uMouseForce * uMouseActive;
    vec2 pushDir = dist > 0.0005 ? (diff / dist) : vec2(0.0, 1.0);
    center.xy += pushDir * (repel * 0.10);
    center.z += repel * 0.10;

    gl_Position = uMVP * vec4(center, 1.0);

    vImgUv = aImgUv;
    vLocalUv = aLocalUv;
    vShade = aShadeSoft.x;
    vRadialSoft = aShadeSoft.y;
    vIntroAlpha = introAlpha;
    vIntroGlow = introGlow + repel * 0.28;
}
