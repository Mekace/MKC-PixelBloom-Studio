#version 330 core

layout(location = 0) in vec3 aPosA;
layout(location = 1) in vec3 aColorA;
layout(location = 2) in vec3 aPosB;
layout(location = 3) in vec3 aColorB;
layout(location = 4) in vec4 aRandom;

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;
uniform vec2 uWorldHalfSize;
uniform vec2 uResolution;

uniform float uMorphT;         // 0.0 (Görsel A) -> 1.0 (Görsel B)
uniform float uCurlStrength;
uniform float uCurlFreq;
uniform float uParticleSize;
uniform float uDepthScale;
uniform float uBrightness;
uniform float uDensityEnergy;

uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;

uniform float uAudioBass;
uniform float uAudioMid;
uniform float uAudioTreble;

out vec3 vColor;
out float vAlpha;
out float vSpark;
out float vArch;

// Ashima 3D Simplex Noise — pürüzsüz, akışkan Curl Noise geçişi için
vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x * 34.0) + 1.0) * x); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

float snoise(vec3 v) {
    const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
    const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);

    vec3 i  = floor(v + dot(v, C.yyy));
    vec3 x0 = v - i + dot(i, C.xxx);

    vec3 g = step(x0.yzx, x0.xyz);
    vec3 l = 1.0 - g;
    vec3 i1 = min(g.xyz, l.zxy);
    vec3 i2 = max(g.xyz, l.zxy);

    vec3 x1 = x0 - i1 + C.xxx;
    vec3 x2 = x0 - i2 + C.yyy;
    vec3 x3 = x0 - D.yyy;

    i = mod289(i);
    vec4 p = permute(permute(permute(
        i.z + vec4(0.0, i1.z, i2.z, 1.0))
        + i.y + vec4(0.0, i1.y, i2.y, 1.0))
        + i.x + vec4(0.0, i1.x, i2.x, 1.0));

    float n_ = 0.142857142857;
    vec3 ns = n_ * D.wyz - D.xzx;

    vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
    vec4 x_ = floor(j * ns.z);
    vec4 y_ = floor(j - 7.0 * x_);

    vec4 x = x_ * ns.x + ns.yyyy;
    vec4 y = y_ * ns.x + ns.yyyy;
    vec4 h = 1.0 - abs(x) - abs(y);

    vec4 b0 = vec4(x.xy, y.xy);
    vec4 b1 = vec4(x.zw, y.zw);

    vec4 s0 = floor(b0) * 2.0 + 1.0;
    vec4 s1 = floor(b1) * 2.0 + 1.0;
    vec4 sh = -step(h, vec4(0.0));

    vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

    vec3 p0 = vec3(a0.xy, h.x);
    vec3 p1 = vec3(a0.zw, h.y);
    vec3 p2 = vec3(a1.xy, h.z);
    vec3 p3 = vec3(a1.zw, h.w);

    vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
    p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;

    vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
    m = m * m;
    return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

// 3B Divergence-Free Curl Noise — parçacıkların girdaplı akışkan hareketi
vec3 curlNoise(vec3 p) {
    const float e = 0.08;
    vec3 dx = vec3(e, 0.0, 0.0);
    vec3 dy = vec3(0.0, e, 0.0);
    vec3 dz = vec3(0.0, 0.0, e);

    vec3 pOff1 = p + vec3(31.416, -47.853, 12.793);
    vec3 pOff2 = p + vec3(-93.124, 15.271, -61.508);

    float x = (snoise(pOff2 + dy) - snoise(pOff2 - dy)) - (snoise(pOff1 + dz) - snoise(pOff1 - dz));
    float y = (snoise(p + dz)     - snoise(p - dz))     - (snoise(pOff2 + dx) - snoise(pOff2 - dx));
    float z = (snoise(pOff1 + dx) - snoise(pOff1 - dx)) - (snoise(p + dy)     - snoise(p - dy));

    return vec3(x, y, z) / (2.0 * e);
}

void main() {
    vec3 posA = vec3(aPosA.xy, aPosA.z * uDepthScale);
    vec3 posB = vec3(aPosB.xy, aPosB.z * uDepthScale);

    // Kademeli dalga biçiminde organik geçiş ilerlemesi
    float stagger = aRandom.x * 0.26 + clamp(length(aPosA.xy) * 0.12, 0.0, 0.16);
    float localT = clamp((uMorphT * (1.0 + 0.42) - stagger), 0.0, 1.0);
    float smoothT = localT * localT * (3.0 - 2.0 * localT);

    // Geçiş ortasında tepe yapan yay (0 -> 1 -> 0)
    float arch = sin(smoothT * 3.14159265);

    // Temel enterpolasyon + 3B Curl Noise girdap türbülansı
    vec3 basePos = mix(posA, posB, smoothT);
    vec3 curl = curlNoise(basePos * uCurlFreq + vec3(0.0, 0.0, uTime * 0.35 + aRandom.y * 0.25));

    // Ses bas enerjisi hem bekleme anında nefes almayı hem geçiş girdabını canlandırır
    float idleBreath = (0.015 + uAudioBass * 0.075);
    vec3 pos = basePos + curl * (uCurlStrength * 0.16 * arch + idleBreath * 0.32);

    // Geçiş sırasında hafif eksenel girdap dönmesi ve Z yükselmesi
    float swirlAng = arch * 0.48 * (aRandom.w - 0.5) * uCurlStrength;
    float cs = cos(swirlAng);
    float sn = sin(swirlAng);
    pos.xy = mat2(cs, -sn, sn, cs) * pos.xy;
    pos.z += arch * (aRandom.z - 0.5) * 0.55 * uCurlStrength;

    // Açılış animasyonu (5 sinematik mod)
    vec2 normUv = clamp((basePos.xy / max(uWorldHalfSize, vec2(0.001))) * 0.5 + 0.5, 0.0, 1.0);
    float iEase = 1.0;
    float iAlpha = 1.0;
    float iGlow = 0.0;
    if (uIntro < 0.999) {
        if (uIntroMode == 0) {
            float iDelay = aRandom.x * 0.32;
            float iProg = clamp((uIntro - iDelay) / max(1.0 - iDelay, 0.001), 0.0, 1.0);
            iEase = 1.0 - pow(1.0 - iProg, 3.0);
            float scatter = 1.0 - iEase;
            float iAng = aRandom.y * 6.2831853 + scatter * 2.2;
            pos.xy += vec2(cos(iAng), sin(iAng)) * (0.55 + aRandom.z * 1.35) * scatter;
            pos.z += (aRandom.w - 0.5) * 2.0 * scatter;
            iAlpha = smoothstep(0.0, 0.14, uIntro + aRandom.x * 0.12) * (0.55 + 0.45 * iEase);
        } else if (uIntroMode == 1) {
            float delay = normUv.y * 0.62 + aRandom.x * 0.08;
            float prog = clamp((uIntro - delay) / max(0.32, 1.0 - delay), 0.0, 1.0);
            iEase = 1.0 - pow(1.0 - prog, 3.0);
            pos.x *= mix(0.65, 1.0, iEase);
            pos.y -= (1.0 - iEase) * 0.18;
            iAlpha = smoothstep(0.0, 0.3, prog);
            iGlow = sin(prog * 3.14159265) * 0.65;
        } else if (uIntroMode == 2) {
            float delay = (1.0 - normUv.y) * 0.32 + aRandom.x * 0.20;
            float prog = clamp((uIntro - delay) / max(0.42, 1.0 - delay), 0.0, 1.0);
            iEase = 1.0 - pow(1.0 - prog, 3.3);
            float side = (aRandom.y > 0.5) ? 1.0 : -1.0;
            pos.x += side * (1.0 - iEase) * (0.85 + aRandom.z * 0.55);
            iAlpha = smoothstep(0.0, 0.25, prog);
            iGlow = sin(prog * 3.14159265) * 0.55;
        } else if (uIntroMode == 3) {
            float rad = clamp(length(normUv - 0.5) * 1.42, 0.0, 1.0);
            float delay = rad * 0.52 + aRandom.x * 0.10;
            float prog = clamp((uIntro - delay) / max(0.38, 1.0 - delay), 0.0, 1.0);
            iEase = 1.0 - pow(1.0 - prog, 3.0);
            pos.xy *= mix(0.18, 1.0, iEase);
            iAlpha = smoothstep(0.0, 0.25, prog);
            iGlow = sin(prog * 3.14159265) * 0.65;
        } else {
            float lumA = dot(aColorA, vec3(0.299, 0.587, 0.114));
            float delay = (1.0 - lumA) * 0.48 + (normUv.x * 0.45 + normUv.y * 0.55) * 0.24;
            float prog = clamp((uIntro - delay) / max(0.28, 1.0 - delay), 0.0, 1.0);
            iEase = prog * prog * (3.0 - 2.0 * prog);
            iAlpha = iEase;
            iGlow = sin(prog * 3.14159265) * 0.85;
        }
    }

    // Fare itme etkileşimi
    vec2 diff = pos.xy - uMouseWorld.xy;
    float dist = length(diff);
    float falloff = smoothstep(uMouseRadius, 0.0, dist);
    float repel = falloff * falloff * (3.0 - 2.0 * falloff) * uMouseForce * uMouseActive;
    vec2 pushDir = dist > 0.0005 ? (diff / dist) : vec2(cos(aRandom.y * 6.283), sin(aRandom.y * 6.283));
    vec2 swirlDir = vec2(-pushDir.y, pushDir.x) * (aRandom.w - 0.35);
    pos.xy += (pushDir * 0.16 + swirlDir * 0.12) * repel;
    pos.z += repel * 0.18;

    vec4 clipPos = uMVP * vec4(pos, 1.0);
    gl_Position = clipPos;

    vec3 colMix = mix(aColorA, aColorB, smoothstep(0.12, 0.88, smoothT));
    float lum = dot(colMix, vec3(0.299, 0.587, 0.114));

    float resScale = uResolution.y / 860.0;
    float perspScale = 2.7 / max(clipPos.w, 0.35);
    float twinkle = 0.88 + 0.22 * sin(uTime * (2.0 + aRandom.x * 2.4) + aRandom.y * 6.283);
    float sizeVar = 0.62 + 0.68 * aRandom.w + lum * 0.25;
    float ptSize = uParticleSize * resScale * perspScale * sizeVar * mix(0.65, 1.0, iEase)
                 * (1.0 + arch * 0.22 + repel * 0.25 + uAudioMid * 0.35);
    gl_PointSize = clamp(ptSize, 1.3, 44.0);

    vec3 richCol = pow(max(colMix, vec3(0.0)), vec3(1.12));
    // Geçiş ortasında hafif sıcak kıvılcım vurgusu
    vec3 morphTint = mix(richCol, richCol * vec3(1.18, 1.08, 1.02) + vec3(0.06, 0.03, 0.01), arch * 0.35);

    vColor = morphTint * uBrightness * uDensityEnergy * twinkle * (1.0 + iGlow + arch * 0.25 + repel * 0.55 + uAudioTreble * 0.55);
    vAlpha = clamp(iAlpha, 0.0, 1.0);
    vSpark = aRandom.w;
    vArch = arch;
}
