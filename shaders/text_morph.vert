#version 330 core

layout(location = 0) in vec3 aPosA;
layout(location = 1) in vec3 aColorA;
layout(location = 2) in vec3 aPosB;
layout(location = 3) in vec3 aColorB;
layout(location = 4) in vec4 aRandom; // (r0, r1, r2, waveProgressX)

uniform mat4 uMVP;
uniform float uTime;
uniform vec2 uResolution;

uniform float uMorphT;         // 0.0 (Sahne A) -> 1.0 (Sahne B)
uniform float uTurbulence;     // rüzgar / curl türbülans şiddeti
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

// Ashima 3D Simplex Noise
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

vec3 curlNoise(vec3 p) {
    const float e = 0.08;
    vec3 dx = vec3(e, 0.0, 0.0);
    vec3 dy = vec3(0.0, e, 0.0);
    vec3 dz = vec3(0.0, 0.0, e);
    vec3 p1 = p + vec3(31.416, -47.853, 12.793);
    vec3 p2 = p + vec3(-93.124, 15.271, -61.508);
    float x = (snoise(p2 + dy) - snoise(p2 - dy)) - (snoise(p1 + dz) - snoise(p1 - dz));
    float y = (snoise(p + dz)  - snoise(p - dz))  - (snoise(p2 + dx) - snoise(p2 - dx));
    float z = (snoise(p1 + dx) - snoise(p1 - dx)) - (snoise(p + dy)  - snoise(p - dy));
    return vec3(x, y, z) / (2.0 * e);
}

void main() {
    vec3 posA = vec3(aPosA.xy, aPosA.z * uDepthScale);
    vec3 posB = vec3(aPosB.xy, aPosB.z * uDepthScale);

    // Dalga gecikmeli (soldan sağa + hafif rastgelelik) yumuşak S-eğrisi geçiş
    float delay = aRandom.w * 0.24 + aRandom.x * 0.14;
    float localT = clamp((uMorphT - delay * 0.65) / max(1.0 - delay * 0.65, 0.2), 0.0, 1.0);
    float smoothT = localT * localT * localT * (localT * (localT * 6.0 - 15.0) + 10.0);

    vec3 basePos = mix(posA, posB, smoothT);
    vec3 baseCol = mix(aColorA, aColorB, smoothT);

    // Geçiş anında Z ekseninde rüzgarla dağılıp toplanma (sin kemeri)
    float arch = sin(smoothT * 3.14159265);
    float archSq = arch * arch;

    vec3 curl = curlNoise(basePos * 1.65 + vec3(uTime * 0.42, -uTime * 0.26, uMorphT * 1.4));
    vec3 windPush = vec3(
        curl.x * 0.26 + 0.14 * (aRandom.y - 0.5),
        curl.y * 0.22 + 0.08 * sin(uTime * 1.6 + aRandom.z * 6.2831),
        curl.z * 0.34 + 0.48 * (aRandom.x - 0.45)
    );
    vec3 pos = basePos + windPush * archSq * (0.55 + uTurbulence * 0.85);

    // Bekleme (hold) süresinde harfleri bozmadan zarif nefes alma & rüzgar hareketi
    float holdWeight = 1.0 - arch;
    float breath = sin(uTime * 1.7 + aRandom.w * 4.2 + aRandom.x * 6.2831);
    float sway = cos(uTime * 1.3 + basePos.y * 3.5 + aRandom.y * 6.2831);
    pos.x += sway * 0.008 * uTurbulence * holdWeight;
    pos.y += breath * 0.007 * uTurbulence * holdWeight;
    pos.z += (breath * 0.024 * uTurbulence + uAudioBass * 0.09 * (0.4 + aRandom.z)) * holdWeight;

    // Fare imleci etkileşimi (yumuşak itme + Z kabarması)
    vec2 toMouse = pos.xy - uMouseWorld.xy;
    float distM = length(toMouse);
    float radius = max(uMouseRadius, 0.05);
    float influence = smoothstep(radius, 0.0, distM) * uMouseActive;
    vec2 dirM = distM > 1e-4 ? (toMouse / distM) : vec2(cos(aRandom.x * 6.2831), sin(aRandom.x * 6.2831));
    pos.xy += dirM * influence * uMouseForce * 0.20;
    pos.z += influence * uMouseForce * 0.14;

    vec4 clipPos = uMVP * vec4(pos, 1.0);
    gl_Position = clipPos;

    float spark = 0.5 + 0.5 * sin(uTime * 3.8 + aRandom.x * 41.0 + aRandom.y * 19.0);
    float resScale = clamp(uResolution.y / 960.0, 0.65, 2.3);
    float perspScale = clamp(2.15 / max(clipPos.w, 0.35), 0.55, 2.6);
    float sizeJitter = 0.78 + 0.46 * aRandom.z;

    gl_PointSize = clamp(
        uParticleSize * sizeJitter * perspScale * resScale
        * (1.0 + 0.32 * archSq + 0.25 * uAudioBass),
        1.2,
        24.0
    );

    float energy = uBrightness * uDensityEnergy * (0.94 + 0.36 * archSq + 0.22 * uAudioBass + 0.14 * spark * uAudioTreble);
    vColor = baseCol * energy;
    vAlpha = clamp(0.86 + 0.14 * spark - 0.12 * archSq, 0.25, 1.0);
    vSpark = spark;
    vArch = archSq;
}
