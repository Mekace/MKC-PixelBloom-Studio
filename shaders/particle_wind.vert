#version 330 core

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec4 aRandom;

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;
uniform vec2 uWorldHalfSize;
uniform vec2 uResolution;
uniform float uImageAspect;

uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;

uniform float uParticleSize;
uniform float uDepthScale;
uniform float uWindSpeed;
uniform float uWindStrength;
uniform float uBrightness;
uniform float uDensityEnergy;

// Faz 3 ses tepkisi için rezerve uniform'lar
uniform float uAudioBass;
uniform float uAudioMid;
uniform float uAudioTreble;

out vec3 vColor;
out float vAlpha;
out float vSpark;

// Hızlı, yumuşak 3B organik akış alanı (curl benzeri rüzgar hareketi)
vec3 windField(vec3 p, float t) {
    float wx = sin(p.y * 2.6 + t * 1.15) * cos(p.z * 2.1 - t * 0.75)
             + 0.48 * sin(p.x * 4.4 - p.y * 3.1 + t * 1.70);
    float wy = cos(p.x * 2.4 - t * 0.95) * sin(p.y * 1.9 + t * 0.85)
             + 0.42 * cos(p.y * 4.1 + p.z * 3.3 - t * 1.45);
    float wz = sin((p.x + p.y) * 2.8 + t * 1.25)
             + 0.50 * cos((p.x - p.y) * 3.6 - t * 0.90);
    return vec3(wx, wy, wz);
}

void main() {
    float lum = dot(aColor, vec3(0.299, 0.587, 0.114));

    // 1. Temel 2.5D kabartma konumu
    vec3 targetPos = vec3(aPosition.xy, aPosition.z * uDepthScale);

    // 2. Seçilebilir 5 Sinematik Intro Modu (uIntro: 0 -> 1)
    vec2 normUv = clamp((aPosition.xy / max(uWorldHalfSize, vec2(0.001))) * 0.5 + 0.5, 0.0, 1.0);
    vec3 pos = targetPos;
    float ease = 1.0;
    float introAlpha = 1.0;
    float introGlow = 0.0;

    if (uIntro < 0.999) {
        if (uIntroMode == 0) {
            // 0: Kozmik Dağılma (Klasik)
            float stagger = aRandom.x * 0.34 + clamp(length(aPosition.xy) * 0.12, 0.0, 0.16);
            float prog = clamp((uIntro - stagger) / max(1.0 - stagger, 0.001), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.2);
            float sf = 1.0 - ease;
            float swirlAngle = aRandom.y * 6.2831853 + sf * 2.6 * (aRandom.w * 2.0 - 1.0);
            float scatterRadius = 0.55 + aRandom.z * 1.65;
            pos = targetPos + vec3(
                cos(swirlAngle) * scatterRadius,
                sin(swirlAngle) * scatterRadius,
                (aRandom.w - 0.5) * 2.4 + (aRandom.z - 0.5) * 0.9
            ) * sf;
            introAlpha = smoothstep(0.0, 0.14, uIntro + aRandom.x * 0.12) * (0.55 + 0.45 * ease);
        } else if (uIntroMode == 1) {
            // 1: Aşağıdan Büyüme / Çiçek Açma (botanik yükseliş + dışa açılma)
            float delay = normUv.y * 0.62 + abs(normUv.x - 0.5) * 0.14 + aRandom.x * 0.08;
            float prog = clamp((uIntro - delay) / max(0.32, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            float inv = 1.0 - ease;
            pos.x = targetPos.x * mix(0.62, 1.0, ease);
            pos.y = targetPos.y - inv * (0.20 + aRandom.z * 0.08);
            pos.z = targetPos.z * ease + inv * 0.18;
            introAlpha = smoothstep(0.0, 0.30, prog);
            introGlow = sin(prog * 3.14159265) * 0.70;
        } else if (uIntroMode == 2) {
            // 2: Yatay Işık Akışı (soldan/sağdan ipeksi şeritler halinde kayma)
            float rowDelay = (1.0 - normUv.y) * 0.32 + aRandom.x * 0.22;
            float prog = clamp((uIntro - rowDelay) / max(0.42, 1.0 - rowDelay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.4);
            float side = (aRandom.y > 0.5) ? 1.0 : -1.0;
            pos.x = targetPos.x + side * (1.0 - ease) * (0.85 + aRandom.z * 0.65);
            pos.z = targetPos.z + (1.0 - ease) * (aRandom.w - 0.5) * 0.45;
            introAlpha = smoothstep(0.0, 0.25, prog);
            introGlow = sin(prog * 3.14159265) * 0.55;
        } else if (uIntroMode == 3) {
            // 3: Merkezden Çiçeklenme (radyal lotus açılışı)
            float radial = clamp(length(normUv - 0.5) * 1.42, 0.0, 1.0);
            float delay = radial * 0.52 + aRandom.x * 0.12;
            float prog = clamp((uIntro - delay) / max(0.38, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.2);
            float inv = 1.0 - ease;
            float twist = inv * 0.85 * (0.4 + 0.6 * radial);
            float ct = cos(twist);
            float st = sin(twist);
            vec2 scaled = targetPos.xy * mix(0.18, 1.0, ease);
            pos.xy = mat2(ct, -st, st, ct) * scaled;
            pos.z = targetPos.z * ease - inv * 0.25;
            introAlpha = smoothstep(0.0, 0.22, prog);
            introGlow = sin(prog * 3.14159265) * 0.65;
        } else {
            // 4: Işık Kristalleşmesi (uçuşan dağınıklık yok — parlak hatlar önce yanar)
            float sweep = (normUv.x * 0.45 + normUv.y * 0.55);
            float delay = (1.0 - lum) * 0.48 + sweep * 0.24 + aRandom.x * 0.08;
            float prog = clamp((uIntro - delay) / max(0.28, 1.0 - delay), 0.0, 1.0);
            ease = prog * prog * (3.0 - 2.0 * prog);
            pos.z = targetPos.z * ease;
            introAlpha = ease;
            introGlow = sin(prog * 3.14159265) * 0.90;
        }
    }

    // 3. Organik rüzgar ve nefes alma hareketi
    float t = uTime * uWindSpeed;
    vec3 flow = windField(targetPos * 1.35 + vec3(0.0, 0.0, aRandom.x * 0.4), t);
    float breath = sin(t * 0.9 + length(targetPos.xy) * 2.2) * 0.025;
    float edgeFreedom = 0.45 + 0.55 * aRandom.z;
    float audioBoost = 1.0 + uAudioBass * 0.65;

    pos += flow * (uWindStrength * 0.055 * edgeFreedom * ease * audioBoost);
    pos.z += breath * uDepthScale * ease;

    // Hafif yüzen polen/parıltı salınımı
    pos.x += sin(t * 1.6 + aRandom.y * 6.283) * uWindStrength * 0.012 * aRandom.w;
    pos.y += cos(t * 1.3 + aRandom.z * 6.283) * uWindStrength * 0.012 * aRandom.w;

    // 4. Fare yaklaşımında yumuşak girdaplı 3B parçacık itme etkileşimi
    vec2 diff = pos.xy - uMouseWorld.xy;
    float dist = length(diff);
    float falloff = smoothstep(uMouseRadius, 0.0, dist);
    float repel = falloff * falloff * (3.0 - 2.0 * falloff) * uMouseForce * uMouseActive;
    vec2 pushDir = dist > 0.0005 ? (diff / dist) : vec2(cos(aRandom.y * 6.283), sin(aRandom.y * 6.283));
    vec2 swirlDir = vec2(-pushDir.y, pushDir.x) * (aRandom.w - 0.35);

    pos.xy += (pushDir * 0.16 + swirlDir * 0.12) * repel;
    pos.z += repel * 0.18;

    // 5. Projeksiyon ve çözünürlüğe bağlı tutarlı nokta boyutu
    vec4 clipPos = uMVP * vec4(pos, 1.0);
    gl_Position = clipPos;

    float resScale = uResolution.y / 860.0;
    float perspScale = 2.7 / max(clipPos.w, 0.35);
    float twinkle = 0.88 + 0.22 * sin(uTime * (1.8 + aRandom.x * 2.5) + aRandom.y * 6.283);
    float sizeVar = 0.60 + 0.68 * aRandom.w + lum * 0.25;
    float introSize = mix(0.68, 1.0, ease);

    float ptSize = uParticleSize * resScale * perspScale * sizeVar * introSize * (1.0 + repel * 0.25 + uAudioMid * 0.25);
    gl_PointSize = clamp(ptSize, 1.3, 42.0);

    // Renk doygunluğunu koruyan HDR enerji aktarımı
    vec3 richColor = pow(max(aColor, vec3(0.0)), vec3(1.12));
    vColor = richColor * uBrightness * uDensityEnergy * twinkle * (1.0 + introGlow + repel * 0.55 + uAudioTreble * 0.45);
    vAlpha = clamp(introAlpha, 0.0, 1.0);
    vSpark = aRandom.w;
}
