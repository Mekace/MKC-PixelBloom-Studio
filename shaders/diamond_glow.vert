#version 330 core

layout(location = 0) in vec2 aGridUv;
layout(location = 1) in vec4 aRandom;

uniform mat4 uMVP;
uniform sampler2D uImageTex;
uniform sampler2D uDepthTex;
uniform vec2 uWorldHalfSize;
uniform vec2 uResolution;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;

uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;

uniform float uDiamondSize;
uniform float uSparkle;
uniform float uWaveSpeed;
uniform float uDepthScale;
uniform float uDensityEnergy;
uniform float uAudioBass;
uniform float uAudioMid;
uniform float uAudioTreble;

out vec3 vColor;
out float vAlpha;
out float vSparklePhase;
out float vWave;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    for (int i = 0; i < 3; ++i) {
        v += amp * valueNoise(p);
        p = rot * p * 2.03 + vec2(9.3, 19.7);
        amp *= 0.5;
    }
    return v;
}

void main() {
    vec4 img = texture(uImageTex, aGridUv);
    if (img.a < 0.08) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        vAlpha = 0.0;
        return;
    }

    float lum = dot(img.rgb, vec3(0.299, 0.587, 0.114));
    float depth = texture(uDepthTex, aGridUv).r - 0.5;
    vec2 baseXY = (aGridUv * 2.0 - 1.0) * uWorldHalfSize;

    // fBM tabanlı ışık ve nefes dalgası
    float t = uTime * uWaveSpeed;
    float fbmWave = fbm(aGridUv * 4.2 + vec2(-t * 0.35, -t * 0.25));
    float sweep = 0.5 + 0.5 * sin((aGridUv.x * 4.8 + aGridUv.y * 5.2) - t * 2.2 + fbmWave * 3.0);
    float wave = mix(fbmWave, sweep, 0.55);

    // Seçilebilir 5 Sinematik Intro Modu
    vec3 pos = vec3(baseXY, depth * uDepthScale + (wave - 0.5) * 0.075);
    float ease = 1.0;
    float introAlpha = 1.0;
    float introGlow = 0.0;

    if (uIntro < 0.999) {
        if (uIntroMode == 0) {
            float radial = length(aGridUv - 0.5) * 1.42;
            float delay = clamp(radial * 0.42 + aRandom.x * 0.22, 0.0, 0.62);
            float prog = clamp((uIntro - delay) / max(1.0 - delay, 0.001), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            float scatter = 1.0 - ease;
            pos.xy += vec2(cos(aRandom.y * 6.283), sin(aRandom.y * 6.283)) * scatter * (0.28 + aRandom.z * 0.35);
            pos.z += (aRandom.w - 0.5) * scatter * 1.15;
            introAlpha = ease;
        } else if (uIntroMode == 1) {
            float delay = aGridUv.y * 0.62 + abs(aGridUv.x - 0.5) * 0.12 + aRandom.x * 0.08;
            float prog = clamp((uIntro - delay) / max(0.32, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            pos.x *= mix(0.68, 1.0, ease);
            pos.y -= (1.0 - ease) * 0.18;
            introAlpha = smoothstep(0.0, 0.3, prog);
            introGlow = sin(prog * 3.14159265) * 0.85;
        } else if (uIntroMode == 2) {
            float delay = (1.0 - aGridUv.y) * 0.32 + aRandom.x * 0.20;
            float prog = clamp((uIntro - delay) / max(0.42, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.2);
            float side = (aGridUv.x > 0.5) ? 1.0 : -1.0;
            pos.x += side * (1.0 - ease) * (0.75 + aRandom.z * 0.45);
            introAlpha = smoothstep(0.0, 0.25, prog);
            introGlow = sin(prog * 3.14159265) * 0.6;
        } else if (uIntroMode == 3) {
            float radial = clamp(length(aGridUv - 0.5) * 1.42, 0.0, 1.0);
            float delay = radial * 0.52 + aRandom.x * 0.10;
            float prog = clamp((uIntro - delay) / max(0.38, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            pos.xy *= mix(0.20, 1.0, ease);
            introAlpha = smoothstep(0.0, 0.25, prog);
            introGlow = sin(prog * 3.14159265) * 0.75;
        } else {
            float delay = (1.0 - lum) * 0.48 + (aGridUv.x * 0.4 + aGridUv.y * 0.6) * 0.24;
            float prog = clamp((uIntro - delay) / max(0.28, 1.0 - delay), 0.0, 1.0);
            ease = prog * prog * (3.0 - 2.0 * prog);
            introAlpha = ease;
            introGlow = sin(prog * 3.14159265) * 1.0;
        }
    }

    // Fare itme etkileşimi (yumuşak girdaplı dalga)
    vec2 diff = pos.xy - uMouseWorld.xy;
    float dist = length(diff);
    float falloff = smoothstep(uMouseRadius, 0.0, dist);
    float repel = falloff * falloff * (3.0 - 2.0 * falloff) * uMouseForce * uMouseActive;
    vec2 pushDir = dist > 0.0005 ? (diff / dist) : vec2(0.0, 1.0);
    vec2 swirlDir = vec2(-pushDir.y, pushDir.x) * (aRandom.w - 0.4);

    pos.xy += (pushDir * 0.14 + swirlDir * 0.08) * repel;
    pos.z += repel * 0.18;

    vec4 clipPos = uMVP * vec4(pos, 1.0);
    gl_Position = clipPos;

    float resScale = uResolution.y / 860.0;
    float perspScale = 2.7 / max(clipPos.w, 0.35);
    float glint = pow(0.5 + 0.5 * sin(uTime * (2.6 + aRandom.z * 3.2) + aRandom.y * 6.283 + wave * 4.0), 3.0);

    float sizeScale = (0.42 + 0.88 * sqrt(lum + 0.03)) * (0.76 + 0.48 * wave + 0.38 * glint * uSparkle);
    float ptSize = uDiamondSize * resScale * perspScale * sizeScale * mix(0.35, 1.0, ease) * (1.0 + repel * 0.32 + uAudioMid * 0.30);
    gl_PointSize = clamp(ptSize, 2.0, 64.0);

    vec3 richCol = pow(max(img.rgb, vec3(0.0)), vec3(1.16));
    float glowEnergy = (0.68 + 0.72 * wave + 0.78 * glint * uSparkle + introGlow + repel * 0.65 + uAudioTreble * 0.45) * uDensityEnergy;
    vColor = richCol * glowEnergy;
    vAlpha = img.a * introAlpha;
    vSparklePhase = glint;
    vWave = wave;
}
