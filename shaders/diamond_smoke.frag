#version 330 core

uniform sampler2D uImageTex;
uniform float uTime;
uniform float uIntro;
uniform float uWaveSpeed;
uniform float uSmokeIntensity;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;
uniform float uAudioBass;

in vec2 vUv;
in vec2 vWorldXY;
out vec4 fragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 4; ++i) {
        v += amp * valueNoise(p);
        p = rot * p * 2.02 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

void main() {
    if (uSmokeIntensity <= 0.001) {
        discard;
    }

    float t = uTime * uWaveSpeed;
    vec2 p = vUv * 3.4;

    // Domain-warped fBM duman ve ışık dalgası
    vec2 q = vec2(
        fbm(p + vec2(0.0, -t * 0.24)),
        fbm(p + vec2(5.2, 1.3) + vec2(t * 0.18, -t * 0.16))
    );
    float smokeField = fbm(p + 2.3 * q + vec2(-t * 0.22, t * 0.14));

    // Fare itme dalgası dumanı da hafifçe kaydırır
    vec2 mDiff = vWorldXY - uMouseWorld.xy;
    float mDist = length(mDiff);
    float mPush = smoothstep(uMouseRadius * 1.2, 0.0, mDist) * uMouseForce * uMouseActive * 0.04;
    vec2 mOffset = mDist > 0.0005 ? normalize(mDiff) * mPush : vec2(0.0);

    vec2 warpedUv = clamp(vUv + (q - 0.5) * 0.065 - mOffset, 0.002, 0.998);
    vec4 imgSoft = texture(uImageTex, warpedUv);
    vec4 imgBase = texture(uImageTex, vUv);

    float mask = max(imgBase.a * 0.72, imgSoft.a * 0.88);
    if (mask < 0.02) {
        discard;
    }

    float waveRibbon = smoothstep(0.24, 0.82, smokeField);
    float introFade = smoothstep(0.05, 0.95, uIntro);
    float energy = waveRibbon * mask * uSmokeIntensity * 0.56 * introFade * (1.0 + uAudioBass * 0.45);

    vec3 smokeCol = pow(max(mix(imgSoft.rgb, imgBase.rgb, 0.30), vec3(0.0)), vec3(1.1)) * energy;
    fragColor = vec4(smokeCol, clamp(energy, 0.0, 0.88));
}
