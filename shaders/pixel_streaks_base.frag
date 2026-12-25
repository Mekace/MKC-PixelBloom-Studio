#version 330 core

uniform sampler2D uImageTex;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;
uniform int uDirection;          // 0: Yatay, 1: Dikey, 2: Çift Eksen
uniform float uStreakThreshold;
uniform float uStreakLength;
uniform float uStreakSpeed;
uniform float uBaseClarity;
uniform float uAudioBass;

in vec2 vUv;
in vec2 vWorldXY;
out vec4 fragColor;

float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

// Yönlü GPU Pixel Sorting + Işık İzleri Örnekleyici
vec4 sampleDirectionalSort(vec2 uv, vec2 dir, float lineSeed, float maxDist) {
    vec4 best = texture(uImageTex, uv);
    float bestLum = dot(best.rgb, vec3(0.299, 0.587, 0.114));
    vec3 accumTrail = vec3(0.0);
    float accumWeight = 0.0;

    float t = uTime * uStreakSpeed;
    float phase = hash11(lineSeed);
    float sweep = 0.55 + 0.45 * sin(t * (1.5 + phase * 1.8) + phase * 6.283);
    float span = maxDist * (0.45 + 0.75 * phase) * sweep * (1.0 + uAudioBass * 0.45);

    const int TAPS = 14;
    for (int i = 1; i <= TAPS; ++i) {
        float frac = float(i) / float(TAPS);
        // Tek yönlü (pixel sort akışı) + hafif karşı yansıma
        vec2 sampleUv = clamp(uv - dir * (frac * span), 0.001, 0.999);
        vec4 s = texture(uImageTex, sampleUv);
        float sLum = dot(s.rgb, vec3(0.299, 0.587, 0.114)) * s.a;
        float excess = smoothstep(uStreakThreshold, min(uStreakThreshold + 0.28, 1.0), sLum);

        if (excess > 0.01) {
            float decay = pow(1.0 - frac, 1.45) * excess;
            accumTrail += s.rgb * decay;
            accumWeight += decay;
            if (sLum * (1.0 - frac * 0.45) > bestLum) {
                bestLum = sLum * (1.0 - frac * 0.45);
                best.rgb = mix(best.rgb, s.rgb, 0.55 * decay);
                best.a = max(best.a, s.a * decay);
            }
        }
    }

    vec3 trailColor = accumWeight > 0.001 ? (accumTrail / (accumWeight + 0.45)) : vec3(0.0);
    return vec4(trailColor, clamp(accumWeight * 0.22, 0.0, 1.0));
}

void main() {
    vec4 base = texture(uImageTex, vUv);
    float lumBase = dot(base.rgb, vec3(0.299, 0.587, 0.114));
    float introFade = 1.0;
    if (uIntro < 0.999) {
        if (uIntroMode == 1) {
            introFade = smoothstep(vUv.y - 0.18, vUv.y + 0.05, uIntro * 1.15);
        } else if (uIntroMode == 2) {
            float edgeDist = abs(vUv.x - 0.5) * 2.0;
            introFade = smoothstep(1.0 - edgeDist - 0.25, 1.0 - edgeDist + 0.08, uIntro * 1.15);
        } else if (uIntroMode == 3) {
            float rad = length(vUv - 0.5) * 1.45;
            introFade = smoothstep(rad - 0.22, rad + 0.06, uIntro * 1.18);
        } else if (uIntroMode == 4) {
            float d = (1.0 - lumBase) * 0.55 + (vUv.x * 0.4 + vUv.y * 0.6) * 0.25;
            introFade = smoothstep(d, d + 0.25, uIntro);
        } else {
            introFade = smoothstep(0.0, 0.65, uIntro);
        }
    }

    // İnce tarama çizgisi (scanline) dokusu — pixel-sorting estetiğini güçlendirir
    float maxDist = uStreakLength * 0.14 * introFade;
    vec4 sortH = vec4(0.0);
    vec4 sortV = vec4(0.0);

    if (uDirection == 0 || uDirection == 2) {
        sortH = sampleDirectionalSort(vUv, vec2(1.0, 0.0), floor(vUv.y * 320.0), maxDist);
    }
    if (uDirection == 1 || uDirection == 2) {
        sortV = sampleDirectionalSort(vUv, vec2(0.0, 1.0), floor(vUv.x * 320.0), maxDist);
    }

    vec3 sortedTrail = (uDirection == 2) ? max(sortH.rgb, sortV.rgb) : (sortH.rgb + sortV.rgb);
    float trailAlpha = (uDirection == 2) ? max(sortH.a, sortV.a) : (sortH.a + sortV.a);

    // İnce optik tarama modülasyonu (sadece trail üzerinde)
    float scanCoord = (uDirection == 1) ? vUv.x : vUv.y;
    float scanMod = 0.84 + 0.16 * sin(scanCoord * 520.0);

    // Taban görsel netliği (uBaseClarity): çiçek yaprakları, saplar ve renkler netçe okunur!
    vec3 crispBase = pow(max(base.rgb, vec3(0.0)), vec3(1.04)) * base.a * uBaseClarity * 0.92;
    vec3 combined = crispBase + sortedTrail * scanMod * 0.95;

    float alpha = clamp(max(base.a * uBaseClarity, trailAlpha) * introFade, 0.0, 1.0);
    if (alpha < 0.01) {
        discard;
    }

    fragColor = vec4(combined * introFade, alpha);
}
