#version 330 core

// Stil 1 ("10 ZONE"): Mat Siyah İç Dolgu + Jilet Neon Kontur + Organik Dışa Akan Mavi/Magenta Plazma Aura
in vec2 vUv;

uniform sampler2D uMaskTex;
uniform sampler2D uSdfTex; // RG16F: .r = keskin SDF, .g = yumuşak SDF
uniform sampler2D uColorTex;

uniform float uTime;
uniform float uEntryT;
uniform float uExitT;
uniform float uTurbulence;
uniform float uLightSpeed;
uniform float uGrainDust;
uniform float uBrightness;
uniform float uAudioBass;
uniform float uTransparentBg;

out vec4 fragColor;

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float vnoise(vec2 p) {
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
    float a = 0.52;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 4; ++i) {
        v += a * vnoise(p);
        p = rot * p * 2.04 + vec2(13.7, 29.3);
        a *= 0.5;
    }
    return v;
}

// "10 ZONE" termal-plazma spektral renk rampası: elektrik cyan -> kobalt mavi -> hot magenta -> koyu mor
vec3 plasmaRamp(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 cCyan    = vec3(0.08, 0.94, 1.00);
    vec3 cBlue    = vec3(0.14, 0.34, 1.00);
    vec3 cMagenta = vec3(1.00, 0.16, 0.88);
    vec3 cHotTip  = vec3(1.00, 0.34, 0.95);
    vec3 cDeep    = vec3(0.22, 0.02, 0.32);

    if (t < 0.28) {
        return mix(cCyan, cBlue, t / 0.28);
    } else if (t < 0.64) {
        return mix(cBlue, cMagenta, (t - 0.28) / 0.36);
    } else if (t < 0.84) {
        return mix(cMagenta, cHotTip, (t - 0.64) / 0.20);
    }
    return mix(cHotTip, cDeep, (t - 0.84) / 0.16);
}

void main() {
    float env = smoothstep(0.0, 0.28, uEntryT) * (1.0 - smoothstep(0.72, 1.0, uExitT));
    if (env < 0.002) {
        discard;
    }

    vec2 sdfRaw = texture(uSdfTex, vUv).rg;
    float sdfCrisp = sdfRaw.r;
    float sdfSmooth = sdfRaw.g;
    float mask = texture(uMaskTex, vUv).r;

    // Merkezli (hayalet kaymasız!) çok ölçekli FBM organik alev-plazma genişliği
    float spd = uTime * (0.40 + 0.55 * uLightSpeed);
    vec2 pLow  = vUv * vec2(3.6, 3.8) + vec2(spd * 0.22, -spd * 0.30);
    vec2 pHigh = vUv * vec2(8.5, 8.5) + vec2(-spd * 0.38, -spd * 0.52);

    float nLow  = fbm(pLow);
    float nHigh = fbm(pHigh + vec2(nLow * 1.8, -nLow * 1.6));
    float turb = clamp(0.45 + 0.65 * uTurbulence + 0.18 * uAudioBass, 0.2, 2.2);

    // Sıfır-ortalamalı hafif organik kontur bükülmesi (çift harf gölgesi yapmaz, alev dili gibi akar)
    vec2 flowWarp = vec2(nHigh - 0.5, fbm(pHigh + vec2(7.3, 19.1)) - 0.5) * 0.026 * turb;
    vec2 auraUv = clamp(vUv + flowWarp, 0.002, 0.998);
    float sdfAura = mix(texture(uSdfTex, auraUv).r, texture(uSdfTex, auraUv).g, 0.55);

    // Bölgesel olarak kabaran ve incelen organik plazma kalınlığı (10 ZONE imzası)
    float plume = pow(clamp(nLow * 0.72 + nHigh * 0.42, 0.0, 1.0), 1.65);
    float auraWidth = (0.045 + 0.25 * plume) * turb;
    float distOut = max(0.0, 0.504 - sdfAura);
    float normDist = distOut / max(auraWidth, 0.025);

    // Dış plazma kütlesi (harf sınırı hemen dışında net başlar, magenta uçta yumuşakça sönümlenir)
    float auraMask = (1.0 - smoothstep(0.68, 1.05, normDist)) * smoothstep(-0.02, 0.03, 0.506 - sdfCrisp);
    // Harf içine taşmasın — keskin mat siyah gövdeyi koru
    auraMask *= (1.0 - smoothstep(0.25, 0.80, mask));

    vec3 auraCol = plasmaRamp(clamp(normDist * 1.04, 0.0, 1.0));
    // Elektrik cyan iç çekirdek + parlak magenta dış kabuk vurgusu
    float innerHot = exp(-pow((normDist - 0.12) * 5.0, 2.0)) * 0.58;
    float outerHot = exp(-pow((normDist - 0.72) * 5.2, 2.0)) * 0.52;
    auraCol *= (1.05 + innerHot + outerHot);

    // Harf çevresinde jilet gibi ince elektrik mavi/lila kontur çizgisi
    float outline = exp(-pow((sdfCrisp - 0.502) * 62.0, 2.0));
    vec3 outlineCol = mix(vec3(0.40, 0.80, 1.00), vec3(0.88, 0.48, 1.00), clamp(nLow * 1.2, 0.0, 1.0));

    // Mat siyah hafif tozlu iç harf dolgusu (referanstaki koyu dokulu gövde)
    float fineGrain = hash21(floor(gl_FragCoord.xy * 0.9) + floor(uTime * 10.0) * 0.013);
    float dustSpeck = step(0.991, hash21(floor(gl_FragCoord.xy * 0.7))) * uGrainDust;
    vec3 matteFill = vec3(0.024, 0.026, 0.036)
                   + vec3(0.024) * fineGrain * uGrainDust
                   + vec3(0.32) * dustSpeck * 0.35;

    // Radyal sönümlü uzay tozu (16:9 kadrajda kare kutu sınırı ASLA görünmez!)
    float radialFade = smoothstep(0.47, 0.18, length(vUv - vec2(0.5)));
    float bgDust = 0.0;
    if (uTransparentBg < 0.5 && uGrainDust > 0.02) {
        float sp = step(0.9968, hash21(floor(gl_FragCoord.xy * 0.75)));
        bgDust = sp * (0.28 + 0.58 * hash21(floor(gl_FragCoord.xy * 0.37))) * uGrainDust * radialFade;
    }

    vec3 col = vec3(bgDust);
    col += auraCol * auraMask * 1.32;
    col = mix(col, matteFill, smoothstep(0.22, 0.82, mask));
    col += outlineCol * outline * 1.30;

    float quadEdge = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
    float quadFade = smoothstep(0.0, 0.06, quadEdge);
    col *= uBrightness * env * quadFade;

    float outAlpha = clamp(max(max(mask, auraMask * 0.96), outline) * env * quadFade, 0.0, 1.0);
    if (uTransparentBg < 0.5) {
        outAlpha = max(outAlpha, bgDust * quadFade);
    }
    if (outAlpha < 0.002 && dot(col, col) < 1e-6) {
        discard;
    }
    fragColor = vec4(col, outAlpha);
}
