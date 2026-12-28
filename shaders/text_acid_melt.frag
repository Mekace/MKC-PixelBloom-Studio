#version 330 core

// Stil 7 ("just start"): Üstte Canlı Neon Magenta/Beyaz Tipografi + Alt Harf Tabanından Sıfır Boşluk ve Sıfır Basamakla Akan Analitik Kromatik Asit Sıvı Şeritleri
in vec2 vUv;

uniform sampler2D uMaskTex;
uniform sampler2D uSdfTex;
uniform sampler2D uColorTex;

uniform float uTime;
uniform float uEntryT;
uniform float uExitT;
uniform float uMeltAmount;    // erime/akış genliği [0.2..1.8]
uniform vec2  uTextYBounds;   // (y_bottom_uv, y_top_uv) gerçek metin sınırları
uniform float uLightSpeed;
uniform float uGrainDust;     // analog toz / çizik
uniform float uBrightness;
uniform float uAudioBass;
uniform float uTransparentBg;

out vec4 fragColor;

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Yüksek kontrastlı Y2K asit-likit mermer şerit paleti (koyu bordo/siyah derin oluklar + doygun magenta + elektrik nane + ince keskin beyaz)
vec3 acidLiquidMarble(float phase, float wingMix) {
    float s = sin(phase * 6.2831853);
    float c = cos(phase * 6.2831853);

    vec3 deepOxblood = vec3(0.055, 0.006, 0.018);
    vec3 hotMagenta  = vec3(0.960, 0.100, 0.900);
    vec3 elecMint    = vec3(0.100, 0.960, 0.780);
    vec3 razorWhite  = vec3(1.000, 0.960, 1.000);

    // Koyu oluk <-> canlı magenta <-> elektrik nane <-> ince keskin beyaz sırt
    vec3 baseCol = mix(hotMagenta, elecMint, smoothstep(-0.25, 0.55, c) * (0.42 + 0.58 * wingMix));
    // Belirgin derin koyu bordo/siyah sıvı kanalları (referanstaki psychedelic zebra kontrastı!)
    float darkChannel = smoothstep(-0.15, -0.78, s);
    vec3 col = mix(baseCol, deepOxblood, darkChannel * 0.94);
    // İnce parlak beyaz kromatik vurgu çizgisi (asla beyaz lekeye patlamaz)
    float whiteCrest = pow(smoothstep(0.68, 0.99, s), 2.4);
    col = mix(col, razorWhite, whiteCrest * 0.88);
    return col;
}

void main() {
    float env = smoothstep(0.0, 0.28, uEntryT) * (1.0 - smoothstep(0.72, 1.0, uExitT));
    if (env < 0.002) {
        discard;
    }

    float spd = uTime * (0.85 + 0.85 * uLightSpeed);
    float meltPow = clamp(uMeltAmount * (1.0 + 0.18 * uAudioBass), 0.15, 2.0);

    // Gerçek metnin alt tabanına kilitlenen C-sonsuz analitik Liquify menteşe çizgisi (sıfır boşluk & sıfır basamak!)
    float yBot = uTextYBounds.x;
    float yTop = max(uTextYBounds.y, yBot + 0.06);
    float yHinge = mix(yBot, yTop, 0.28);

    // drop: 0 = menteşe çizgisi (harfin alt gövdesi), 1 = kadrajın alt kenarı
    float dropRaw = max(0.0, yHinge - vUv.y);
    float dropNorm = clamp(dropRaw / max(yHinge - 0.03, 0.15), 0.0, 1.0);

    // Analitik Liquify akışı: aşağı indikçe harfin alt gövdesini pürüzsüzce uzatır, dışa yelpaze gibi açar ve S-dalgası çizer!
    float xFromC = vUv.x - 0.5;
    float fan = max(0.28, 1.0 - pow(dropNorm, 0.88) * (0.50 * clamp(meltPow, 0.25, 1.55)));
    float waveStrength = smoothstep(0.0, 0.24, dropNorm) * clamp(meltPow, 0.20, 1.65);
    float sWave = (sin(dropNorm * 7.8 + spd * 1.15) * 0.145
                 + sin(dropNorm * 14.5 - xFromC * 5.2 - spd * 0.82) * 0.058) * waveStrength;

    // Y'yi yHinge altında çok yavaş sıkıştır ki tüm alt bölge boyunca harf bacakları kesintisiz uzasın!
    float yRipple = sin(xFromC * 12.0 + dropNorm * 8.5 - spd * 0.9) * 0.010 * waveStrength;
    float sampleY = (vUv.y < yHinge)
        ? clamp(yHinge - dropRaw * (0.14 / max(meltPow * 0.85, 0.35)) + yRipple, 0.002, 0.998)
        : vUv.y;
    float sampleX = (vUv.y < yHinge)
        ? clamp(0.5 + xFromC * fan + sWave, 0.002, 0.998)
        : vUv.x;

    vec2 meltUv = vec2(sampleX, sampleY);

    // Üst keskin dik harf katmanı
    float topMask = texture(uMaskTex, vUv).r;
    float topSdf  = texture(uSdfTex, vUv).r;

    // Tek geçişli ipek pürüzsüzlüğünde RGB kromatik ayrışmalı sıvı SDF örneklemesi
    float ca = 0.0075 * smoothstep(0.0, 0.22, dropNorm) * clamp(meltPow, 0.3, 1.6);
    float mSdfR = texture(uSdfTex, clamp(meltUv + vec2(ca, 0.0), 0.002, 0.998)).g;
    float mSdfG = texture(uSdfTex, meltUv).g;
    float mSdfB = texture(uSdfTex, clamp(meltUv - vec2(ca, 0.0), 0.002, 0.998)).g;

    // Sıvı akış kütlesi (sadece yHinge altında ve aşağıda yumuşakça sönümlenerek)
    float belowMask = smoothstep(yHinge + 0.015, yHinge - 0.025, vUv.y);
    float bottomFade = smoothstep(0.02, 0.11, vUv.y);
    float meltBody = smoothstep(0.36, 0.47, mSdfG) * belowMask * bottomFade;

    // Topografik kıvrımlı Y2K asit şeritleri (harf kontur mesafesi + S-akış fazı)
    float wingMix = smoothstep(0.14, 0.44, abs(xFromC));
    float ribbonPhase = (mSdfG - 0.42) * 11.5
                      + dropNorm * 2.2
                      + sin(sampleX * 14.0 - dropNorm * 6.0 + spd * 0.65) * 0.48
                      - spd * 0.16;
    vec3 meltCol = acidLiquidMarble(ribbonPhase, wingMix);

    // Kırmızı/Mavi kenar kromatik taşması (her şerit sınırında jilet camgöbeği-pembe kıvılcım)
    vec3 caMask = vec3(
        smoothstep(0.42, 0.50, mSdfR),
        smoothstep(0.42, 0.50, mSdfG),
        smoothstep(0.42, 0.50, mSdfB)
    );
    vec3 caFringe = abs(caMask - vec3(caMask.g)) * vec3(1.10, 0.40, 1.15);
    meltCol += caFringe * 0.72;

    // Dış kanatlarda çok hafif nane/magenta atmosferik parıltı (kare kutu kenarı olmadan!)
    float outerLiquidAura = smoothstep(0.24, 0.45, mSdfG) * (1.0 - smoothstep(0.42, 0.50, mSdfG)) * belowMask * bottomFade;
    vec3 auraTint = mix(vec3(0.92, 0.14, 0.88), vec3(0.10, 0.94, 0.76), wingMix);

    // Üst keskin harflerin doygun neon magenta + keskin beyaz dış kontur + kromatik alt kenar stili
    float topOutline = exp(-pow((topSdf - 0.502) * 58.0, 2.0));
    float innerGrad  = smoothstep(0.50, 0.58, topSdf);
    float sheen = sin((vUv.x * 7.5 - vUv.y * 10.0) + spd * 0.75) * 0.5 + 0.5;
    vec3 neonMagenta = mix(vec3(0.74, 0.08, 0.96), vec3(1.00, 0.30, 0.94), clamp(sheen * 0.7 + 0.2, 0.0, 1.0));
    vec3 topCol = mix(vec3(0.98, 0.92, 1.00), neonMagenta, innerGrad * 0.92);
    // Jilet gibi ince beyaz dış kontur + çok hafif sol/sağ cyan-kırmızı RGB kenar
    float topSdfL = texture(uSdfTex, clamp(vUv + vec2(0.003, 0.0), 0.002, 0.998)).r;
    float topSdfR = texture(uSdfTex, clamp(vUv - vec2(0.003, 0.0), 0.002, 0.998)).r;
    vec3 topCa = vec3(
        exp(-pow((topSdfL - 0.502) * 52.0, 2.0)),
        topOutline,
        exp(-pow((topSdfR - 0.502) * 52.0, 2.0))
    );
    topCol += topCa * vec3(1.05, 0.95, 1.05) * 0.95;

    float topHalo = smoothstep(0.35, 0.50, topSdf) * (1.0 - topMask);

    // Radyal sönümlü ince vintage film tozu (kare kutu kesimi yok!)
    float radialFade = smoothstep(0.46, 0.15, length(vUv - vec2(0.5)));
    vec3 bgCol = vec3(0.0);
    if (uTransparentBg < 0.5 && uGrainDust > 0.01) {
        float speck = step(0.9970, hash21(floor(gl_FragCoord.xy * 0.75))) * 0.48 * uGrainDust * radialFade;
        bgCol += vec3(speck);
    }

    vec3 col = bgCol + auraTint * outerLiquidAura * 0.55;
    // Sıvı asit şeritleri (doygun, keskin koyu kanallı)
    col = mix(col, meltCol, clamp(meltBody, 0.0, 1.0));
    // Üst harflerin neon halesi
    col += vec3(0.88, 0.14, 0.86) * topHalo * 0.42;
    // Keskin üst harfler erime menteşesinin tam üstünde oturur
    col = mix(col, topCol, smoothstep(0.18, 0.82, topMask));

    float quadEdge = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
    float quadFade = smoothstep(0.0, 0.05, quadEdge);
    col *= uBrightness * env * quadFade;

    float outAlpha = clamp(max(max(topMask, topOutline), max(meltBody, max(outerLiquidAura * 0.7, topHalo * 0.6))) * env * quadFade, 0.0, 1.0);
    if (uTransparentBg < 0.5) {
        outAlpha = max(outAlpha, clamp(length(bgCol), 0.0, 1.0) * quadFade);
    }
    if (outAlpha < 0.002 && dot(col, col) < 1e-6) {
        discard;
    }
    fragColor = vec4(col, outAlpha);
}
