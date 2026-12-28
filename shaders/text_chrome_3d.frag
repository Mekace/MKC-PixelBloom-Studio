#version 330 core

// Stiller 2, 3 ve 6: Gerçek 16-bit RG16F SDF 3B Normal Haritalı Sıvı Cam / Holografik Folyo / Mavi Gümüş Krom
// uChromeStyle: 0 = Buz Cam & Sıvı Krom ("stay"), 1 = Holografik İridyum Folyo ("SHINE"), 2 = Mavi Gümüş 3B Krom ("bomunaq")
in vec2 vUv;

uniform sampler2D uMaskTex;
uniform sampler2D uSdfTex; // RG16F: .r = keskin SDF, .g = Gaussian yumuşak SDF
uniform sampler2D uColorTex;

uniform int uChromeStyle;
uniform float uTime;
uniform float uEntryT;
uniform float uExitT;
uniform float uBevelDepth;    // 3B kabartma derinliği [0.4..2.0]
uniform float uLightSpeed;    // yansıma ışığı dönüş hızı
uniform float uGrainDust;     // yıldız tozu / analog gren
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

// Sıvı cam/krom iç yüzeyinde derin kubbe + organik yansıma dalgası yüksekliği (kalın gövdeler asla düz kalmaz)
float bevelHeight(vec2 uv, int style, float phase) {
    vec2 s = texture(uSdfTex, clamp(uv, 0.001, 0.999)).rg;
    float ripple = (vnoise(uv * 11.0 + vec2(phase * 0.18, -phase * 0.14)) - 0.5) * 0.14
                 + (vnoise(uv * 22.0 - vec2(phase * 0.12, phase * 0.20)) - 0.5) * 0.05;

    if (style == 2) {
        // "bomunaq": keskin tıraşlı sırtlı 3B ayna krom kabartması
        float dCrisp  = clamp((s.r - 0.50) * 3.1, 0.0, 1.0);
        float dSmooth = clamp((s.g - 0.49) * 2.5, 0.0, 1.0);
        // Sivri metalik sırt profili (yüzey içi asla düz plato olmaz)
        float tent = pow(dCrisp, 0.68) * 0.58 + pow(dSmooth, 0.78) * 0.42;
        return tent + ripple * 0.65 * smoothstep(0.05, 0.45, dCrisp);
    }

    // "stay" & "SHINE": geniş yarıçaplı şişkin sıvı cam/folyo kubbesi + iç sıvı dalgası
    float t = clamp((s.g - 0.488) * 2.25, 0.0, 1.0);
    float dome = sqrt(max(0.0, 1.0 - (1.0 - t) * (1.0 - t)));
    // Çift katmanlı yumuşak iç oyuk-kabartma: kenarlarda dik, merkezde derin sıvı yansıması
    float sculpted = mix(dome, pow(t, 0.58), 0.35);
    return sculpted + ripple * (style == 1 ? 0.95 : 0.72) * smoothstep(0.08, 0.55, t);
}

vec3 computeNormal(vec2 uv, int style, float depthMul, float phase) {
    float eps = (style == 2) ? 0.0028 : 0.0046;
    float hL = bevelHeight(uv - vec2(eps, 0.0), style, phase);
    float hR = bevelHeight(uv + vec2(eps, 0.0), style, phase);
    float hD = bevelHeight(uv - vec2(0.0, eps), style, phase);
    float hU = bevelHeight(uv + vec2(0.0, eps), style, phase);

    float gx = (hR - hL) / (2.0 * eps);
    float gy = (hU - hD) / (2.0 * eps);
    float scale = (style == 2 ? 0.078 : 0.072) * depthMul;
    return normalize(vec3(-gx * scale, -gy * scale, 1.0));
}

// Stil 0 ("stay"): Koyu Obsidyen Çekirdekli Buz Cam & Limon-Cyan Kromatik Kostik
vec3 envIceGlass(vec3 R, vec3 N, float fresnel, float interiorDepth, float phase) {
    float ang = atan(R.y, R.x);
    float band1 = sin(R.y * 6.5 + R.x * 3.8 + phase * 0.85) * 0.5 + 0.5;
    float band2 = sin(R.x * 5.8 - R.y * 5.2 + phase * 0.65) * 0.5 + 0.5;
    float ribbon = sin(ang * 2.0 + R.y * 4.5 + phase * 0.5) * 0.5 + 0.5;

    vec3 pitchObsidian = vec3(0.008, 0.022, 0.062);
    vec3 deepSapphire  = vec3(0.020, 0.180, 0.580);
    vec3 electricCyan  = vec3(0.080, 0.860, 1.000);
    vec3 lemonCaustic  = vec3(0.980, 0.960, 0.360);
    vec3 iceWhite      = vec3(0.960, 0.990, 1.000);

    // Kalın harf gövdesinde referanstaki derin karanlık saydam cam çekirdeği
    vec3 col = mix(pitchObsidian, deepSapphire, smoothstep(0.28, 0.85, band1) * (0.42 + 0.58 * fresnel));
    // Omuzlarda elektrik cyan sıvı cam kuşağı
    float cyanZone = smoothstep(0.35, 0.86, band2) * smoothstep(0.10, 0.72, fresnel + (1.0 - interiorDepth) * 0.45);
    col = mix(col, electricCyan, cyanZone * 0.92);

    // Referanstaki keskin sarı-limon kromatik kırılma (kostik şeritler)
    float caustic = pow(clamp(ribbon * band2, 0.0, 1.0), 3.2) * (0.28 + 0.72 * fresnel);
    col = mix(col, lemonCaustic, clamp(caustic * 1.15, 0.0, 0.95));

    // Koyu cam kırılma derinliği (iç merkez daha koyu, cam kenarları berrak parlak)
    col *= mix(1.08, 0.46, smoothstep(0.35, 0.92, interiorDepth) * (1.0 - fresnel * 0.75));

    // Stüdyo softbox ayna yansımaları + keskin buz-beyaz Fresnel cam halkası
    vec3 L1 = normalize(vec3(0.45 * cos(phase * 0.5), 0.78, 0.56));
    vec3 L2 = normalize(vec3(-0.68, -0.42, 0.60));
    float spec1 = pow(max(dot(N, L1), 0.0), 46.0);
    float spec2 = pow(max(dot(N, L2), 0.0), 20.0);
    col += iceWhite * spec1 * 1.65 + electricCyan * spec2 * 0.72;
    col += mix(electricCyan, iceWhite, 0.70) * pow(fresnel, 2.0) * 1.30;
    return col;
}

// Stil 1 ("SHINE"): Yüksek Kontrastlı Holografik Zümrüt + Sıcak Altın + İridyum Mor Folyo
vec3 envHoloFoil(vec3 R, vec3 N, float fresnel, float interiorDepth, float phase) {
    float horizon = R.y + 0.36 * sin(R.x * 4.6 + phase * 0.75) + 0.18 * cos(R.y * 5.4 - phase * 0.5);
    float waveG   = sin(R.x * 5.8 + R.y * 3.8 + phase * 0.85) * 0.5 + 0.5;
    float waveV   = sin(R.y * 8.0 - R.x * 5.0 + phase * 0.65) * 0.5 + 0.5;

    vec3 pitchJade   = vec3(0.006, 0.075, 0.042);
    vec3 vividGreen  = vec3(0.015, 0.780, 0.380);
    vec3 mintSpec    = vec3(0.550, 1.000, 0.760);
    vec3 moltenGold  = vec3(1.000, 0.560, 0.040);
    vec3 hotViolet   = vec3(0.760, 0.180, 0.980);

    // Koyu krom zümrüt gövde (ACES altında pastel solmayı önleyen zengin doygunluk)
    vec3 col = mix(pitchJade, vividGreen, smoothstep(0.18, 0.82, waveG));

    // Referanstaki belirgin sıcak altın-turuncu metalik folyo şeritleri
    float goldMask = smoothstep(0.24, 0.64, horizon) * (0.42 + 0.58 * fresnel)
                   + pow(smoothstep(0.62, 0.96, waveV), 2.1) * 0.58;
    col = mix(col, moltenGold, clamp(goldMask * 0.92, 0.0, 0.94));

    // İnce-film mor/eflatun iridyum geçiş çizgisi
    float violEdge = exp(-pow((horizon - 0.14) * 5.5, 2.0)) * 0.88
                   + exp(-pow((waveV - 0.62) * 6.8, 2.0)) * fresnel * 0.78;
    col = mix(col, hotViolet, clamp(violEdge, 0.0, 0.88));

    // Keskin koyu krom kırılma vadisi (gerçek 3B metalik folyo derinliği)
    float darkCrease = exp(-pow((horizon + 0.16) * 5.2, 2.0));
    col *= mix(0.95, 0.10, darkCrease * 0.92);

    // Keskin ama doygunluğu patlatmayan metalik ayna parıltıları
    vec3 L1 = normalize(vec3(-0.32, 0.78, 0.56));
    vec3 L2 = normalize(vec3(0.66, -0.34, 0.64));
    float spec1 = pow(max(dot(N, L1), 0.0), 48.0);
    float spec2 = pow(max(dot(N, L2), 0.0), 22.0);
    col += mintSpec * spec1 * 1.15 + moltenGold * spec2 * 0.72;
    col += mix(vividGreen, mintSpec, 0.40) * pow(fresnel, 2.3) * 0.80;
    return col;
}

// Stil 2 ("bomunaq"): Jilet Keskin Ayna Gümüş 3B Krom + Elektrik Kobalt Mavi Yansıma
vec3 envSilverBlueChrome(vec3 R, vec3 N, float fresnel, float phase) {
    // Yüksek kontrastlı zebra-krom ufuk profili (saf beyaz + koyu lacivert + elektrik kobalt)
    float h = R.y * 1.18 + 0.34 * sin(R.x * 5.2 + phase * 0.8) + 0.18 * cos(R.y * 6.0 - R.x * 3.0);

    vec3 pureChrome  = vec3(0.98, 0.99, 1.00);
    vec3 iceSilver   = vec3(0.70, 0.80, 0.96);
    vec3 pitchCobalt = vec3(0.015, 0.032, 0.115);
    vec3 elecCobalt  = vec3(0.10, 0.34, 1.00);

    // Çok şeritli ayna-krom yansıma (beyaz <-> koyu <-> elektrik mavi <-> beyaz)
    float zebra = sin(h * 7.2) * 0.5 + 0.5;
    vec3 col;
    if (h > 0.10) {
        col = mix(iceSilver, pureChrome, smoothstep(0.10, 0.42, h));
        col = mix(col, pitchCobalt, exp(-pow((h - 0.55) * 6.5, 2.0)) * 0.78);
    } else if (h > -0.18) {
        float t = smoothstep(-0.18, 0.10, h);
        col = mix(pitchCobalt, pureChrome, pow(t, 2.8));
    } else {
        float t = smoothstep(-0.78, -0.18, h);
        col = mix(elecCobalt * 1.25, pitchCobalt, t * 0.76);
        col = mix(col, pureChrome, pow(zebra, 4.5) * 0.65);
    }

    // Keskin metalik sırt parıltıları + elektrik kobalt Fresnel kenarı
    vec3 L1 = normalize(vec3(0.35 * cos(phase * 0.5), 0.74, 0.58));
    vec3 L2 = normalize(vec3(-0.64, 0.22, 0.70));
    float spec1 = pow(max(dot(N, L1), 0.0), 54.0);
    float spec2 = pow(max(dot(N, L2), 0.0), 26.0);
    col += vec3(1.0) * (spec1 * 1.65 + spec2 * 0.90);
    col = mix(col, elecCobalt * 1.45, pow(fresnel, 1.9) * 0.80);
    return col;
}

void main() {
    float env = smoothstep(0.0, 0.28, uEntryT) * (1.0 - smoothstep(0.72, 1.0, uExitT));
    if (env < 0.002) {
        discard;
    }

    vec2 sdf = texture(uSdfTex, vUv).rg;
    float sdfCrisp = sdf.r;
    float mask = texture(uMaskTex, vUv).r;
    float phase = uTime * (0.60 + 0.85 * uLightSpeed);
    float interiorDepth = clamp((sdf.g - 0.50) * 3.0, 0.0, 1.0);

    vec3 N = computeNormal(vUv, uChromeStyle, uBevelDepth * (1.0 + 0.18 * uAudioBass), phase);
    vec3 V = vec3(0.0, 0.0, 1.0);
    vec3 R = reflect(-V, N);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float fresnel = pow(1.0 - ndotv, 1.75);

    vec3 surfaceCol;
    vec3 outerGlowCol;
    float outerGlowAmt = 0.0;

    if (uChromeStyle == 0) {
        surfaceCol = envIceGlass(R, N, fresnel, interiorDepth, phase);
        // Keskin çift cam dış + iç kontur parlaması ("stay" imzası)
        float rimOuter = exp(-pow((sdfCrisp - 0.504) * 56.0, 2.0));
        float rimInner = exp(-pow((sdfCrisp - 0.528) * 36.0, 2.0));
        surfaceCol += vec3(0.55, 0.94, 1.00) * rimOuter * 1.05 + vec3(0.95, 0.98, 0.65) * rimInner * 0.32;
        outerGlowCol = vec3(0.04, 0.42, 0.90);
        outerGlowAmt = smoothstep(0.28, 0.50, sdf.g) * (1.0 - mask) * 0.42;
    } else if (uChromeStyle == 1) {
        surfaceCol = envHoloFoil(R, N, fresnel, interiorDepth, phase);
        float rimLine = exp(-pow((sdfCrisp - 0.504) * 58.0, 2.0));
        surfaceCol += vec3(0.58, 1.00, 0.78) * rimLine * 0.90;
        outerGlowCol = vec3(0.04, 0.58, 0.30);
        // Harf siluetini takip eden yumuşak zümrüt ortam buğusu (kare kutu kenarı oluşturmaz!)
        float tight = smoothstep(0.26, 0.50, sdf.g) * (1.0 - mask) * 0.52;
        float mist  = smoothstep(0.06, 0.48, sdf.g) * (1.0 - mask) * 0.24;
        outerGlowAmt = tight + mist;
    } else {
        surfaceCol = envSilverBlueChrome(R, N, fresnel, phase);
        // "bomunaq" keskin ve yoğun elektrik kobalt mavi dış neon halesi
        outerGlowCol = vec3(0.08, 0.30, 1.00);
        float tightHalo = exp(-max(0.0, 0.502 - sdfCrisp) * 20.0) * (1.0 - mask);
        float wideHalo  = smoothstep(0.22, 0.50, sdf.g) * (1.0 - mask) * 0.78;
        outerGlowAmt = (tightHalo * 1.32 + wideHalo * 0.80) * (1.0 + 0.25 * uAudioBass);
    }

    // Radyal sönümlü yıldız tozu (16:9 kadrajda kare kutu sınırı ASLA görünmez!)
    float radialFade = smoothstep(0.46, 0.16, length(vUv - vec2(0.5)));
    vec3 bgCol = vec3(0.0);
    if (uTransparentBg < 0.5 && uGrainDust > 0.01 && uChromeStyle != 2) {
        vec2 cell = floor(gl_FragCoord.xy / 3.0);
        float star = step(0.9980, hash21(cell)) * (0.45 + 0.55 * sin(uTime * 2.4 + hash21(cell * 1.7) * 6.2831));
        bgCol = vec3(star * 0.72 * uGrainDust * radialFade);
    }

    // Harf + dış neon/ortam halesi birleşimi (tamamen siyah arka plana doğal oturur)
    vec3 col = bgCol + outerGlowCol * outerGlowAmt;
    col = mix(col, surfaceCol, smoothstep(0.15, 0.85, mask));

    // bomunaq stilinde ince analog film greni sadece harf + mavi neon halesi üstüne işlenir (kare kutu yok!)
    if (uChromeStyle == 2 && uGrainDust > 0.02) {
        float g2 = (hash21(floor(gl_FragCoord.xy) + floor(uTime * 12.0) * 0.03) - 0.5) * 0.09 * uGrainDust;
        col += vec3(g2) * clamp(mask + outerGlowAmt * 0.85, 0.0, 1.0);
    }

    float quadEdge = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
    float quadFade = smoothstep(0.0, 0.06, quadEdge);
    col *= uBrightness * env * quadFade;

    float outAlpha = clamp(max(mask, outerGlowAmt * 0.88) * env * quadFade, 0.0, 1.0);
    if (uTransparentBg < 0.5) {
        outAlpha = max(outAlpha, clamp(length(bgCol), 0.0, 1.0) * quadFade);
    }
    if (outAlpha < 0.002 && dot(col, col) < 1e-6) {
        discard;
    }
    fragColor = vec4(col, outAlpha);
}
