#version 330 core

// Stil 4 ("HAZE"): Diyagonal Volumetrik Işık Hüzmesi + Jilet Beyaz Kontur + Parlak Mavi İpek Dolgu
in vec2 vUv;

uniform sampler2D uMaskTex;
uniform sampler2D uSdfTex;
uniform sampler2D uColorTex;

uniform float uTime;
uniform float uEntryT;
uniform float uExitT;
uniform float uRayLength;     // ışık hüzmesi uzunluğu [0.2..2.0]
uniform float uRayAngle;      // hüzme açısı (radyan, varsayılan -58° sağ-aşağı)
uniform float uLightSpeed;
uniform float uBrightness;
uniform float uAudioBass;
uniform float uTransparentBg;

out vec4 fragColor;

// Interleaved Gradient Noise: ultra pürüzsüz bantlaşmasız volumetrik dither
float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
    float env = smoothstep(0.0, 0.28, uEntryT) * (1.0 - smoothstep(0.72, 1.0, uExitT));
    if (env < 0.002) {
        discard;
    }

    float sdf = texture(uSdfTex, vUv).r;
    float mask = texture(uMaskTex, vUv).r;

    // 48-tap IGN dithered diyagonal volumetrik ışık hüzmesi + gölge kanalları
    vec2 rayDir = vec2(cos(uRayAngle), sin(uRayAngle));
    float maxLen = (0.30 * uRayLength) * (1.0 + 0.18 * uAudioBass);
    const int STEPS = 48;
    float jitter = (ign(gl_FragCoord.xy) - 0.5) / float(STEPS);

    float lightShaft = 0.0;
    float shadowOcclusion = 0.0;
    for (int i = 1; i <= STEPS; ++i) {
        float t = clamp((float(i) / float(STEPS)) + jitter, 0.0, 1.0);
        vec2 suv = vUv - rayDir * (t * maxLen);
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
            continue;
        }
        float sSdf = texture(uSdfTex, suv).r;
        float sMask = texture(uMaskTex, suv).r;
        float edgeEmit = exp(-pow((sSdf - 0.502) * 28.0, 2.0));
        float decay = pow(1.0 - t, 1.72);
        lightShaft += (edgeEmit * 1.38 + sMask * 0.22) * decay;
        shadowOcclusion = max(shadowOcclusion, sMask * decay * 0.65);
    }
    lightShaft /= float(STEPS) * 0.13;

    // Harfin iç dolgu gradyanı: derin gece lacivertinden elektrik mavi-camgöbeği çapraz ipek parlama
    float phase = uTime * (0.55 + 0.65 * uLightSpeed);
    float diag = vUv.x * 1.35 + vUv.y * 1.15;
    float sheen1 = sin(diag * 7.2 - phase * 1.3) * 0.5 + 0.5;
    float sheen2 = cos(vUv.x * 5.2 - vUv.y * 6.5 + phase * 0.9) * 0.5 + 0.5;
    float glossy = pow(clamp(sheen1 * 0.68 + sheen2 * 0.42, 0.0, 1.0), 1.75);

    vec3 deepNavy  = vec3(0.012, 0.035, 0.125);
    vec3 royalBlue = vec3(0.02, 0.34, 0.96);
    vec3 skyCyan   = vec3(0.22, 0.84, 1.00);
    vec3 pureWhite = vec3(0.97, 0.99, 1.00);

    vec3 fillCol = mix(deepNavy, royalBlue, smoothstep(0.12, 0.68, glossy));
    fillCol = mix(fillCol, skyCyan, smoothstep(0.45, 0.92, glossy));
    float bottomGlow = exp(-max(0.0, sdf - 0.50) * 14.0) * smoothstep(0.62, 0.34, vUv.y);
    fillCol = mix(fillCol, pureWhite, clamp(bottomGlow * 0.72 + pow(glossy, 4.0) * 0.45, 0.0, 0.85));

    // Jilet gibi keskin parlak beyaz dış kontur çizgisi
    float outline  = exp(-pow((sdf - 0.502) * 58.0, 2.0));
    float innerRim = exp(-pow((sdf - 0.512) * 38.0, 2.0));

    // Volumetrik ışık hüzmesi rengi (parlak buz beyazı -> yumuşak çelik mavisi sis)
    vec3 shaftCol = mix(vec3(0.32, 0.52, 0.78), pureWhite, clamp(lightShaft * 0.68, 0.0, 1.0));
    vec3 raysRgb  = shaftCol * lightShaft * (1.0 - mask) * (1.0 - shadowOcclusion * 0.30);

    vec3 col = raysRgb;
    col = mix(col, fillCol, smoothstep(0.18, 0.82, mask));
    col += pureWhite * (outline * 1.45 + innerRim * 0.42);

    float quadEdge = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
    float quadFade = smoothstep(0.0, 0.06, quadEdge);
    col *= uBrightness * env * quadFade;

    float outAlpha = clamp(max(max(mask, outline), clamp(lightShaft * 0.82, 0.0, 1.0)) * env * quadFade, 0.0, 1.0);
    if (outAlpha < 0.002 && dot(col, col) < 1e-6) {
        discard;
    }
    fragColor = vec4(col, outAlpha);
}
