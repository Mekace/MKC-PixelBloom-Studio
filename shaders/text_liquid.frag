#version 330 core

in vec2 vUv;

uniform sampler2D uMaskTex;
uniform sampler2D uSdfTex;
uniform sampler2D uColorTex;

uniform float uTime;
uniform float uRevealT;        // 0 -> 1 dumandan yoğunlaşarak belirme
uniform float uDissolveT;      // 0 -> 1 tekrar dumana dağılma
uniform float uTurbulence;     // FBM türbülans şiddeti
uniform int uFlowDir;          // 0 = Yukarı (Duman), 1 = Yatay (Rüzgar), 2 = Dairesel (Sıvı)
uniform float uDissolveThresh; // dağılma eşiği yumuşaklığı [0.1..1.0]
uniform float uBrightness;
uniform float uAudioBass;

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
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
    float val = 0.0;
    float amp = 0.52;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 5; ++i) {
        val += amp * vnoise(p);
        p = rot * p * 2.04 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return val;
}

void main() {
    // Akış yönüne göre FBM duman/sıvı sürüklenme vektörü
    vec2 flowVel;
    if (uFlowDir == 1) {
        flowVel = vec2(-0.55, 0.08); // Yatay sağa doğru akış
    } else if (uFlowDir == 2) {
        vec2 c = vUv - vec2(0.5);
        flowVel = vec2(-c.y, c.x) * 0.95; // Dairesel sıvı girdap
    } else {
        flowVel = vec2(0.04, -0.58); // Yukarı yükselen duman (UV'de v arttıkça yukarı)
    }

    float stateDisperse = max(1.0 - smoothstep(0.0, 1.0, uRevealT), smoothstep(0.0, 1.0, uDissolveT));
    float tFlow = uTime * (0.45 + 0.35 * uTurbulence);

    // Domain-warped FBM duman alanı
    vec2 p = vUv * vec2(5.2, 3.6) + flowVel * tFlow;
    float n1 = fbm(p);
    float n2 = fbm(p + vec2(n1 * 2.1, -n1 * 1.7) + vec2(2.4, 5.1));
    float n3 = fbm(p * 1.45 + vec2(n2 * 1.6, n1 * 1.4) - flowVel * tFlow * 0.45);
    vec2 warpVec = vec2(n2 - 0.5, n3 - 0.5);

    // Dağılma anında harf UV'si akış yönüne ve FBM girdabına karışır
    float warpAmt = (0.012 + 0.145 * stateDisperse * stateDisperse) * (0.50 + uTurbulence * 0.85);
    vec2 drift = -flowVel * stateDisperse * stateDisperse * 0.22;
    vec2 warpedUv = vUv + warpVec * warpAmt + drift;

    if (warpedUv.x < 0.0 || warpedUv.x > 1.0 || warpedUv.y < 0.0 || warpedUv.y > 1.0) {
        discard;
    }

    float sdf = texture(uSdfTex, warpedUv).r;   // 0.50 = harf kenarı, >0.5 iç, <0.5 dış
    float mask = texture(uMaskTex, warpedUv).r;
    vec3 baseCol = texture(uColorTex, clamp(warpedUv, 0.002, 0.998)).rgb;

    // Organik SDF + FBM yoğunlaşma / çözülme eşiği
    float threshSoft = mix(0.06, 0.28, clamp(uDissolveThresh, 0.1, 1.0));
    float noiseMod = (n2 * 0.62 + n3 * 0.38 - 0.46) * (0.24 + 0.58 * stateDisperse) * (0.55 + 0.72 * uTurbulence);
    float sdfEdge = mix(0.485, 0.76, pow(stateDisperse, 1.35));
    float body = smoothstep(sdfEdge - threshSoft, sdfEdge + threshSoft * 0.60, sdf + noiseMod);

    // Harf netleştiğinde (hold) crisp maske ile organik sıvı kenarı harmanla
    float crispBlend = 1.0 - smoothstep(0.0, 0.36, stateDisperse);
    float solidLetter = mix(body, max(mask, body * 0.82), crispBlend);

    // Harf çevresinde ve akış yönünde yükselen dramatik FBM duman kıvrımları (quad kenarında yumuşak sönümleme)
    vec2 trailUv = clamp(vUv + flowVel * (0.040 + 0.055 * n1) + warpVec * 0.040 * uTurbulence, 0.002, 0.998);
    float sdfTrail = texture(uSdfTex, trailUv).r;
    float smokeField = max(sdf, sdfTrail * 0.94);
    float smokeBand = smoothstep(0.22, 0.54, smokeField + noiseMod * 1.25) * (1.0 - solidLetter * 0.70);
    float smokeWisp = smokeBand * pow(clamp(n3 * 1.32, 0.0, 1.0), 1.50)
                      * (0.48 + 1.15 * stateDisperse) * (0.42 + 0.65 * uTurbulence);

    // Sıvı/duman kenarında yumuşak parıltılı ışık çizgisi
    float rimGlow = exp(-pow((sdf + noiseMod - sdfEdge) / max(threshSoft * 0.95, 0.045), 2.0))
                    * (0.38 + 0.95 * stateDisperse + 0.25 * uAudioBass);

    vec3 smokeTint = mix(baseCol * 0.82, baseCol * 1.30 + vec3(0.08, 0.07, 0.11), n2);
    vec3 col = baseCol * solidLetter * (1.08 + 0.16 * uAudioBass)
               + smokeTint * smokeWisp * 0.88
               + (baseCol * 1.35 + vec3(0.12)) * rimGlow * 0.56;

    float quadEdge = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
    float quadFade = smoothstep(0.0, 0.10, quadEdge);
    float env = smoothstep(0.0, 0.16, uRevealT) * (1.0 - smoothstep(0.84, 1.0, uDissolveT)) * quadFade;
    col *= uBrightness * env;
    float alpha = clamp((solidLetter + smokeWisp * 0.72 + rimGlow * 0.35) * env, 0.0, 1.0);

    if (alpha < 0.002) {
        discard;
    }
    fragColor = vec4(col, alpha);
}
