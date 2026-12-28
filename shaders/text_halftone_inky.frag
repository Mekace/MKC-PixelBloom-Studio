#version 330 core

// Stil 5 ("INKY"): Saf Beyaz Çekirdek + Çift Yönlü Diyagonal Camgöbeği/Alev Turuncusu Halftone Nokta Akışı
in vec2 vUv;

uniform sampler2D uMaskTex;
uniform sampler2D uSdfTex;
uniform sampler2D uColorTex;

uniform float uTime;
uniform float uEntryT;
uniform float uExitT;
uniform float uRayLength;       // diyagonal iz uzunluğu
uniform float uHalftoneDensity; // halftone nokta ızgara yoğunluğu [40..180]
uniform float uLightSpeed;
uniform float uBrightness;
uniform float uAudioBass;
uniform float uTransparentBg;

out vec4 fragColor;

float halftoneScreen(vec2 uv, float density, float coverage) {
    // 45 derece döndürülmüş pop-art / risoprint nokta ızgarası
    float c = 0.70710678;
    vec2 rotUv = mat2(c, -c, c, c) * (uv * density);
    vec2 cell = fract(rotUv) - 0.5;
    float dist = length(cell);
    // Kapsama büyüdükçe nokta çapı büyür, kuyruk ucunda iğne ucu noktalara küçülür
    float radius = sqrt(clamp(coverage, 0.0, 1.0)) * 0.66;
    return smoothstep(radius + 0.08, radius - 0.08, dist);
}

void main() {
    float env = smoothstep(0.0, 0.28, uEntryT) * (1.0 - smoothstep(0.72, 1.0, uExitT));
    if (env < 0.002) {
        discard;
    }

    float mask = texture(uMaskTex, vUv).r;
    float slide = max(1.0 - smoothstep(0.0, 1.0, uEntryT), smoothstep(0.0, 1.0, uExitT));

    // Sol-üst (camgöbeği/kobalt) ve sağ-alt (sarı/turuncu/kızıl) çift yönlü diyagonal akış
    vec2 diagDir = normalize(vec2(0.64, -0.77));
    float maxLen = (0.24 * uRayLength + 0.14 * slide) * (1.0 + 0.16 * uAudioBass);
    float wavePhase = uTime * (1.2 + 1.0 * uLightSpeed);

    const int STEPS = 28;
    float coolEnergy = 0.0;
    float coolDistW = 0.0;
    float warmEnergy = 0.0;
    float warmDistW = 0.0;

    for (int i = 1; i <= STEPS; ++i) {
        float t = float(i) / float(STEPS);
        float sway = sin(t * 5.0 - wavePhase) * 0.012 * t;
        vec2 perp = vec2(-diagDir.y, diagDir.x);

        // Sol-üst iz: mevcut pikselden sağ-aşağıdaki harfi örnekler (iz harften sol-yukarı çıkar)
        vec2 uvCool = vUv + diagDir * (t * maxLen) + perp * sway;
        if (uvCool.x >= 0.0 && uvCool.x <= 1.0 && uvCool.y >= 0.0 && uvCool.y <= 1.0) {
            float mC = texture(uMaskTex, uvCool).r;
            float wC = pow(1.0 - t, 1.55);
            coolEnergy += mC * wC;
            coolDistW += mC * wC * t;
        }

        // Sağ-alt iz: mevcut pikselden sol-yukarıdaki harfi örnekler (iz harften sağ-aşağı akar)
        vec2 uvWarm = vUv - diagDir * (t * maxLen) - perp * sway;
        if (uvWarm.x >= 0.0 && uvWarm.x <= 1.0 && uvWarm.y >= 0.0 && uvWarm.y <= 1.0) {
            float mW = texture(uMaskTex, uvWarm).r;
            float wW = pow(1.0 - t, 1.45);
            warmEnergy += mW * wW;
            warmDistW += mW * wW * t;
        }
    }

    float normDiv = float(STEPS) * 0.28;
    float coolAmp = clamp(coolEnergy / normDiv, 0.0, 1.0);
    float warmAmp = clamp(warmEnergy / normDiv, 0.0, 1.0);
    float coolT = coolEnergy > 1e-4 ? clamp(coolDistW / coolEnergy, 0.0, 1.0) : 0.0;
    float warmT = warmEnergy > 1e-4 ? clamp(warmDistW / warmEnergy, 0.0, 1.0) : 0.0;

    // Soğuk rampa (sol-üst): parlak aqua-cyan -> elektrik kobalt -> derin çivit mavi
    vec3 cAqua   = vec3(0.06, 0.92, 1.00);
    vec3 cCobalt = vec3(0.08, 0.34, 1.00);
    vec3 cIndigo = vec3(0.02, 0.05, 0.34);
    vec3 coolCol = coolT < 0.45
        ? mix(cAqua, cCobalt, coolT / 0.45)
        : mix(cCobalt, cIndigo, (coolT - 0.45) / 0.55);

    // Sıcak rampa (sağ-alt): güneş sarısı -> alev turuncusu -> derin kızıl kor
    vec3 cYellow = vec3(1.00, 0.94, 0.22);
    vec3 cOrange = vec3(1.00, 0.40, 0.04);
    vec3 cRed    = vec3(0.68, 0.03, 0.08);
    vec3 warmCol = warmT < 0.40
        ? mix(cYellow, cOrange, warmT / 0.40)
        : mix(cOrange, cRed, (warmT - 0.40) / 0.60);

    // Halftone nokta matrisi — harfe yakın yerler yoğun, kuyruk uçları zarif noktalara dönüşür
    float density = max(36.0, uHalftoneDensity);
    float dotsCool = halftoneScreen(vUv, density, coolAmp * 1.12);
    float dotsWarm = halftoneScreen(vUv, density, warmAmp * 1.15);

    // Noktalar + alttan ince yumuşak atmosfer parıltısı (INKY referansındaki pürüzsüz haleli baskı hissi)
    vec3 trailCool = coolCol * (dotsCool * coolAmp * 1.25 + coolAmp * coolAmp * 0.35);
    vec3 trailWarm = warmCol * (dotsWarm * warmAmp * 1.32 + warmAmp * warmAmp * 0.38);

    vec3 col = trailCool + trailWarm;
    // Saf parlak beyaz harf çekirdeği
    vec3 whiteCore = vec3(1.00, 0.99, 0.97);
    col = mix(col, whiteCore * 1.18, smoothstep(0.22, 0.80, mask));

    float quadEdge = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
    float quadFade = smoothstep(0.0, 0.05, quadEdge);
    col *= uBrightness * env * quadFade;

    float trailAlpha = clamp((dotsCool * coolAmp + dotsWarm * warmAmp) * 0.95 + (coolAmp + warmAmp) * 0.28, 0.0, 1.0);
    float outAlpha = clamp(max(mask, trailAlpha) * env * quadFade, 0.0, 1.0);
    if (outAlpha < 0.002 && dot(col, col) < 1e-6) {
        discard;
    }
    fragColor = vec4(col, outAlpha);
}
