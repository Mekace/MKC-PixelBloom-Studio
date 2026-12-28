#version 330 core

in vec2 vUv;

uniform sampler2D uMaskTex;
uniform sampler2D uSdfTex;
uniform sampler2D uColorTex;

uniform float uTime;
uniform float uEntryT;         // 0 -> 1 giriş (ışık çizgisinden harfe kilitlenme)
uniform float uExitT;          // 0 -> 1 çıkış (harften ışık çizgisine dağılma)
uniform float uStreakLength;   // ışık izi uzunluğu [0..2]
uniform float uStreakAngle;    // radyan (0 = yatay)
uniform float uGlitchStrength; // RGB chromatic aberration & jitter [0..1.5]
uniform float uBrightness;
uniform float uAudioBass;
uniform float uAudioTreble;

out vec4 fragColor;

float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

void main() {
    float ca = cos(uStreakAngle);
    float sa = sin(uStreakAngle);
    vec2 dir = vec2(ca, sa);

    // Giriş/çıkış ışık kayması (0 = tam net bekleme, 1 = tamamen ışık çizgisine dağılmış)
    float slide = max(1.0 - smoothstep(0.0, 1.0, uEntryT), smoothstep(0.0, 1.0, uExitT));
    float slideSign = uExitT > 0.001 ? 1.0 : -1.0;

    // Anlık yatay glitch şerit titreşimleri
    float timeSlot = floor(uTime * 14.0);
    float bandId = floor(vUv.y * 26.0);
    float bandRnd = hash11(bandId * 13.7 + timeSlot * 5.3);
    float pulseGate = step(0.86 - 0.20 * slide - 0.10 * uAudioTreble, bandRnd);
    float jitterMag = (hash11(bandId * 7.1 + timeSlot * 19.3) - 0.5) * 0.042 * uGlitchStrength * (0.45 + 1.35 * slide);
    vec2 glitchUv = vUv + dir * (pulseGate * jitterMag + slideSign * slide * slide * 0.24);

    // RGB renk ayrışması (Chromatic Aberration)
    float caOff = (0.0032 + 0.011 * slide + 0.005 * pulseGate + 0.003 * uAudioBass) * uGlitchStrength;
    float mR = texture(uMaskTex, clamp(glitchUv + dir * caOff, 0.001, 0.999)).r;
    float mG = texture(uMaskTex, clamp(glitchUv, 0.001, 0.999)).r;
    float mB = texture(uMaskTex, clamp(glitchUv - dir * caOff, 0.001, 0.999)).r;

    vec3 baseTint = texture(uColorTex, clamp(glitchUv, 0.001, 0.999)).rgb;
    vec3 coreCol = vec3(mR, mG, mB) * baseTint * (1.0 - 0.55 * slide);
    float coreMask = max(mG, 0.5 * (mR + mB));

    // Harf kenarlarından (SDF sınırı + parlak çekirdek) yönlü yüksek enerjili ışık çizgileri (24-tap dithered)
    float effLen = (0.085 * uStreakLength + 0.24 * slide) * (1.0 + 0.25 * uAudioBass);
    const int TAPS = 24;
    float tapJitter = (hash11(gl_FragCoord.x * 0.73 + gl_FragCoord.y * 1.91 + uTime * 13.7) - 0.5) * (2.0 / float(TAPS));
    vec3 streakAcc = vec3(0.0);
    float streakAlphaAcc = 0.0;

    for (int i = 0; i < TAPS; ++i) {
        float fi = clamp((float(i) / float(TAPS - 1)) * 2.0 - 1.0 + tapJitter, -1.0, 1.0); // -1 .. +1
        float w = exp(-abs(fi) * mix(2.3, 1.15, slide));
        vec2 suv = glitchUv + dir * (fi * effLen);
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
            continue;
        }
        float sm = texture(uMaskTex, suv).r;
        float sdf = texture(uSdfTex, suv).r;
        // Harf kenarı vurgusu (sdf ≈ 0.5) + iç gövde parıltısı
        float edgeGlow = exp(-pow((sdf - 0.50) * 14.0, 2.0)) * 1.65;
        float energy = sm * 0.72 + edgeGlow * 0.78;
        vec3 sc = texture(uColorTex, suv).rgb;
        // Hafif spektral renk ayrışması iz boyunca (kızıl-turuncu / buz-camgöbeği)
        vec3 prism = vec3(1.0 + 0.30 * fi, 1.0, 1.0 - 0.30 * fi);
        streakAcc += sc * prism * energy * w;
        streakAlphaAcc += energy * w;
    }
    streakAcc /= float(TAPS) * 0.30;
    streakAlphaAcc /= float(TAPS) * 0.34;

    // İnce yatay enerji tarama çizgisi (parlak bölgelerde mikro kinetik titreşim)
    float scanShimmer = 0.92 + 0.08 * sin(vUv.y * 420.0 + uTime * 18.0);
    float streakBoost = (0.58 * uStreakLength + 1.15 * slide) * scanShimmer;
    vec3 finalCol = (coreCol * 1.18 + streakAcc * streakBoost) * uBrightness;

    // Giriş/çıkışta yumuşak görünürlük zarfı
    float visEnv = smoothstep(0.0, 0.22, uEntryT) * (1.0 - smoothstep(0.76, 1.0, uExitT));
    finalCol *= visEnv;
    float outAlpha = clamp((coreMask * (1.0 - 0.45 * slide) + streakAlphaAcc * streakBoost * 0.78) * visEnv, 0.0, 1.0);

    if (outAlpha < 0.002 && dot(finalCol, finalCol) < 1e-6) {
        discard;
    }
    fragColor = vec4(finalCol, outAlpha);
}
