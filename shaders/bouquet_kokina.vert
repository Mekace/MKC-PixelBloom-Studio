#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec3 aTangent;   // 3B lif / fırça yön vektörü
layout(location = 3) in vec2 aLocal;     // x: lif boyunca (-1..1), y: kalınlık (-1..1)
layout(location = 4) in vec2 aSizeKind;  // x: göreli uzunluk, y: katman tipi (0=kâğıt,1=yeşil,2=çiçek,3=kurdele)
layout(location = 5) in vec4 aRandom;

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;
uniform vec2 uResolution;

uniform float uStrokeLength;
uniform float uSwayStrength;
uniform float uBrightness;

uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;

uniform float uAudioBass;
uniform float uAudioMid;
uniform float uAudioTreble;

out vec2 vLocal;
out vec3 vColor;
out float vAlpha;
out float vKind;

void main() {
    float lum = dot(aColor, vec3(0.299, 0.587, 0.114));
    vec2 normUv = clamp(vec2(aPos.x / 1.35 + 0.5, (aPos.y + 0.82) / 1.55), 0.0, 1.0);
    float kind = aSizeKind.y;

    // 1. 5 Sinematik Intro Modu (buket sap -> külah -> kurdele -> çiçek açılımı!)
    vec3 center = aPos;
    float ease = 1.0;
    float introAlpha = 1.0;
    float introGlow = 0.0;

    if (uIntro < 0.999) {
        if (uIntroMode == 0) {
            float stagger = aRandom.x * 0.34;
            float prog = clamp((uIntro - stagger) / max(1.0 - stagger, 0.001), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.2);
            float sf = 1.0 - ease;
            float ang = aRandom.y * 6.2831853 + sf * 2.2;
            center += vec3(cos(ang), sin(ang), (aRandom.w - 0.5) * 1.6) * (0.45 + aRandom.z * 1.1) * sf;
            introAlpha = smoothstep(0.0, 0.22, prog);
        } else if (uIntroMode == 1) {
            // Aşağıdan Büyüme: önce sap & kraft külah -> sonra kurdele -> sonra çiçek kubbesi açılır!
            float delay = normUv.y * 0.62 + aRandom.x * 0.08;
            float prog = clamp((uIntro - delay) / max(0.32, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            center.x *= mix(0.58, 1.0, ease);
            center.y -= (1.0 - ease) * 0.18;
            center.z *= mix(0.55, 1.0, ease);
            introAlpha = smoothstep(0.0, 0.26, prog);
            introGlow = sin(prog * 3.14159265) * 0.40;
        } else if (uIntroMode == 2) {
            float delay = (1.0 - normUv.y) * 0.34 + aRandom.x * 0.18;
            float prog = clamp((uIntro - delay) / max(0.40, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.3);
            float side = (aPos.x >= 0.0) ? 1.0 : -1.0;
            center.x += side * (1.0 - ease) * (0.80 + aRandom.z * 0.45);
            introAlpha = smoothstep(0.0, 0.24, prog);
            introGlow = sin(prog * 3.14159265) * 0.35;
        } else if (uIntroMode == 3) {
            float rad = clamp(length(aPos.xy - vec2(0.0, 0.05)) * 1.15, 0.0, 1.0);
            float delay = rad * 0.52 + aRandom.x * 0.10;
            float prog = clamp((uIntro - delay) / max(0.38, 1.0 - delay), 0.0, 1.0);
            ease = 1.0 - pow(1.0 - prog, 3.0);
            center *= mix(0.22, 1.0, ease);
            introAlpha = smoothstep(0.0, 0.24, prog);
            introGlow = sin(prog * 3.14159265) * 0.42;
        } else {
            float delay = (1.0 - lum) * 0.46 + normUv.y * 0.26;
            float prog = clamp((uIntro - delay) / max(0.28, 1.0 - delay), 0.0, 1.0);
            ease = prog * prog * (3.0 - 2.0 * prog);
            introAlpha = ease;
            introGlow = sin(prog * 3.14159265) * 0.55;
        }
    }

    // 2. Kokina tarzı alttan (sap tabanından y=-0.78) sabitlenen buket rüzgar salınımı!
    float pivotY = -0.78;
    float hNorm = clamp((center.y - pivotY) / 1.45, 0.0, 1.2);
    float swayAng = sin(uTime * 1.35) * 0.042 * uSwayStrength * (1.0 + uAudioBass * 0.55);
    float cs = cos(swayAng * hNorm);
    float sn = sin(swayAng * hNorm);
    vec2 rel = vec2(center.x, center.y - pivotY);
    center.x = rel.x * cs - rel.y * sn;
    center.y = pivotY + rel.x * sn + rel.y * cs;

    // Yaprak ve çiçek uçlarında ince esinti titreşimi (gust)
    float leafFlex = (kind > 0.5 && kind < 2.5) ? 1.0 : 0.25;
    float gust = sin(uTime * 2.2 + center.x * 3.5 + center.y * 2.4 + aRandom.x * 4.0)
               * 0.014 * uSwayStrength * hNorm * leafFlex * (1.0 + uAudioBass * 0.65);
    center.x += gust;
    center.z += cos(uTime * 1.8 + center.x * 2.8) * 0.010 * uSwayStrength * hNorm * leafFlex;

    // 3. Fare itme etkileşimi
    vec2 diff = center.xy - uMouseWorld.xy;
    float dist = length(diff);
    float falloff = smoothstep(uMouseRadius, 0.0, dist);
    float repel = falloff * falloff * (3.0 - 2.0 * falloff) * uMouseForce * uMouseActive;
    vec2 pushDir = dist > 0.0005 ? (diff / dist) : vec2(0.0, 1.0);
    center.xy += pushDir * (repel * 0.12);
    center.z += repel * 0.10;

    // 4. 3B lif yönünü ekran (clip) düzlemine izdüşürüp dörtgeni genişlet (her açıdan keskin 3B çizgi!)
    float lenWorld = uStrokeLength * 0.0155 * aSizeKind.x * (0.72 + 0.58 * aRandom.y) * mix(0.28, 1.0, ease) * (1.0 + uAudioMid * 0.18);
    // Kâğıt (kind=0) ve saten kurdele (kind=3) biraz daha tok lifli -> tam opak yüzey dokusu!
    float kindThick = (kind < 0.5) ? 1.48 : ((kind > 2.5) ? 1.38 : 1.0);
    float thickWorld = 0.0029 * kindThick * (0.78 + 0.44 * aRandom.w);

    vec4 clipC = uMVP * vec4(center, 1.0);
    vec4 clipTip = uMVP * vec4(center + normalize(aTangent) * lenWorld, 1.0);

    vec2 ndcC = clipC.xy / max(clipC.w, 0.001);
    vec2 ndcTip = clipTip.xy / max(clipTip.w, 0.001);
    vec2 aspectFix = vec2(uResolution.x / max(uResolution.y, 1.0), 1.0);
    vec2 screenVec = (ndcTip - ndcC) * aspectFix;
    float sLen = length(screenVec);
    vec2 sDir = sLen > 0.0002 ? (screenVec / sLen) : vec2(0.707, 0.707);
    vec2 sPerp = vec2(-sDir.y, sDir.x);

    // Perspektif tutarlı ekran kalınlığı ve minimum görünür çizgi boyu
    float minLenNdc = (lenWorld * 1.45) / max(clipC.w, 0.35);
    float finalLenNdc = max(sLen, minLenNdc * 0.45);
    float finalThickNdc = (thickWorld * 2.55) / max(clipC.w, 0.35);

    vec2 deltaNdc = (sDir * (aLocal.x * finalLenNdc) + sPerp * (aLocal.y * finalThickNdc)) / aspectFix;
    gl_Position = vec4((ndcC + deltaNdc) * clipC.w, clipC.z, clipC.w);

    // Katmana göre ince resimsel tonlama (kurdele saten parlaklığı, çiçek canlılığı)
    float shadeVar = 0.86 + 0.28 * aRandom.z;
    vColor = aColor * shadeVar * uBrightness * (1.0 + introGlow + repel * 0.35 + uAudioTreble * 0.30);
    vAlpha = clamp(introAlpha, 0.0, 1.0);
    vLocal = aLocal;
    vKind = kind;
}
