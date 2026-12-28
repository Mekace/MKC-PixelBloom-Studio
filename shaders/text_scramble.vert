#version 330 core

layout(location = 0) in vec2 aPos;      // dünya (x, y)
layout(location = 1) in vec2 aLocalUv;  // glif içi (0..1, 0..1)
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec4 aMeta;     // (targetGlyphIdx, orderLR, orderCenter, randSeed)
layout(location = 4) in float aIsCursor;

uniform mat4 uMVP;
uniform float uTime;
uniform float uDecodeProgress; // 0 -> 1 harflerin çözülüp kilitlenmesi
uniform float uFadeOut;        // 0 -> 1 sahne çıkışı
uniform int uDecodeDir;        // 0 = Soldan Sağa, 1 = Rastgele, 2 = Merkezden Dışa
uniform float uGlyphCount;
uniform float uScrambleStart;
uniform float uScrambleCount;
uniform float uAudioBass;

out vec2 vAtlasUv;
out vec2 vLocalUv;
out vec3 vColor;
out float vAlpha;
out float vLockFlash;
out float vIsCursor;
out float vScrambled;

float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

void main() {
    float targetIdx = aMeta.x;
    float orderLR = aMeta.y;
    float orderCenter = aMeta.z;
    float seed = aMeta.w;

    float orderVal = orderLR;
    if (uDecodeDir == 1) {
        orderVal = seed;
    } else if (uDecodeDir == 2) {
        orderVal = orderCenter;
    }

    // Her harfin çözülme penceresi
    float appearAt = orderVal * 0.56;
    float lockAt = appearAt + 0.34 + seed * 0.08;
    float exitAt = orderVal * 0.55;

    float glyphIdx = targetIdx;
    float alpha = 1.0;
    float lockFlash = 0.0;
    float scrambled = 0.0;
    vec2 jitter = vec2(0.0);

    if (aIsCursor > 0.5) {
        // Yanıp sönen terminal imleci
        float blink = step(0.45, fract(uTime * 1.9));
        alpha = blink * smoothstep(0.10, 0.30, uDecodeProgress) * (1.0 - smoothstep(0.65, 0.95, uFadeOut));
        glyphIdx = 0.0;
    } else if (uFadeOut > 0.001) {
        // Çıkışta tersine kısa bir kod çözülmesiyle kaybolma
        float outLocal = clamp((uFadeOut - exitAt) / 0.42, 0.0, 1.0);
        if (outLocal > 0.05 && outLocal < 0.95) {
            float tick = floor(uTime * 28.0 + seed * 53.0);
            float pick = floor(hash11(tick + seed * 19.7) * max(uScrambleCount, 1.0));
            glyphIdx = uScrambleStart + pick;
            scrambled = 1.0;
            jitter = vec2(hash11(tick * 3.1) - 0.5, hash11(tick * 7.3) - 0.5) * 0.007;
        }
        alpha = 1.0 - smoothstep(0.45, 1.0, outLocal);
    } else {
        // Giriş & çözülme (Scramble -> Lock)
        if (uDecodeProgress < appearAt) {
            alpha = 0.0;
        } else if (uDecodeProgress < lockAt) {
            float tick = floor(uTime * 26.0 + seed * 47.0);
            float pick = floor(hash11(tick + seed * 31.3) * max(uScrambleCount, 1.0));
            glyphIdx = uScrambleStart + pick;
            scrambled = 1.0;
            alpha = smoothstep(appearAt, appearAt + 0.07, uDecodeProgress) * 0.92;
            jitter = vec2(hash11(tick * 5.7) - 0.5, hash11(tick * 9.1) - 0.5) * 0.006;
        } else {
            glyphIdx = targetIdx;
            alpha = 1.0;
            float sinceLock = uDecodeProgress - lockAt;
            lockFlash = exp(-sinceLock * 14.0);
        }
    }

    vec3 worldPos = vec3(aPos + jitter, lockFlash * 0.04 + uAudioBass * 0.02);
    gl_Position = uMVP * vec4(worldPos, 1.0);

    float gCount = max(uGlyphCount, 1.0);
    float u0 = (glyphIdx + aLocalUv.x) / gCount;
    vAtlasUv = vec2(u0, aLocalUv.y);
    vLocalUv = aLocalUv;
    vColor = aColor;
    vAlpha = alpha;
    vLockFlash = lockFlash;
    vIsCursor = aIsCursor;
    vScrambled = scrambled;
}
