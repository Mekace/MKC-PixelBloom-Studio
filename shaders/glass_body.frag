#version 330 core

uniform sampler2D uImageTex;
uniform sampler2D uDepthTex;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;

uniform float uEdgeGlow;
uniform float uGlassOpacity;
uniform float uSmokeIntensity;
uniform float uSmokeSpeed;
uniform float uCausticShimmer;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uMouseRadius;
uniform float uMouseForce;
uniform float uAudioBass;
uniform float uAudioMid;

in vec2 vImgUv;
in vec2 vWorldXY;
out vec4 fragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
}

float valueNoise(vec2 p) {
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
    float amp = 0.5;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 4; ++i) {
        v += amp * valueNoise(p);
        p = rot * p * 2.02 + vec2(13.7, 29.1);
        amp *= 0.5;
    }
    return v;
}

vec4 sampleBounded(vec2 uv) {
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return vec4(0.0);
    }
    return texture(uImageTex, uv);
}

void main() {
    vec2 uv = vImgUv;
    float t = uTime * uSmokeSpeed;

    // 5 Sinematik Intro maskesi
    vec4 centerSample = sampleBounded(uv);
    float lumC = dot(centerSample.rgb, vec3(0.299, 0.587, 0.114));
    float introMask = 1.0;
    float introCrest = 0.0;
    if (uIntro < 0.999) {
        vec2 cUv = clamp(uv, 0.0, 1.0);
        if (uIntroMode == 1) {
            float front = uIntro * 1.18;
            introMask = smoothstep(cUv.y - 0.18, cUv.y + 0.04, front);
            introCrest = exp(-abs(front - cUv.y) * 14.0) * 0.75;
        } else if (uIntroMode == 2) {
            float edgeD = abs(cUv.x - 0.5) * 2.0;
            introMask = smoothstep(1.0 - edgeD - 0.24, 1.0 - edgeD + 0.06, uIntro * 1.18);
        } else if (uIntroMode == 3) {
            float rad = length(cUv - 0.5) * 1.48;
            introMask = smoothstep(rad - 0.22, rad + 0.06, uIntro * 1.22);
            introCrest = exp(-abs(uIntro * 1.15 - rad) * 12.0) * 0.65;
        } else if (uIntroMode == 4) {
            float d = (1.0 - lumC) * 0.45 + (cUv.x * 0.4 + cUv.y * 0.6) * 0.28;
            introMask = smoothstep(d, d + 0.24, uIntro);
        } else {
            introMask = smoothstep(0.0, 0.72, uIntro);
        }
    }

    if (introMask <= 0.005) {
        discard;
    }

    // Fare duman dalgası bükmesi
    vec2 mDiff = vWorldXY - uMouseWorld.xy;
    float mDist = length(mDiff);
    float mPush = smoothstep(uMouseRadius * 1.4, 0.0, mDist) * uMouseForce * uMouseActive;
    vec2 mWarp = mDist > 0.0005 ? normalize(mDiff) * (mPush * 0.045) : vec2(0.0);

    // 1. Dışarı doğru kıvrılan ipek duman (diamondart.dev glass lily stili!)
    vec3 smokeLayer = vec3(0.0);
    if (uSmokeIntensity > 0.005) {
        vec2 p = uv * 3.2;
        vec2 q = vec2(
            fbm(p + vec2(0.0, -t * 0.28)),
            fbm(p + vec2(5.2, 1.3) + vec2(t * 0.20, -t * 0.22))
        );
        float ribbon1 = fbm(p + 2.4 * q + vec2(-t * 0.20, -t * 0.30));
        float ribbon2 = fbm(p * 1.6 - 1.8 * q + vec2(t * 0.16, -t * 0.24));

        // İnce ipek duman şeritleri (kenarları keskin parlayan tül şeritleri)
        float wisp = smoothstep(0.36, 0.78, ribbon1) * 0.75 + pow(max(0.0, 1.0 - abs(ribbon2 - 0.54) * 5.2), 2.0) * 0.65;

        // Görsel siluetinin çevresinden renk topla (dışarı taşan parlak aura!)
        vec2 smokeUv1 = uv + (q - 0.5) * 0.16 - vec2(0.0, 0.04) - mWarp;
        vec2 smokeUv2 = uv + (q - 0.5) * 0.26 - vec2(0.0, 0.07) - mWarp * 1.3;
        vec4 s1 = sampleBounded(smokeUv1);
        vec4 s2 = sampleBounded(smokeUv2);
        vec3 sColor = (s1.rgb * s1.a + s2.rgb * s2.a * 0.85) / max(s1.a + s2.a * 0.85, 0.001);
        float sHalo = max(s1.a * 0.85, s2.a * 0.65);

        // Dış çerçeve kenarlarında yumuşak sönümleme
        float borderFade = smoothstep(-0.18, -0.02, uv.x) * smoothstep(1.18, 1.02, uv.x)
                         * smoothstep(-0.18, -0.02, uv.y) * smoothstep(1.18, 1.02, uv.y);

        smokeLayer = pow(max(sColor, vec3(0.0)), vec3(0.95)) * sHalo * wisp * borderFade
                   * uSmokeIntensity * 0.55 * (1.0 + uAudioBass * 0.55);
    }

    // 2. Yarı saydam kristal cam gövde + Sobel parlayan neon kenar/damarlar
    vec3 glassLayer = vec3(0.0);
    if (centerSample.a > 0.02) {
        vec2 texel = 1.5 / vec2(textureSize(uImageTex, 0));

        // 3x3 Sobel kenar ve taç yaprak damar tespiti
        vec3 tl = sampleBounded(uv + vec2(-texel.x,  texel.y)).rgb;
        vec3 tc = sampleBounded(uv + vec2(     0.0,  texel.y)).rgb;
        vec3 tr = sampleBounded(uv + vec2( texel.x,  texel.y)).rgb;
        vec3 ml = sampleBounded(uv + vec2(-texel.x,      0.0)).rgb;
        vec3 mr = sampleBounded(uv + vec2( texel.x,      0.0)).rgb;
        vec3 bl = sampleBounded(uv + vec2(-texel.x, -texel.y)).rgb;
        vec3 bc = sampleBounded(uv + vec2(     0.0, -texel.y)).rgb;
        vec3 br = sampleBounded(uv + vec2( texel.x, -texel.y)).rgb;

        vec3 gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
        vec3 gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
        float colorEdge = length(gx) + length(gy);

        // Dış siluet kenarı (maske gradyanı -> keskin cam kenar çerçevesi!)
        float al = sampleBounded(uv + vec2(-texel.x * 1.4, 0.0)).a;
        float ar = sampleBounded(uv + vec2( texel.x * 1.4, 0.0)).a;
        float at = sampleBounded(uv + vec2(0.0,  texel.y * 1.4)).a;
        float ab = sampleBounded(uv + vec2(0.0, -texel.y * 1.4)).a;
        float rimEdge = length(vec2(ar - al, at - ab));

        float combinedEdge = clamp(colorEdge * 0.65 + rimEdge * 1.35, 0.0, 2.2);

        // Cam içi kostik ışık dalgalanması (caustic shimmer)
        float caustic = 0.5 + 0.5 * sin(uv.x * 16.0 + uv.y * 12.0 - t * 2.4 + fbm(uv * 5.0 + t * 0.4) * 5.0);
        caustic = pow(caustic, 3.0) * uCausticShimmer;

        // Yarı saydam cam gövde rengi (koyu çekirdek + parlak kenarlar)
        vec3 bodyColor = pow(max(centerSample.rgb, vec3(0.0)), vec3(1.15)) * (0.28 + 0.72 * uGlassOpacity) * (0.65 + 0.45 * caustic);

        // Parlayan kristal kenar ve damar ışığı (hafif sıcak kristal beyazı karışımı)
        vec3 edgeTint = mix(centerSample.rgb * 1.35, vec3(1.0, 0.88, 0.94), 0.36);
        vec3 rimGlow = edgeTint * pow(combinedEdge, 1.15) * uEdgeGlow * (0.85 + 0.40 * caustic + mPush * 0.8 + uAudioMid * 0.45);

        glassLayer = (bodyColor + rimGlow + centerSample.rgb * introCrest) * centerSample.a;
    }

    vec3 totalCol = (smokeLayer + glassLayer) * introMask;
    float totalAlpha = clamp(max(length(smokeLayer), centerSample.a) * introMask, 0.0, 1.0);
    if (length(totalCol) < 0.004) {
        discard;
    }

    fragColor = vec4(totalCol, totalAlpha);
}
