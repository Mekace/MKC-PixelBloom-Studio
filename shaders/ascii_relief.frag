#version 330 core

in vec2 vUV;
in float vReveal;
in float vDepth;

uniform sampler2D uImageTex;
uniform sampler2D uDepthTex;
uniform int uUsePalette;
uniform int uBreathMode;
uniform float uTime;
uniform float uBloomSpeed;
uniform vec3 uPetalDark;
uniform vec3 uPetalMid;
uniform vec3 uPetalBright;
uniform float uDepthScale;
uniform float uAudioBass;
uniform float uAudioMid;

out vec4 fragColor;

void main() {
    vec4 tex = texture(uImageTex, vUV);
    float alpha = tex.a * vReveal;
    if (alpha < 0.08) {
        discard;
    }

    // Sobel 3D normal estimation from depth map for crisp sculptural ASCII shading
    vec2 px = 1.0 / max(vec2(textureSize(uDepthTex, 0)), vec2(1.0));
    float stepMul = 2.0;
    float dL = texture(uDepthTex, vUV + vec2(-px.x * stepMul, 0.0)).r;
    float dR = texture(uDepthTex, vUV + vec2( px.x * stepMul, 0.0)).r;
    float dD = texture(uDepthTex, vUV + vec2(0.0, -px.y * stepMul)).r;
    float dU = texture(uDepthTex, vUV + vec2(0.0,  px.y * stepMul)).r;

    float relief = 1.8 + uDepthScale * 3.2;
    vec3 N = normalize(vec3((dL - dR) * relief, (dD - dU) * relief, 1.0));
    vec3 L1 = normalize(vec3(0.45, 0.60, 0.82));
    vec3 L2 = normalize(vec3(-0.60, -0.25, 0.72));
    vec3 V = vec3(0.0, 0.0, 1.0);

    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    float rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 1.8);
    float edgeMag = clamp(length(vec2(dR - dL, dU - dD)) * 3.5, 0.0, 1.0);

    float imgLum = dot(tex.rgb, vec3(0.299, 0.587, 0.114));
    float shade = imgLum * (0.45 + ndl1 * 0.65 + ndl2 * 0.22) + rim * 0.34 + edgeMag * 0.24;
    shade += (uAudioBass * 0.14 + uAudioMid * 0.10) * imgLum;
    float lum = clamp(shade * alpha, 0.0, 1.0);

    if (uBreathMode == 1) {
        // Video #1 (ascii.verse): Dual-Light Chromatic Breathing + 12fps film-grain ASCII tone
        float phase = uTime * (0.55 + uBloomSpeed * 0.35);
        float lp = 1.0 + (0.28 + uAudioMid * 0.15) * sin(phase);
        float lb = 1.0 + (0.28 + uAudioBass * 0.15) * sin(phase + 3.14159);

        // Extract warm/pink vs cool/blue regions naturally, plus subtle split studio gel
        float warmMask = clamp((tex.r - tex.b) * 2.4 + (1.0 - vUV.x) * 0.45, 0.0, 1.0);
        float coolMask = clamp((tex.b - tex.r) * 2.4 + vUV.x * 0.45, 0.0, 1.0);

        vec3 base = tex.rgb;
        // Inject delicate pink/sapphire studio breath if photo is near-monochrome
        vec3 warmGel = vec3(1.00, 0.32, 0.56);
        vec3 coolGel = vec3(0.24, 0.56, 1.00);
        float sat = max(max(base.r, base.g), base.b) - min(min(base.r, base.g), base.b);
        vec3 tinted = mix(
            mix(coolGel, warmGel, smoothstep(0.25, 0.75, 1.0 - vUV.x)) * (0.35 + imgLum * 0.95),
            base,
            smoothstep(0.08, 0.38, sat)
        );

        vec3 breathed = tinted * (1.0 + (lp - 1.0) * warmMask + (lb - 1.0) * coolMask);
        if (uUsePalette == 1) {
            float bLum = clamp(dot(breathed, vec3(0.299, 0.587, 0.114)) * 1.15, 0.0, 1.0);
            breathed = (bLum < 0.55)
                ? mix(uPetalDark, uPetalMid, bLum / 0.55)
                : mix(uPetalMid, uPetalBright, (bLum - 0.55) / 0.45);
            breathed *= (1.0 + (lp - 1.0) * (1.0 - vUV.x) * 0.45 + (lb - 1.0) * vUV.x * 0.45);
        }

        // 12fps subtle film-grain luminance micro-flicker
        float frameStep = floor(uTime * 12.0);
        float grain = fract(sin(dot(floor(vUV * 260.0) + frameStep * 0.17, vec2(12.9898, 78.233))) * 43758.5453);
        float bLumFinal = clamp(pow(imgLum * (0.85 + 0.35 * (lp * warmMask + lb * coolMask)), 0.92) + (grain - 0.5) * 0.08 + edgeMag * 0.14, 0.04, 1.0) * alpha;
        fragColor = vec4(max(breathed, vec3(0.0)) * (0.52 + 0.85 * bLumFinal), bLumFinal);
        return;
    }

    vec3 col;
    if (uUsePalette == 1) {
        // Palette-remapped monochrome/duotone artistic ASCII (e.g. Midnight Blue, Burnt Orange, Matrix)
        float t = clamp(lum * 1.08, 0.0, 1.0);
        if (t < 0.55) {
            col = mix(uPetalDark, uPetalMid, t / 0.55);
        } else {
            col = mix(uPetalMid, uPetalBright, (t - 0.55) / 0.45);
        }
    } else {
        // Vivid original image colors boosted slightly for crisp glowing ASCII on pure black
        float avg = (tex.rgb.r + tex.rgb.g + tex.rgb.b) / 3.0;
        vec3 vivid = mix(vec3(avg), tex.rgb, 1.28);
        col = max(vivid, vec3(0.0)) * (0.55 + ndl1 * 0.55 + rim * 0.38);
    }

    fragColor = vec4(col * (0.42 + 0.90 * lum), lum);
}
