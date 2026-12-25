#version 330 core

in vec3 vWorldPos;
in vec3 vWorldNormal;
in float vPartType;
in float vUCoord;
in float vVCoord;
in float vRingT;
in float vSeed;
in float vGrowthMask;

uniform vec3 uPetalDark;
uniform vec3 uPetalMid;
uniform vec3 uPetalBright;
uniform vec3 uStemDark;
uniform vec3 uStemBright;
uniform float uTime;
uniform float uAudioBass;
uniform float uAudioMid;

out vec4 fragColor;

void main() {
    if (vGrowthMask <= 0.0) {
        discard;
    }

    // Double-sided surface normal for clean inner/outer petal sculpting
    vec3 N = normalize(vWorldNormal);
    if (!gl_FrontFacing) {
        N = -N;
    }

    vec3 V = normalize(vec3(0.0, 0.0, 2.8) - vWorldPos);
    // Dramatic directional key light + cool side rim creates deep sculptural ASCII shadows
    vec3 L1 = normalize(vec3(0.58, 0.52, 0.63));
    vec3 L2 = normalize(vec3(-0.72, -0.25, 0.42));

    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    float fresnel = pow(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 2.6);

    // Atmospheric 3D depth separation: front hero pops crisply, background blooms recede gently
    float depthFade = clamp(1.0 - max(-vWorldPos.z - 0.10, 0.0) * 0.26, 0.36, 1.0);

    vec3 baseCol;
    float lum;

    if (vPartType < 1.5) {
        // --- STEM & LEAVES (Botanical Deep Emerald / Forest Teal) ---
        float isLeaf = step(0.5, vPartType);
        float vein = exp(-vVCoord * vVCoord * 22.0) * isLeaf * 0.18;
        float edge = smoothstep(0.74, 0.99, abs(vVCoord)) * isLeaf * 0.22;
        float shade = 0.14 + ndl1 * 0.50 + ndl2 * 0.16 + fresnel * 0.28 + vein + edge;
        shade *= depthFade;

        baseCol = mix(uStemDark, uStemBright, clamp(shade * 0.95, 0.0, 1.0));
        lum = clamp(shade * (isLeaf > 0.5 ? 0.68 : 0.56), 0.05, 0.78);
    } else if (vPartType < 2.5) {
        // --- SCULPTURAL 6-TIER DAHLIA PETALS ---
        // Deep shadowed base crevice separates every single overlapping petal layer clearly!
        float baseAO = smoothstep(0.04, 0.68, vUCoord);
        float tipHighlight = smoothstep(0.66, 1.0, vUCoord) * 0.24;
        float midrib = exp(-vVCoord * vVCoord * 20.0) * 0.14 * smoothstep(0.14, 0.85, vUCoord);
        float edgeRim = smoothstep(0.78, 0.99, abs(vVCoord)) * 0.30;

        // Concentric depth shading: inner heart petals sit deeper in shadow, outer tips glow bright
        float ringAO = mix(1.05, 0.64, vRingT);

        float diffuse = (0.09 + ndl1 * 0.68 + ndl2 * 0.18) * (0.20 + 0.80 * baseAO);
        float lit = diffuse + fresnel * 0.38 + tipHighlight + midrib + edgeRim;
        lit *= ringAO * depthFade;

        // Audio-reactive shimmer along petal tips
        float audioBoost = uAudioBass * 0.15 + uAudioMid * 0.12;
        lit += audioBoost * smoothstep(0.35, 1.0, vUCoord);

        // Saturated 3-stop gradient (keeps deep midnight royal blue without washing to white!)
        float tCol = clamp(lit * 0.92, 0.0, 1.0);
        if (tCol < 0.68) {
            baseCol = mix(uPetalDark, uPetalMid, tCol / 0.68);
        } else {
            baseCol = mix(uPetalMid, uPetalBright, (tCol - 0.68) / 0.32);
        }

        // Subtle organic per-flower richness variation
        baseCol *= (0.94 + 0.10 * sin(vSeed * 12.56 + vRingT * 2.2));
        lum = clamp(lit * 0.82, 0.06, 0.96);
    } else {
        // --- LUMINOUS FLOWER HEART / STAMEN CORE ---
        float glow = (0.34 + ndl1 * 0.42 + fresnel * 0.32 + uAudioMid * 0.20) * depthFade;
        baseCol = mix(uPetalMid, uPetalBright, clamp(glow * 0.85, 0.0, 1.0));
        lum = clamp(glow * 0.85, 0.12, 0.92);
    }

    // Preserve vivid color saturation in RGB while storing ASCII density luminance in A
    fragColor = vec4(baseCol * (0.36 + 0.88 * lum), lum);
}
