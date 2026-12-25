#version 330 core

in vec3 vColor;
in vec3 vNormal;
in vec3 vWorldPos;
in float vAlpha;
in float vSparkle;
in float vPartType;

uniform float uBrightness;
uniform float uAudioMid;

out vec4 fragColor;

void main() {
    if (vAlpha < 0.02) {
        discard;
    }

    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) {
        discard;
    }

    // Crisp velvety circular dot (matches diamondart.dev & hamko.dev point splat look)
    float disc = smoothstep(1.0, 0.22, r2);

    float nLen = length(vNormal);
    vec3 N = (nLen > 1e-5) ? (vNormal / nLen) : vec3(0.0, 1.0, 0.0);
    vec3 L1 = normalize(vec3(0.45, 0.68, 0.72));
    vec3 L2 = normalize(vec3(-0.58, 0.22, 0.54));
    vec3 V = normalize(vec3(0.0, 0.0, 3.0) - vWorldPos);

    // Exact double-sided specular shading (0.36 + 0.82*tone + 0.45*tone^28!)
    float tone = clamp(abs(dot(N, L1)), 0.0, 1.0);
    float fill = clamp(abs(dot(N, L2)), 0.0, 1.0) * 0.22;
    float spec = pow(tone, 24.0) * 0.48;
    float rim = pow(max(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 0.0), 2.5) * 0.26;

    float shade = 0.34 + 0.78 * tone + fill + spec + rim;

    // Subtle shimmer on petals, stardust & iridescent Morpho butterfly wings
    if (vPartType >= 3.5) {
        // Electric iridescent Morpho shimmer!
        float irid = 0.90 + 0.48 * pow(max(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 0.0), 1.4) + 0.24 * vSparkle;
        shade *= irid;
    } else if (vPartType > 2.5) {
        // Baby's breath / floating stardust sparkles
        shade *= (1.10 + 0.55 * vSparkle + uAudioMid * 0.35);
    } else {
        shade *= (0.94 + 0.14 * vSparkle + uAudioMid * 0.10);
    }

    vec3 col = vColor * shade * uBrightness;
    // Slight warm-white specular highlight glint
    col += vec3(0.28, 0.26, 0.30) * spec * (vPartType >= 3.5 ? 0.65 : 0.35);

    fragColor = vec4(col * disc * vAlpha, disc * vAlpha);
}
