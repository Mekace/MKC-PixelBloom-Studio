#version 330 core

in vec3 vColor;
in vec3 vNormal;
in vec3 vWorldPos;
in float vAlpha;
in float vPartType;
in float vSparkle;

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

    float disc = smoothstep(1.0, 0.20, r2);
    float nLen = length(vNormal);
    vec3 N = (nLen > 1e-5) ? (vNormal / nLen) : vec3(0.0, 1.0, 0.0);
    vec3 L1 = normalize(vec3(0.48, 0.70, 0.68));
    vec3 L2 = normalize(vec3(-0.60, 0.25, 0.52));
    vec3 V = normalize(vec3(0.0, 0.0, 3.0) - vWorldPos);

    float tone = clamp(abs(dot(N, L1)), 0.0, 1.0);
    float fill = clamp(abs(dot(N, L2)), 0.0, 1.0) * 0.22;
    float spec = pow(tone, 26.0) * 0.52;
    float rim = pow(max(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 0.0), 2.3) * 0.28;

    float shade = 0.36 + 0.78 * tone + fill + spec + rim;
    vec3 col = vColor * shade * uBrightness;

    if (vPartType > 1.5 && vPartType < 2.5) {
        // Glistening crystal dewdrop highlight!
        float glint = exp(-dot(c - vec2(-0.28, 0.28), c - vec2(-0.28, 0.28)) * 9.0);
        col = mix(col * 1.15, vec3(1.55, 1.60, 1.70), clamp(glint + 0.35 * vSparkle, 0.0, 1.0));
    } else {
        col += vec3(0.24, 0.22, 0.26) * spec * 0.40;
        col *= (0.96 + 0.10 * vSparkle + uAudioMid * 0.12);
    }

    fragColor = vec4(col * disc * vAlpha, disc * vAlpha);
}
