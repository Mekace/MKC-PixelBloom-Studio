#version 330 core

in vec3 vColor;
in vec3 vNormal;
in vec3 vWorldPos;
in float vOrder;
in float vAO;
in float vPartType;

uniform float uIntro;
uniform float uAudioMid;

out vec4 fragColor;

void main() {
    // Phase 1 (uIntro 0.0..0.46): bottom-up crystallization reveal into closed tulip bouquet!
    float revealEdge = clamp(uIntro / 0.48, 0.0, 1.20) - 0.04;
    float delta = revealEdge - vOrder;
    if (delta < 0.0) {
        discard;
    }

    float nLen = length(vNormal);
    vec3 N = (nLen > 1e-5) ? (vNormal / nLen) : vec3(0.0, 1.0, 0.0);
    if (!gl_FrontFacing) {
        N = -N;
    }

    vec3 V = normalize(vec3(0.0, 0.0, 3.0) - vWorldPos);
    // Warm top-left golden sunlight matching the volumetric diagonal god-ray!
    vec3 L1 = normalize(vec3(-0.52, 0.66, 0.54));
    vec3 L2 = normalize(vec3(0.60, 0.16, 0.56));

    float wrap1 = clamp((dot(N, L1) + 0.36) / 1.36, 0.0, 1.0);
    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    vec3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0), vPartType > 0.5 ? 24.0 : 12.0) * (vPartType > 0.5 ? 0.38 : 0.18);
    float rim = pow(max(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 0.0), 2.5) * 0.28;

    float ao = clamp(vAO, 0.24, 1.0);
    float shade = (0.24 + 0.72 * wrap1 + 0.22 * ndl1 + 0.16 * ndl2) * ao + rim * ao;

    // Warm sunlit golden tint on key-lit facets
    vec3 sunTint = mix(vec3(0.96, 0.94, 0.98), vec3(1.06, 1.00, 0.92), wrap1);
    vec3 col = vColor * shade * sunTint + vec3(1.0, 0.95, 0.92) * spec * ao;

    float edgeGlow = exp(-pow(delta / 0.045, 2.0)) * step(uIntro, 0.52);
    col += vec3(1.0, 0.86, 0.72) * edgeGlow * 0.85;
    col *= (1.0 + uAudioMid * 0.10);

    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
