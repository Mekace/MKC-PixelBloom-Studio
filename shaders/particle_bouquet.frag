#version 330 core

in vec3 vColor;
in vec3 vNormal;
in vec3 vWorldPos;
in float vOrder;
in float vAO;
in float vPartType;
in float vSeed;

uniform float uIntro;
uniform float uTime;
uniform float uAudioMid;

out vec4 fragColor;

void main() {
    // Smooth bottom-to-top sparkling crystallization reveal during intro
    float revealEdge = uIntro * 1.18 - 0.05;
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
    // Warm top-left studio key light + soft cool rim light (exact diamondart.dev depth sculpting!)
    vec3 L1 = normalize(vec3(-0.46, 0.68, 0.56));
    vec3 L2 = normalize(vec3(0.62, 0.18, 0.52));

    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    // Soft velvet wrap lighting keeps petals rich and sculptural without harsh black cutoffs
    float wrap1 = clamp((dot(N, L1) + 0.38) / 1.38, 0.0, 1.0);
    vec3 H = normalize(L1 + V);
    float specPow = (vPartType < 0.5) ? 14.0 : (vPartType < 1.5 ? 26.0 : 22.0);
    float spec = pow(max(dot(N, H), 0.0), specPow) * (vPartType < 0.5 ? 0.22 : 0.42);
    float rim = pow(max(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 0.0), 2.4) * 0.32;

    // Deep velvet crevice ambient occlusion makes every curled rose petal & lily fold POP!
    float ao = clamp(vAO, 0.22, 1.0);
    float shade = (0.24 + 0.72 * wrap1 + 0.22 * ndl1 + 0.18 * ndl2) * ao + rim * ao;

    vec3 col = vColor * shade + vec3(0.98, 0.94, 0.96) * spec * ao;

    if (vPartType >= 3.5) {
        // Electric iridescent glowing Morpho butterfly wings (09_hamko_bfly.jpg!)
        float irid = 1.05 + 0.55 * pow(max(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 0.0), 1.5);
        col = vColor * (0.65 + 0.55 * wrap1) * irid + vec3(0.45, 0.82, 1.00) * rim * 0.85;
    }

    // Shimmering crystallization highlight right along the active intro growth edge
    float edgeGlow = exp(-pow(delta / 0.045, 2.0)) * step(uIntro, 0.98);
    col += vec3(1.0, 0.88, 0.78) * edgeGlow * 0.95;
    col *= (1.0 + uAudioMid * 0.12);

    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
