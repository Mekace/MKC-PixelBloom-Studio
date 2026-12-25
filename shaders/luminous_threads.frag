#version 330 core

in vec3 vColor;
in vec3 vNormal;
in vec3 vWorldPos;
in float vOrder;
in float vCross;
in float vAO;
in float vKind;
in float vGlow;

uniform float uIntro;
uniform float uAudioMid;

out vec4 fragColor;

void main() {
    if (vKind < 0.5) {
        // --- SOLID VELVETY 3D PEONIES & STEMS (08_threads_hero.jpg!) ---
        float revealEdge = uIntro * 1.24 - 0.04;
        float delta = revealEdge - vOrder;
        if (delta < 0.0) {
            discard;
        }

        float nLen = length(vNormal);
        vec3 N = (nLen > 1e-5) ? (vNormal / nLen) : vec3(0.0, 1.0, 0.0);
        if (!gl_FrontFacing) {
            N = -N;
        }

        vec3 V = normalize(vec3(0.0, 0.0, 2.8) - vWorldPos);
        vec3 L1 = normalize(vec3(-0.42, 0.68, 0.60));
        vec3 L2 = normalize(vec3(0.60, -0.15, 0.62));

        float wrap1 = clamp((dot(N, L1) + 0.34) / 1.34, 0.0, 1.0);
        float ndl1 = max(dot(N, L1), 0.0);
        float ndl2 = max(dot(N, L2), 0.0);
        vec3 H = normalize(L1 + V);
        float spec = pow(max(dot(N, H), 0.0), 18.0) * 0.32;
        // Translucent pearlescent backlit petal rim (keeps deep velvety rose tones rich!)
        float rim = pow(max(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 0.0), 2.3) * 0.42;

        float ao = clamp(vAO, 0.16, 1.0);
        float shade = (0.18 + 0.62 * wrap1 + 0.20 * ndl1 + 0.14 * ndl2) * ao;
        vec3 rimCol = mix(vColor, vec3(1.00, 0.86, 0.92), 0.45) * rim * (0.40 + 0.60 * ao);
        vec3 col = vColor * shade + rimCol + vec3(1.0, 0.92, 0.95) * spec * 0.85 * ao;

        float edgeGlow = exp(-pow(delta / 0.045, 2.0)) * step(uIntro, 0.96);
        col += vec3(1.0, 0.86, 0.92) * edgeGlow * 0.85;
        col *= (1.0 + uAudioMid * 0.10);

        fragColor = vec4(max(col, vec3(0.0)), 1.0);
    } else {
        // --- TRANSLUCENT CURLING SILK LIGHT RIBBON (Additive HDR!) ---
        float growProg = clamp((uIntro - 0.18) / 0.78, 0.0, 1.0);
        float tipVis = smoothstep(vOrder - 0.08, vOrder + 0.04, growProg * 1.06);
        if (tipVis <= 0.01) {
            discard;
        }

        // Razor-crisp bright silk filament core + soft milky-pink halo across the ribbon width
        float c2 = vCross * vCross;
        float core = exp(-c2 * 11.0);
        float mist = exp(-c2 * 2.2) * 0.38;
        float intensity = (core + mist) * vGlow * tipVis * 0.58;
        vec3 col = mix(vColor, vec3(1.00, 0.95, 0.98), core * 0.55) * intensity;

        fragColor = vec4(max(col, vec3(0.0)), clamp(intensity, 0.0, 1.0));
    }
}
