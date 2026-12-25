#version 330 core

in vec3 vColor;
in vec3 vNormal;
in vec3 vWorldPos;
in float vAlpha;
in float vKind;
in float vGlow;

uniform float uBrightness;

out vec4 fragColor;

void main() {
    if (vAlpha < 0.015) {
        discard;
    }

    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) {
        discard;
    }

    if (vKind < 0.5) {
        // Sculpted translucent glowing flower surface (depth-tested)
        float disc = smoothstep(1.0, 0.22, r2);
        float nLen = length(vNormal);
        vec3 N = (nLen > 1e-5) ? (vNormal / nLen) : vec3(0.0, 1.0, 0.0);
        vec3 L1 = normalize(vec3(0.42, 0.65, 0.72));
        vec3 V = normalize(vec3(0.0, 0.0, 2.8) - vWorldPos);
        float tone = clamp(abs(dot(N, L1)), 0.0, 1.0);
        float spec = pow(tone, 20.0) * 0.42;
        float rim = pow(max(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 0.0), 2.2) * 0.36;
        float shade = 0.40 + 0.74 * tone + spec + rim;
        vec3 col = vColor * shade * uBrightness;
        fragColor = vec4(col * disc * vAlpha, disc * vAlpha);
    } else if (vKind < 1.5) {
        // Silky luminous light-thread filament dot (additive HDR!)
        float soft = exp(-r2 * 3.4);
        vec3 col = vColor * vGlow * uBrightness * 1.15 * vAlpha * soft;
        fragColor = vec4(col, soft * vAlpha);
    } else {
        // Floating glowing light spark mote
        float core = exp(-r2 * 6.5) + pow(max(1.0 - r2, 0.0), 2.4) * 0.45;
        vec3 col = vColor * vGlow * uBrightness * 1.35 * vAlpha * core;
        fragColor = vec4(col, core * vAlpha);
    }
}
