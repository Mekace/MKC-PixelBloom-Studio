#version 330 core

in vec3 vColor;
in float vAlpha;
in float vSpark;
in float vArch;

out vec4 fragColor;

void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) {
        discard;
    }

    float core = exp(-r2 * 7.0);
    float halo = exp(-r2 * 2.3) * (1.0 - r2) * (0.32 + 0.16 * vArch);
    float intensity = core + halo;

    vec3 col = vColor * intensity + vec3(0.12) * vColor * exp(-r2 * 16.0) * (vSpark + vArch * 0.4);
    float alpha = clamp(intensity * vAlpha, 0.0, 1.0);

    fragColor = vec4(col, alpha);
}
