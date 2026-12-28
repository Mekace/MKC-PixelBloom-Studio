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

    // Keskin, okunaklı yıldız çekirdeği + geçiş sırasında büyüyen yumuşak hale
    float core = exp(-r2 * 10.5);
    float halo = exp(-r2 * 2.8) * (1.0 - r2) * (0.16 + 0.28 * vArch);
    float intensity = core + halo;

    vec3 col = vColor * intensity + vec3(0.08) * vColor * exp(-r2 * 18.0) * (vSpark * 0.6 + vArch * 0.55);
    float alpha = clamp(intensity * vAlpha, 0.0, 1.0);
    fragColor = vec4(col, alpha);
}
