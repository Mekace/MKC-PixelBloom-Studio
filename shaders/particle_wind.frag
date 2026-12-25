#version 330 core

in vec3 vColor;
in float vAlpha;
in float vSpark;

out vec4 fragColor;

void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) {
        discard;
    }

    // Keskin parlak çekirdek + kadifemsi ışık halesi
    float core = exp(-r2 * 7.2);
    float halo = exp(-r2 * 2.4) * (1.0 - r2) * 0.32;
    float intensity = core + halo;

    // İnce sıcak çekirdek parıltısı
    vec3 col = vColor * intensity + vec3(0.10) * vColor * exp(-r2 * 16.0) * vSpark;
    float alpha = clamp(intensity * vAlpha, 0.0, 1.0);

    fragColor = vec4(col, alpha);
}
