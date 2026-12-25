#version 330 core

in vec2 vLocal;
in vec3 vColor;
in float vAlpha;
in float vPhase;

out vec4 fragColor;

void main() {
    if (vAlpha <= 0.005) {
        discard;
    }

    // Keskin, ipeksi anamorfik ışık iplikçiği profili
    float along = pow(max(0.0, 1.0 - abs(vLocal.x)), 1.8);
    float across = exp(-vLocal.y * vLocal.y * 9.5);
    float shimmer = 0.80 + 0.25 * sin(vLocal.x * 5.0 - vPhase);

    float intensity = along * across * shimmer;
    if (intensity < 0.01) {
        discard;
    }

    float core = exp(-vLocal.y * vLocal.y * 22.0) * pow(max(0.0, 1.0 - abs(vLocal.x)), 2.5);
    vec3 col = vColor * intensity + mix(vColor, vec3(1.0, 0.94, 0.88), 0.25) * core * 0.28;

    fragColor = vec4(col, clamp(intensity * vAlpha, 0.0, 1.0));
}
