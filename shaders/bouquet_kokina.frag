#version 330 core

in vec2 vLocal;
in vec3 vColor;
in float vAlpha;
in float vKind;

out vec4 fragColor;

void main() {
    if (vAlpha <= 0.04) {
        discard;
    }

    // İki ucu sivrilen keskin 3B Kokina fırça/lif çizgisi (hardware DEPTH_TEST için temiz kenar kesimi)
    float along = smoothstep(1.0, 0.08, abs(vLocal.x));
    float taperWidth = mix(0.28, 1.0, along);
    float across = smoothstep(taperWidth, taperWidth * 0.12, abs(vLocal.y));
    float shape = along * across;

    if (shape < 0.22) {
        discard;
    }

    // Saten kurdele (vKind > 2.5) ve çiçek liflerinde hafif ipeksi parlama
    float sheen = exp(-vLocal.y * vLocal.y * 9.0) * ((vKind > 2.5) ? 0.24 : 0.10);
    vec3 col = vColor * (0.94 + 0.14 * shape) + vec3(sheen) * vColor;

    fragColor = vec4(col, clamp(shape * vAlpha, 0.0, 1.0));
}
