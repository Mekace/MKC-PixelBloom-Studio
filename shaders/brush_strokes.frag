#version 330 core

in vec2 vLocal;
in vec3 vColor;
in float vAlpha;
in float vEdge;

out vec4 fragColor;

void main() {
    if (vAlpha <= 0.01) {
        discard;
    }

    // İki ucu sivrilen ince fırça / tüy / saçak çizgisi profili (kokina.js dokusu)
    float along = smoothstep(1.0, 0.08, abs(vLocal.x));
    float taperWidth = mix(0.32, 1.0, along);
    float across = smoothstep(taperWidth, taperWidth * 0.15, abs(vLocal.y));

    float shape = along * across;
    if (shape < 0.03) {
        discard;
    }

    // Lif ortasında hafif sıcak parlama (ipeksi kıl/fırça vurgusu)
    float sheen = exp(-vLocal.y * vLocal.y * 8.0) * (0.12 + 0.14 * vEdge);
    vec3 col = vColor * (0.92 + 0.18 * shape) + vColor * sheen;

    fragColor = vec4(col, clamp(shape * vAlpha * 0.88, 0.0, 1.0));
}
