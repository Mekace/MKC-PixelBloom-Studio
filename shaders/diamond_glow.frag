#version 330 core

uniform float uSparkle;

in vec3 vColor;
in float vAlpha;
in float vSparklePhase;
in float vWave;

out vec4 fragColor;

void main() {
    if (vAlpha <= 0.005) {
        discard;
    }

    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) {
        discard;
    }

    vec2 ap = abs(p);

    // 1. Keskin 4 köşeli elmas (karo) gövdesi
    float diamondDist = ap.x + ap.y;
    float diamondCore = smoothstep(0.42, 0.04, diamondDist);

    // 2. İnce ve parlak 4 köşeli yıldız ışınları (+ eksenleri)
    float raySharp = mix(7.5, 15.0, clamp(uSparkle * 0.65, 0.0, 1.0));
    float rayH = exp(-ap.y * raySharp) * exp(-ap.x * 2.5);
    float rayV = exp(-ap.x * raySharp) * exp(-ap.y * 2.5);
    float starRays = (rayH + rayV) * (0.45 + 0.65 * uSparkle);

    // 3. Merkez kristal parıltısı ve yumuşak hale
    float pinpoint = exp(-r2 * 18.0);
    float softHalo = exp(-r2 * 3.8) * (1.0 - r2) * 0.34;

    float shape = diamondCore * 0.72 + starRays * 0.62 + pinpoint * 0.90 + softHalo;
    if (shape < 0.015) {
        discard;
    }

    // Parlama zirvelerinde hafif beyaz kristal çekirdek yansıması (renk doygunluğunu korur)
    vec3 highlight = mix(vColor, vec3(1.0, 0.94, 0.97), clamp(pinpoint * (0.16 + 0.30 * vSparklePhase), 0.0, 0.52));
    vec3 finalCol = highlight * shape * (0.82 + 0.32 * vWave);

    fragColor = vec4(finalCol, clamp(shape * vAlpha, 0.0, 1.0));
}
