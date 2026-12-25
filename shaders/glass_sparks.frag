#version 330 core

in vec3 vColor;
in float vAlpha;
in float vTwinkle;

out vec4 fragColor;

void main() {
    if (vAlpha <= 0.01) {
        discard;
    }

    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) {
        discard;
    }

    vec2 ap = abs(p);
    // İnce 4 köşeli kristal parıltı + sıcak nokta çekirdek
    float star = exp(-ap.y * 14.0) * exp(-ap.x * 3.0) + exp(-ap.x * 14.0) * exp(-ap.y * 3.0);
    float core = exp(-r2 * 16.0);
    float shape = core * 0.95 + star * (0.40 + 0.45 * vTwinkle);
    if (shape < 0.02) {
        discard;
    }

    fragColor = vec4(vColor * shape, clamp(shape * vAlpha, 0.0, 1.0));
}
