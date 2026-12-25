#version 330 core

in float vHeat;
in float vAlpha;

out vec4 fragColor;

void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0 || vAlpha < 0.01) {
        discard;
    }

    float core = exp(-r2 * 7.0);
    float halo = pow(max(1.0 - r2, 0.0), 2.2) * 0.55;
    vec3 col = mix(vec3(1.0, 0.28, 0.03), vec3(1.0, 0.92, 0.55), vHeat);
    float intensity = (core + halo) * vAlpha * 1.65;
    fragColor = vec4(col * intensity, intensity);
}
