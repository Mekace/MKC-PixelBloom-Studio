#version 330 core

in float vAlpha;
in float vColorMix;

uniform vec3 uPollenColorA;
uniform vec3 uPollenColorB;
uniform float uBrightness;

out vec4 fragColor;

void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) {
        discard;
    }

    // Crisp luminous core + soft glowing halo (just like floating sapphire firefly dots)
    float core = exp(-r2 * 6.5);
    float halo = pow(max(1.0 - r2, 0.0), 2.4) * 0.48;
    float intensity = (core + halo) * vAlpha;

    vec3 col = mix(uPollenColorA, uPollenColorB, vColorMix) * uBrightness * 1.45;
    fragColor = vec4(col * intensity, intensity);
}
