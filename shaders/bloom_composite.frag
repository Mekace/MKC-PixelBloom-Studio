#version 330 core

uniform sampler2D uSceneTex;
uniform sampler2D uBloomTex;
uniform float uBloomIntensity;
uniform float uExposure;

in vec2 vUv;
out vec4 fragColor;

// ACES Filmic ton haritalama — canlı parlak renkleri doygun korur
vec3 acesFilm(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 scene = texture(uSceneTex, vUv).rgb;
    vec3 bloom = texture(uBloomTex, vUv).rgb;

    vec3 hdr = scene + bloom * uBloomIntensity;
    hdr *= uExposure;

    // Saf siyah arka planı koru (#000000)
    vec3 mapped = acesFilm(hdr);
    // Hafif kontrast/canlılık düzenlemesi (sRGB uyumlu parlak son çıkış)
    mapped = pow(mapped, vec3(1.0 / 1.12));

    fragColor = vec4(mapped, 1.0);
}
