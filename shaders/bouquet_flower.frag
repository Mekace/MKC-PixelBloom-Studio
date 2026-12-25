#version 330 core

uniform sampler2D uImageTex;
uniform float uBrightness;
uniform float uAudioTreble;

in vec2 vImgUv;
in vec2 vLocalUv;
in float vShade;
in float vRadialSoft;
in float vIntroAlpha;
in float vIntroGlow;

out vec4 fragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
}

void main() {
    if (vIntroAlpha <= 0.02) {
        discard;
    }

    vec4 img = texture(uImageTex, clamp(vImgUv, 0.002, 0.998));

    // Tam kadrajlı çiçek fotoğraflarında dikdörtgen kenar yerine organik taç yaprak şeklinde yumuşak kesim
    float r = length(vLocalUv);
    float ang = atan(vLocalUv.y, vLocalUv.x);
    float petalEdge = 0.88 + 0.10 * sin(ang * 5.0 + 0.6) + 0.04 * cos(ang * 11.0);
    float radialMask = mix(1.0, smoothstep(petalEdge, petalEdge - 0.34, r), vRadialSoft);

    // İnce resimsel fırça/lif kenar dokusu (kraft kâğıt ve kurdeleyle görsel bütünlük sağlar)
    float grain = hash21(floor(vImgUv * 420.0));
    float fineStroke = 0.92 + 0.16 * sin((vLocalUv.x * 95.0 + vLocalUv.y * 65.0) + grain * 4.0);

    float alpha = img.a * radialMask * vIntroAlpha;
    if (alpha < 0.24) {
        discard;
    }

    // Yüklenen çiçeğin gerçek taç yaprak rengini, beneklerini ve polenlerini keskin koru
    vec3 richCol = pow(max(img.rgb, vec3(0.0)), vec3(1.04)) * fineStroke;
    vec3 finalCol = richCol * vShade * uBrightness * (1.0 + vIntroGlow + uAudioTreble * 0.25);

    fragColor = vec4(finalCol, clamp(alpha, 0.0, 1.0));
}
