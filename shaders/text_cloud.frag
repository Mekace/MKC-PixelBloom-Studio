#version 330 core

uniform sampler2D uImageTex;
uniform sampler2D uFontAtlas;
uniform float uBrightness;
uniform float uUnderlay;

in vec2 vAtlasUv;
in vec2 vPixelUv;
in float vEase;
in float vGlowBoost;

out vec4 fragColor;

void main() {
    if (vEase <= 0.01) {
        discard;
    }

    // Her harf pikseli doğrudan görseldeki gerçek piksel rengini ve maskesini örnekler!
    vec4 img = texture(uImageTex, clamp(vPixelUv, 0.001, 0.999));
    if (img.a < 0.05) {
        discard;
    }

    float glyph = texture(uFontAtlas, vAtlasUv).r;
    float crispGlyph = smoothstep(0.12, 0.65, glyph);

    // Arka siluet desteği (uUnderlay > 0 ise görselin şekli harf aralarında da yumuşakça okunur)
    float maskWeight = max(crispGlyph, uUnderlay * 0.55);
    if (maskWeight < 0.015) {
        discard;
    }

    // Doygun ve okunaklı renkler: parlak taç yapraklar canlı, koyu yapraklar anlaşılır
    float lum = dot(img.rgb, vec3(0.299, 0.587, 0.114));
    vec3 lifted = mix(img.rgb, pow(max(img.rgb, vec3(0.0)), vec3(0.84)), 0.45);
    float glyphBoost = mix(uUnderlay * 0.48, 1.18 + 0.30 * lum, crispGlyph);

    vec3 col = lifted * uBrightness * glyphBoost * vGlowBoost;
    float alpha = clamp(maskWeight * img.a * vEase, 0.0, 1.0);

    fragColor = vec4(col, alpha);
}
