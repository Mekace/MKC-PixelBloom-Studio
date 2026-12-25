#version 330 core

in vec2 vUv;

uniform sampler2D uGridTex;     // 2x2 supersampled 3D lit scene (rgb = color, a = ascii luminance)
uniform sampler2D uAsciiAtlas;  // 1D horizontal strip of density-sorted monospace ASCII glyphs
uniform float uCols;
uniform float uRows;
uniform int uGlyphCount;
uniform float uBrightness;
uniform float uTime;
uniform float uAudioMid;

out vec4 fragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

vec4 sampleCell(vec2 cellIdx) {
    vec2 cellCenter = (cellIdx + 0.5) / vec2(uCols, uRows);
    vec2 subStep = vec2(0.25) / vec2(uCols, uRows);
    vec4 s0 = texture(uGridTex, cellCenter + vec2(-subStep.x, -subStep.y));
    vec4 s1 = texture(uGridTex, cellCenter + vec2( subStep.x, -subStep.y));
    vec4 s2 = texture(uGridTex, cellCenter + vec2(-subStep.x,  subStep.y));
    vec4 s3 = texture(uGridTex, cellCenter + vec2( subStep.x,  subStep.y));
    return (s0 + s1 + s2 + s3) * 0.25;
}

void main() {
    vec2 gridPos = vUv * vec2(uCols, uRows);
    vec2 cellIdx = floor(gridPos);
    vec2 cellUV = fract(gridPos);

    vec4 cell = sampleCell(cellIdx);
    float lum = cell.a;

    if (lum < 0.032) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    // Subtle neighbor edge detection makes curved 3D petal contours pop crisply in ASCII
    float lL = sampleCell(cellIdx + vec2(-1.0,  0.0)).a;
    float lR = sampleCell(cellIdx + vec2( 1.0,  0.0)).a;
    float lD = sampleCell(cellIdx + vec2( 0.0, -1.0)).a;
    float lU = sampleCell(cellIdx + vec2( 0.0,  1.0)).a;
    float edgeDiff = clamp(abs(lum - lL) + abs(lum - lR) + abs(lum - lD) + abs(lum - lU), 0.0, 1.0);

    // Very subtle living terminal character micro-shimmer
    float cellNoise = hash21(cellIdx + floor(uTime * 4.0) * 0.07);
    float shimmer = (cellNoise - 0.5) * 0.045;

    // Balanced tonal curve: dark crevices use . : - /, mid petals use r c v j t x, bright rims hit = + * #
    float densityLum = clamp(pow(lum, 1.05) + edgeDiff * 0.16 + shimmer + uAudioMid * 0.05, 0.0, 1.0);

    int maxIdx = max(uGlyphCount - 1, 1);
    int glyphIdx = clamp(int(floor(densityLum * float(maxIdx - 1))) + 1, 1, maxIdx);

    // Sample crisp monospace glyph from 1D atlas strip (flip Y for OpenGL bottom-origin UVs)
    float uMin = float(glyphIdx) / float(uGlyphCount);
    float uMax = float(glyphIdx + 1) / float(uGlyphCount);
    float padU = 0.025 / float(uGlyphCount);
    float atlasU = mix(uMin + padU, uMax - padU, cellUV.x);
    float atlasV = 1.0 - cellUV.y;
    float glyphMask = texture(uAsciiAtlas, vec2(atlasU, atlasV)).r;

    // Razor-sharp terminal stroke profile
    glyphMask = smoothstep(0.18, 0.78, glyphMask);

    // Rich saturated phosphor color + crisp rim lift on petal contours
    vec3 col = cell.rgb * uBrightness * (0.90 + edgeDiff * 0.42);
    vec3 finalRgb = col * glyphMask;

    fragColor = vec4(finalRgb, 1.0);
}
