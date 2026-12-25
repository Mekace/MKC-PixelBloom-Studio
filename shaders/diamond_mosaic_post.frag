#version 330 core

in vec2 vUv;

uniform sampler2D uSolidTex;     // Full-res solid 3D lit scene (rgb = lit color, a = coverage/mask)
uniform sampler2D uWordAtlas;    // Monospace strip of crisp micro-code characters ("bloom}lily{rose:tulip;petal*silk")
uniform vec2 uResolution;
uniform int uGlyphCount;
uniform int uRenderStyle;        // 0 = diamondart micro-code mosaic, 1 = hamko glittering velvet, 2 = silky fine weave
uniform float uTileSize;         // mosaic cell size in px (at 900px reference)
uniform float uGodRay;           // diagonal golden sunbeam intensity
uniform vec3 uPetalTint;         // tint color for floating mini pixel-petals
uniform float uFloatingPetals;   // 0..1 intensity of floating pixel-petals
uniform float uTime;
uniform float uIntro;
uniform float uBrightness;
uniform float uAudioMid;

out vec4 fragColor;

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Warm diagonal volumetric light shaft (exact diamondart.dev top-left god-ray atmosphere!)
vec3 computeGodRay(vec2 uv, float t) {
    if (uGodRay <= 0.001) return vec3(0.0);
    // Diagonal beams pouring from upper-left (-0.15, 1.15) toward lower-right
    vec2 p = uv - vec2(-0.12, 1.12);
    float dist = length(p);
    float ang = atan(p.y, p.x);
    float ray1 = pow(0.5 + 0.5 * sin(ang * 11.0 + 0.6 + sin(t * 0.25) * 0.25), 3.0);
    float ray2 = pow(0.5 + 0.5 * sin(ang * 19.0 - 1.1 - sin(t * 0.18) * 0.20), 4.0);
    float cone = smoothstep(-1.42, -0.78, ang) * smoothstep(-0.18, -0.68, ang);
    float falloff = exp(-dist * 1.45);
    float beam = (0.34 + 0.48 * ray1 + 0.28 * ray2) * cone * falloff;
    return vec3(1.00, 0.80, 0.54) * beam * 0.24 * uGodRay;
}

// Drifting mini pixel-petals & tiny diamond sparkles (exact 07_tulip_closed.jpg & 07_tulip_open.jpg!)
vec3 computeFloatingPetals(vec2 uv, float t, float tilePx) {
    if (uFloatingPetals <= 0.01) return vec3(0.0);
    vec2 grid = floor(uv * uResolution / max(tilePx, 2.0));
    vec2 cellCenter = (grid + 0.5) * max(tilePx, 2.0) / uResolution;
    vec3 acc = vec3(0.0);

    // 22 drifting pixel-petal clusters tumbling gently across the frame
    for (int i = 0; i < 22; ++i) {
        float fi = float(i);
        float sx = fract(hash21(vec2(fi, 1.7)));
        float sy0 = fract(hash21(vec2(fi, 3.1)));
        float spd = 0.025 + 0.035 * hash21(vec2(fi, 5.3));
        float py = fract(sy0 - t * spd);
        float px = fract(sx + sin(t * (0.45 + spd * 6.0) + fi * 2.1) * 0.045);

        vec2 d = (cellCenter - vec2(px, py)) * vec2(uResolution.x / uResolution.y, 1.0);
        float rot = t * (0.7 + spd * 8.0) + fi * 1.9;
        float ca = cos(rot), sa = sin(rot);
        vec2 rd = vec2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);

        // Tiny organic pixel-petal silhouette (oval/teardrop)
        float rad = 0.010 + 0.008 * hash21(vec2(fi, 7.9));
        float shape = length(vec2(rd.x * 1.45, rd.y * 0.95));
        if (shape < rad) {
            float shade = 0.55 + 0.45 * (1.0 - shape / rad) + 0.25 * (rd.y / max(rad, 0.001));
            float edgeFade = smoothstep(0.0, 0.10, py) * smoothstep(1.0, 0.88, py);
            acc += uPetalTint * shade * edgeFade * 0.92;
        }
    }

    // Subtle organic stardust sparkles (true irrational hash -> zero grid pattern!)
    float starR = hash21(grid * 1.37 + vec2(17.3, 91.7));
    if (starR > 0.9982) {
        float tw = pow(0.5 + 0.5 * sin(t * 2.4 + starR * 900.0), 3.0);
        acc += mix(vec3(1.0, 0.94, 0.88), uPetalTint, 0.4) * tw * 0.80;
    }

    return acc * uFloatingPetals * smoothstep(0.15, 0.75, uIntro);
}

void main() {
    float resScale = clamp(min(uResolution.x, uResolution.y) / 900.0, 0.55, 2.4);
    float tilePx = max(3.0, uTileSize * resScale);

    vec3 bgGlow = computeGodRay(vUv, uTime);
    vec3 petals = computeFloatingPetals(vUv, uTime, tilePx * 0.85);

    if (uRenderStyle == 0) {
        // =========================================================================
        // STYLE 0: DIAMONDART.DEV MICRO-CODE SOLID MOSAIC (06_bouquet & 07_tulip!)
        // 100% solid shaded 3D color blocks + microscopic code letters woven inside!
        // =========================================================================
        vec2 gridDims = uResolution / vec2(tilePx * 0.78, tilePx);
        vec2 cellIdx = floor(vUv * gridDims);
        vec2 cellUV = fract(vUv * gridDims);
        vec2 cellCenter = (cellIdx + 0.5) / gridDims;

        // 4-tap supersample inside the tile for crisp anti-aliased solid silhouettes
        vec2 stepUv = 0.25 / gridDims;
        vec4 s0 = texture(uSolidTex, cellCenter + vec2(-stepUv.x, -stepUv.y));
        vec4 s1 = texture(uSolidTex, cellCenter + vec2( stepUv.x, -stepUv.y));
        vec4 s2 = texture(uSolidTex, cellCenter + vec2(-stepUv.x,  stepUv.y));
        vec4 s3 = texture(uSolidTex, cellCenter + vec2( stepUv.x,  stepUv.y));
        vec4 cell = (s0 + s1 + s2 + s3) * 0.25;

        if (cell.a < 0.08) {
            fragColor = vec4(bgGlow + petals, 1.0);
            return;
        }

        // True unpremultiplied lit 3D color of the solid tile
        vec3 baseCol = cell.rgb / max(cell.a, 0.12);
        float lum = dot(baseCol, vec3(0.299, 0.587, 0.114));

        // Deterministic sequential botanical code word character per tile (bloom}lily{rose:tulip;)
        int charSeq = int(mod(cellIdx.x + floor(cellIdx.y * 7.0), float(max(uGlyphCount, 1))));
        float padU = 0.04 / float(max(uGlyphCount, 1));
        float u0 = float(charSeq) / float(max(uGlyphCount, 1)) + padU;
        float u1 = float(charSeq + 1) / float(max(uGlyphCount, 1)) - padU;
        float glyph = texture(uWordAtlas, vec2(mix(u0, u1, cellUV.x), 1.0 - cellUV.y)).r;
        glyph = smoothstep(0.18, 0.72, glyph);

        // Subtle diamond-tile bevel + micro-code text embossed RIGHT INSIDE the solid colored block!
        float bevel = 0.90 + 0.12 * smoothstep(0.0, 0.25, cellUV.y) * smoothstep(1.0, 0.75, cellUV.x);
        float borderGap = smoothstep(0.0, 0.10, cellUV.x) * smoothstep(1.0, 0.90, cellUV.x)
                        * smoothstep(0.0, 0.09, cellUV.y) * smoothstep(1.0, 0.91, cellUV.y);

        // Solid velvet tile body + bright embossed micro-letter highlight (exact 06_bouquet_end.jpg look!)
        vec3 tileBody = baseCol * (0.76 + 0.16 * borderGap) * bevel;
        vec3 letterHighlight = baseCol * 1.42 + vec3(0.16, 0.14, 0.15) * clamp(lum, 0.15, 1.0);
        vec3 tileCol = mix(tileBody, letterHighlight, glyph * (0.48 + 0.22 * clamp(lum, 0.0, 1.0)));

        // Subtle sparkling shimmer on bright sunlit facets
        float sp = hash21(cellIdx + floor(uTime * 5.0) * 0.11);
        float glint = smoothstep(0.965, 0.998, sp) * smoothstep(0.32, 0.85, lum);
        tileCol += vec3(0.55, 0.50, 0.48) * glint * (0.75 + uAudioMid * 0.55);

        vec3 outRgb = mix(bgGlow + petals, tileCol * uBrightness + bgGlow * 0.48, smoothstep(0.08, 0.42, cell.a));
        fragColor = vec4(outRgb, 1.0);
        return;
    }

    if (uRenderStyle == 1) {
        // =========================================================================
        // STYLE 1: HAMKO.DEV GLITTERING VELVET POINT-SHIMMER (09_hamko_bfly.jpg!)
        // Dense solid velvet volume + sparkling pastel glitter dust + soft aura!
        // =========================================================================
        vec4 solid = texture(uSolidTex, vUv);
        if (solid.a < 0.04) {
            fragColor = vec4(bgGlow + petals, 1.0);
            return;
        }
        vec3 col = solid.rgb / max(solid.a, 0.10);
        float lum = dot(col, vec3(0.299, 0.587, 0.114));

        // Micro-crystal velvet stipple & sparkling glitter highlights (zero holes!)
        vec2 g = floor(vUv * uResolution / max(2.2 * resScale, 1.5));
        float n1 = hash21(g);
        float n2 = hash21(g + floor(uTime * 6.0) * 0.17);
        float velvet = 0.84 + 0.28 * n1;
        float glitter = smoothstep(0.945, 0.998, n2) * smoothstep(0.18, 0.78, lum);

        vec3 outCol = col * velvet * uBrightness + vec3(0.95, 0.92, 1.00) * glitter * (0.95 + uAudioMid * 0.65);
        vec3 finalRgb = mix(bgGlow + petals, outCol + bgGlow * 0.35, smoothstep(0.04, 0.35, solid.a));
        fragColor = vec4(finalRgb, 1.0);
        return;
    }

    // =========================================================================
    // STYLE 2: SILKY FINE WEAVE 3D (08_threads_hero.jpg!)
    // Lush smooth velvet 3D surface with ultra-subtle micro-grain shimmer!
    // =========================================================================
    vec4 solid = texture(uSolidTex, vUv);
    vec3 col = solid.rgb * uBrightness;
    vec2 g = floor(vUv * uResolution / max(2.2 * resScale, 1.5));
    float micro = 0.95 + 0.10 * hash21(g * 1.13);
    float fineSpark = smoothstep(0.986, 0.999, hash21(g * 1.71 + floor(uTime * 4.0) * 19.3)) * solid.a * 0.55;
    vec3 outRgb = col * micro + vec3(0.45, 0.42, 0.46) * fineSpark + bgGlow * (1.0 - 0.55 * solid.a) + petals * (1.0 - 0.8 * solid.a);
    fragColor = vec4(outRgb, 1.0);
}
