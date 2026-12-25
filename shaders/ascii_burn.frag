#version 330 core

in vec2 vUv;

uniform sampler2D uImageTex;
uniform sampler2D uDepthTex;
uniform sampler2D uAsciiAtlas;
uniform float uCols;
uniform float uRows;
uniform int uGlyphCount;
uniform vec2 uImageAspectScale;
uniform float uTime;
uniform float uBurnProg;       // 0.0 = intact glowing curtain/envelope, 1.0 = fully burned revealing glowing ASCII art
uniform float uFlameWidth;
uniform int uMaskShape;        // 0 = full image, 1 = heart frame, 2 = classic box frame
uniform int uCurtainStyle;     // 0 = parchment envelope, 1 = crimson velvet, 2 = midnight veil
uniform float uRayStrength;
uniform float uBrightness;
uniform float uAudioBass;
uniform float uAudioMid;

out vec4 fragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.52;
    mat2 r = mat2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < 4; ++i) {
        v += a * vnoise(p);
        p = r * p * 2.04;
        a *= 0.5;
    }
    return v;
}

// Smooth signed distance for heart silhouette (Video #4 aesthetic)
float sdHeart(vec2 p) {
    p.x = abs(p.x);
    p.y += 0.34;
    if (p.y + p.x > 1.0) {
        return sqrt(dot(p - vec2(0.25, 0.75), p - vec2(0.25, 0.75))) - 0.35355;
    }
    vec2 d1 = p - vec2(0.0, 1.0);
    vec2 d2 = p - 0.5 * max(p.x + p.y, 0.0);
    return sqrt(min(dot(d1, d1), dot(d2, d2))) * sign(p.x - p.y);
}

void main() {
    vec2 gridPos = vUv * vec2(uCols, uRows);
    vec2 cellIdx = floor(gridPos);
    vec2 cellUV = fract(gridPos);
    vec2 cellCenter = (cellIdx + 0.5) / vec2(uCols, uRows);

    // Aspect-normalized centered coordinates
    vec2 aspectCentered = (cellCenter - 0.5) * uImageAspectScale;
    vec2 imgUv = aspectCentered + 0.5;
    bool inImg = all(greaterThanEqual(imgUv, vec2(0.0))) && all(lessThanEqual(imgUv, vec2(1.0)));

    // --- 1. CURTAIN / ENVELOPE BOUNDS ---
    vec2 boxP = abs(cellCenter - 0.5) * vec2(1.0, 1.0);
    bool inCurtain = (boxP.x < 0.38 && boxP.y < 0.28);

    // Organic radial + upward fBm fire front field (ignites at center/seal and burns outward!)
    float radialDist = length((cellCenter - vec2(0.50, 0.48)) * vec2(1.18, 1.35));
    float fireNoise = fbm(cellCenter * 6.5 + vec2(0.0, -uTime * 0.45)) * 0.34
                    + fbm(cellCenter * 15.0 + vec2(uTime * 0.3, -uTime * 0.9)) * 0.12;
    // Burn threshold sweeps smoothly from -0.25 (unlit) to +1.05 (fully consumed)
    float front = radialDist + fireNoise * 0.85 - (uBurnProg * 1.48 - 0.20);

    // --- 2. REVEALED ARTWORK (Uploaded Image + Optional Heart/Box Frame + Shimmer Rays) ---
    vec4 tex = inImg ? texture(uImageTex, imgUv) : vec4(0.0);
    float depth = inImg ? texture(uDepthTex, imgUv).r : 0.0;
    float imgLum = dot(tex.rgb, vec3(0.299, 0.587, 0.114)) * tex.a;

    // Optional Heart or Classic Neon Box Frame Mask (Video #4)
    float frameBorder = 0.0;
    vec3 frameCol = vec3(0.28, 0.56, 1.00);
    if (uMaskShape == 1) {
        vec2 hp = (cellCenter - vec2(0.5, 0.50)) * vec2(2.15, 2.15 * (uRows / max(uCols, 1.0)) * 1.55);
        float hd = sdHeart(hp);
        if (hd > 0.04) {
            tex *= 0.0;
            imgLum = 0.0;
        }
        frameBorder = smoothstep(0.045, 0.012, abs(hd));
        frameCol = vec3(0.98, 0.24, 0.36);
    } else if (uMaskShape == 2) {
        vec2 bp = abs(cellCenter - 0.5);
        float bd = max(bp.x - 0.40, bp.y - 0.40);
        if (bd > 0.015) {
            tex *= 0.0;
            imgLum = 0.0;
        }
        frameBorder = smoothstep(0.018, 0.004, abs(bd)) + smoothstep(0.012, 0.003, abs(bd + 0.018)) * 0.65;
        frameCol = vec3(0.24, 0.54, 1.00);
    }

    // Subtle radiant blue/gold light rays behind revealed subject (Video #3 final reveal!)
    float revealAmt = smoothstep(0.25, 0.88, uBurnProg);
    vec2 toCenter = cellCenter - vec2(0.50, 0.56);
    float rayAngle = atan(toCenter.y, toCenter.x);
    float rayDist = length(toCenter);
    float rays = pow(0.5 + 0.5 * sin(rayAngle * 16.0 + uTime * 0.45), 4.0) * 0.55
               + exp(-abs(toCenter.y) * 28.0) * 0.75; // crisp horizontal anamorphic glint
    rays *= exp(-rayDist * 2.4) * revealAmt * uRayStrength;
    vec3 rayCol = vec3(0.20, 0.44, 0.96) * rays;

    // Vivid revealed image color
    float avg = (tex.r + tex.g + tex.b) / 3.0;
    vec3 artCol = max(mix(vec3(avg), tex.rgb, 1.32), vec3(0.0)) * (0.78 + 0.42 * depth + uAudioMid * 0.18);
    artCol += rayCol + frameCol * frameBorder * 1.15;
    float artLum = clamp(imgLum * 1.12 + rays * 0.48 + frameBorder * 0.85, 0.0, 1.0);

    // --- 3. BURNING CURTAIN / ENVELOPE LAYER ---
    vec3 finalCol = vec3(0.0);
    float finalLum = 0.0;

    float fw = max(0.04, uFlameWidth);

    if (inCurtain && front > -fw * 0.55) {
        // Still intact or actively burning curtain pixel!
        // Subtle envelope diagonal fold crease + heart wax seal in center
        vec2 ep = (cellCenter - 0.5) / vec2(0.38, 0.28); // [-1..1] inside envelope
        float flapLine = exp(-abs(ep.y - (0.85 - abs(ep.x) * 1.25)) * 18.0) * step(-0.35, ep.y);
        float borderLine = smoothstep(0.90, 0.99, max(abs(ep.x), abs(ep.y)));
        float sealDist = length((cellCenter - vec2(0.50, 0.48)) * vec2(1.0, 1.25));
        float waxSeal = smoothstep(0.058, 0.032, sealDist);

        vec3 curtainBase;
        if (uCurtainStyle == 1) {
            curtainBase = vec3(0.52, 0.14, 0.18);
        } else if (uCurtainStyle == 2) {
            curtainBase = vec3(0.14, 0.22, 0.44);
        } else {
            // Warm antique ASCII parchment (exact Video #3 tone!)
            curtainBase = vec3(0.76, 0.54, 0.36);
        }

        float paperTex = 0.62 + 0.24 * vnoise(cellIdx * 0.35) + flapLine * 0.35 + borderLine * 0.30;
        vec3 intactCol = curtainBase * paperTex;
        // Glowing violet/crimson wax heart seal at ignition center!
        intactCol = mix(intactCol, vec3(0.95, 0.24, 0.52) * (1.1 + 0.3 * sin(uTime * 3.0)), waxSeal);
        float intactLum = clamp(0.44 + paperTex * 0.28 + waxSeal * 0.35, 0.15, 0.92);

        if (front < fw) {
            // ACTIVE INCANDESCENT EMBER / FLAME FRONT!
            float emberT = clamp((front + fw * 0.55) / (fw * 1.55), 0.0, 1.0);
            float crackle = 0.72 + 0.45 * hash21(cellIdx + floor(uTime * 18.0) * 0.19);
            float heat = sin(emberT * 3.14159265) * crackle * (1.0 + uAudioBass * 0.45);

            vec3 charDark = vec3(0.14, 0.03, 0.01);
            vec3 emberRed = vec3(0.96, 0.20, 0.02);
            vec3 moltenOrange = vec3(1.00, 0.56, 0.08);
            vec3 whiteHot = vec3(1.00, 0.94, 0.62);

            vec3 fireCol = mix(charDark, emberRed, smoothstep(0.05, 0.35, heat));
            fireCol = mix(fireCol, moltenOrange, smoothstep(0.35, 0.70, heat));
            fireCol = mix(fireCol, whiteHot, smoothstep(0.70, 1.05, heat));

            // Blend intact curtain -> charred edge -> blazing fire -> revealed art
            float burnMask = smoothstep(-fw * 0.55, 0.02, front);
            float intactKeep = smoothstep(fw * 0.35, fw, front);

            finalCol = mix(artCol, fireCol * 1.85, burnMask);
            finalCol = mix(finalCol, intactCol, intactKeep);
            finalLum = mix(artLum, clamp(0.45 + heat * 0.65, 0.15, 1.0), burnMask);
            finalLum = mix(finalLum, intactLum, intactKeep);
        } else {
            finalCol = intactCol;
            finalLum = intactLum;
        }
    } else {
        // Curtain burned away (or outside curtain): reveal glowing ASCII artwork!
        float revealMask = smoothstep(0.12, -0.18, front);
        // Subtle floating ash ember glow just past the front
        float ashGlow = exp(-pow((front + fw * 0.6) / max(fw * 0.7, 0.03), 2.0)) * step(uBurnProg, 0.96) * step(0.02, uBurnProg);
        float ashFlicker = hash21(cellIdx + floor(uTime * 14.0) * 0.13);
        vec3 ashCol = vec3(1.00, 0.46, 0.08) * ashGlow * step(0.62, ashFlicker) * 1.45;

        finalCol = artCol * revealMask + ashCol;
        finalLum = clamp(artLum * revealMask + ashGlow * step(0.62, ashFlicker) * 0.75, 0.0, 1.0);
    }

    if (finalLum < 0.035) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    // Crisp monospace ASCII glyph lookup
    float shimmer = (hash21(cellIdx + floor(uTime * 7.0) * 0.09) - 0.5) * 0.05;
    float dLum = clamp(pow(finalLum, 0.92) + shimmer, 0.0, 1.0);
    int maxIdx = max(uGlyphCount - 1, 1);
    int glyphIdx = clamp(int(floor(dLum * float(maxIdx - 1))) + 1, 1, maxIdx);

    float padU = 0.025 / float(uGlyphCount);
    float u0 = float(glyphIdx) / float(uGlyphCount) + padU;
    float u1 = float(glyphIdx + 1) / float(uGlyphCount) - padU;
    float glyphMask = texture(uAsciiAtlas, vec2(mix(u0, u1, cellUV.x), 1.0 - cellUV.y)).r;
    glyphMask = smoothstep(0.16, 0.76, glyphMask);

    fragColor = vec4(finalCol * glyphMask * uBrightness, 1.0);
}
