#version 330 core

in vec2 vUv;

uniform sampler2D uImageTex;
uniform sampler2D uDepthTex;
uniform sampler2D uDirAtlas;     // 2D grid atlas: X = density level (0..uDensLevels-1), Y = direction bin (0..4)
uniform float uCols;
uniform float uRows;
uniform int uDensLevels;
uniform int uDirBins;
uniform vec2 uImageAspectScale;  // maps viewport UV -> aspect-preserved image UV
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;
uniform float uFlowSpeed;
uniform float uSwirlStrength;
uniform float uImageFidelity;
uniform int uColorMode;          // 0=image, 1=starry_night, 2=burnt_orange, 3=aurora
uniform float uBrightness;
uniform vec2 uMouseUV;
uniform float uMouseActive;
uniform float uAudioBass;
uniform float uAudioMid;

out vec4 fragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.53);
    return fract(p.x * p.y);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.52;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; ++i) {
        v += a * vnoise(p);
        p = rot * p * 2.02;
        a *= 0.5;
    }
    return v;
}

// Divergence-free multi-vortex + curl stream field (Van Gogh Starry Night style)
vec2 swirlVelocity(vec2 p, float t) {
    // Sweeping ambient sky currents
    vec2 vel = vec2(
        0.55 + 0.35 * sin(p.y * 4.5 + t * 0.45),
        0.22 * cos(p.x * 3.8 - t * 0.38)
    );

    // 6 rotating eddies across the canvas
    vec2 centers[6];
    float strengths[6];
    float radii[6];
    centers[0] = vec2(0.26 + 0.04 * sin(t * 0.31), 0.72 + 0.03 * cos(t * 0.27)); strengths[0] =  1.45; radii[0] = 0.24;
    centers[1] = vec2(0.62 + 0.04 * cos(t * 0.29), 0.66 + 0.04 * sin(t * 0.23)); strengths[1] = -1.75; radii[1] = 0.28;
    centers[2] = vec2(0.84 + 0.03 * sin(t * 0.37), 0.78 + 0.03 * cos(t * 0.33)); strengths[2] =  1.25; radii[2] = 0.19;
    centers[3] = vec2(0.42 + 0.04 * cos(t * 0.25), 0.44 + 0.04 * sin(t * 0.35)); strengths[3] =  1.65; radii[3] = 0.26;
    centers[4] = vec2(0.76 + 0.04 * sin(t * 0.28), 0.34 + 0.03 * cos(t * 0.31)); strengths[4] = -1.35; radii[4] = 0.22;
    centers[5] = vec2(0.18 + 0.03 * cos(t * 0.34), 0.28 + 0.04 * sin(t * 0.26)); strengths[5] = -1.15; radii[5] = 0.20;

    for (int i = 0; i < 6; ++i) {
        vec2 d = p - centers[i];
        float r2 = dot(d, d);
        float falloff = exp(-r2 / max(radii[i] * radii[i], 0.01));
        vec2 tang = vec2(-d.y, d.x) / (sqrt(r2) + 0.045);
        vel += tang * strengths[i] * falloff;
    }

    // Curl noise micro-turbulence
    float eps = 0.015;
    float n0 = fbm(p * 3.6 + vec2(t * 0.14, -t * 0.10));
    float nx = fbm((p + vec2(eps, 0.0)) * 3.6 + vec2(t * 0.14, -t * 0.10));
    float ny = fbm((p + vec2(0.0, eps)) * 3.6 + vec2(t * 0.14, -t * 0.10));
    vel += vec2(ny - n0, -(nx - n0)) * 11.0;

    // Interactive cursor swirl vortex!
    if (uMouseActive > 0.01) {
        vec2 md = p - uMouseUV;
        float mr2 = dot(md, md);
        float mf = exp(-mr2 / 0.045) * uMouseActive;
        vel += vec2(-md.y, md.x) / (sqrt(mr2) + 0.03) * 2.6 * mf;
    }

    return vel;
}

vec2 toImageUV(vec2 uv) {
    return (uv - 0.5) * uImageAspectScale + 0.5;
}

void main() {
    vec2 gridPos = vUv * vec2(uCols, uRows);
    vec2 cellIdx = floor(gridPos);
    vec2 cellUV = fract(gridPos);
    vec2 cellCenter = (cellIdx + 0.5) / vec2(uCols, uRows);

    // Cinematic intro reveal
    float reveal = 1.0;
    if (uIntro < 0.999) {
        if (uIntroMode == 1) {
            reveal = smoothstep(cellCenter.y - 0.18, cellCenter.y + 0.05, uIntro * 1.18 - 0.06);
        } else if (uIntroMode == 2) {
            reveal = smoothstep(cellCenter.x - 0.18, cellCenter.x + 0.05, uIntro * 1.18 - 0.06);
        } else if (uIntroMode == 3) {
            float d = length((cellCenter - 0.5) * 2.0);
            reveal = smoothstep(d - 0.22, d + 0.05, uIntro * 1.48 - 0.06);
        } else {
            float n = fbm(cellCenter * 4.5);
            reveal = smoothstep(n - 0.18, n + 0.05, uIntro * 1.22 - 0.08);
        }
        if (reveal < 0.02) {
            fragColor = vec4(0.0, 0.0, 0.0, 1.0);
            return;
        }
    }

    float t = uTime * (0.45 + uFlowSpeed * 0.65);
    vec2 vel = swirlVelocity(cellCenter, t);
    float speed = length(vel);
    vec2 dir = vel / max(speed, 1e-4);

    // Streamline advection: trace backward along the swirl to paint flowing brushstrokes!
    float swirlAmt = uSwirlStrength * (1.0 + uAudioBass * 0.45);
    float dispScale = 0.055 * swirlAmt * (1.15 - uImageFidelity * 0.72);
    vec2 advP = cellCenter;
    for (int s = 0; s < 3; ++s) {
        vec2 sv = swirlVelocity(advP, t);
        advP -= sv * (dispScale * 0.34);
    }

    // Animated flowing brushstroke ribbon pattern moving along the streamline
    float streamCoord = dot(cellCenter, dir) * 18.0 - t * 2.4 + fbm(advP * 6.0) * 5.2;
    float brushWave = 0.5 + 0.5 * sin(streamCoord);
    float crossCoord = dot(cellCenter, vec2(-dir.y, dir.x)) * 26.0 + fbm(cellCenter * 5.0 - t * 0.18) * 4.5;
    float strandRibbon = 0.45 + 0.55 * pow(0.5 + 0.5 * sin(crossCoord), 1.4);

    // Sample uploaded image (blending crisp original + advected swirl color for Van Gogh painterly look)
    vec2 imgUvRaw = toImageUV(cellCenter);
    vec2 imgUvAdv = toImageUV(advP);
    bool inRaw = all(greaterThanEqual(imgUvRaw, vec2(0.0))) && all(lessThanEqual(imgUvRaw, vec2(1.0)));
    bool inAdv = all(greaterThanEqual(imgUvAdv, vec2(0.0))) && all(lessThanEqual(imgUvAdv, vec2(1.0)));

    vec4 texRaw = inRaw ? texture(uImageTex, imgUvRaw) : vec4(0.0);
    vec4 texAdv = inAdv ? texture(uImageTex, imgUvAdv) : vec4(0.0);
    vec4 tex = mix(texAdv, texRaw, clamp(uImageFidelity, 0.0, 1.0));

    float imgLum = dot(tex.rgb, vec3(0.299, 0.587, 0.114)) * tex.a;

    // Color synthesis depending on palette mode
    vec3 col;
    float lum;

    if (uColorMode == 1) {
        // Van Gogh Starry Night composition (02_starry_hero.jpg!):
        // Dark cypress flame-tree on left + rolling village hills at bottom + dramatic swirling sky rivers + moon & stars!
        vec2 p = cellCenter;

        // 1. Sculptural dark rolling hills & quiet village silhouette at bottom (y < 0.24)
        float hillH = 0.17 + 0.055 * sin(p.x * 5.2 + 0.8) + 0.03 * cos(p.x * 11.0);
        float inHill = smoothstep(hillH + 0.015, hillH - 0.015, p.y);
        // Tiny warm glowing village cottage windows nestled in the dark hills
        float winCell = hash21(floor(p * vec2(52.0, 42.0)));
        float windowGlow = inHill * step(p.y, hillH - 0.03) * step(0.955, winCell) * (0.7 + 0.3 * sin(uTime * 2.5 + winCell * 60.0));

        // 2. Iconic dark flame-shaped Cypress tree rising tall on the left (x ~ 0.14..0.24, y up to 0.88)
        float cyX = 0.18 + 0.03 * sin(p.y * 10.5 - 0.5) + 0.015 * sin(p.y * 23.0);
        float cyWidth = 0.088 * pow(max(1.0 - p.y / 0.90, 0.0), 0.78) * (0.78 + 0.22 * sin(p.y * 18.0));
        float inCypress = smoothstep(cyWidth + 0.015, cyWidth - 0.010, abs(p.x - cyX)) * step(p.y, 0.90);

        // 3. Dramatic sweeping double S-wave wind river across the middle sky (high contrast with dark valleys!)
        float riverY = 0.54 + 0.10 * sin(p.x * 7.2 - 0.8) + 0.04 * cos(p.x * 14.0 + t * 0.25);
        float riverDist = abs(p.y - riverY);
        float riverBand = exp(-riverDist * riverDist * 55.0) * (0.45 + 0.55 * pow(0.5 + 0.5 * sin((p.y - riverY) * 65.0 + brushWave * 3.0), 1.6));

        // 4. Radiant golden crescent moon (upper-right) + glowing spiral stars
        vec2 moonP = p - vec2(0.84, 0.80);
        float moonOuter = exp(-dot(moonP, moonP) * 140.0);
        float moonCut = exp(-dot(moonP - vec2(-0.028, 0.018), moonP - vec2(-0.028, 0.018)) * 220.0);
        float crescent = clamp(moonOuter * 1.65 - moonCut * 0.95, 0.0, 1.4);
        float moonHalo = exp(-dot(moonP, moonP) * 28.0) * (0.55 + 0.45 * sin(length(moonP) * 58.0 - t * 2.0));

        float stars = exp(-dot(p - vec2(0.32, 0.78), p - vec2(0.32, 0.78)) * 180.0) * 1.25
                    + exp(-dot(p - vec2(0.56, 0.74), p - vec2(0.56, 0.74)) * 145.0) * 1.15
                    + exp(-dot(p - vec2(0.46, 0.86), p - vec2(0.46, 0.86)) * 240.0) * 0.95
                    + exp(-dot(p - vec2(0.68, 0.56), p - vec2(0.68, 0.56)) * 200.0) * 0.90;

        vec3 deepIndigo = vec3(0.02, 0.05, 0.22);
        vec3 cobalt = vec3(0.08, 0.30, 0.88);
        vec3 cyanCream = vec3(0.48, 0.78, 1.00);
        vec3 vanGoghGold = vec3(1.00, 0.86, 0.28);
        vec3 cypressCol = vec3(0.03, 0.08, 0.06);

        float skyCurrent = clamp(0.18 + 0.48 * strandRibbon * (0.4 + 0.6 * brushWave) + riverBand * 0.85, 0.0, 1.0);
        col = mix(deepIndigo, cobalt, smoothstep(0.10, 0.52, skyCurrent));
        col = mix(col, cyanCream, smoothstep(0.52, 0.92, skyCurrent) * 0.82);

        float goldAmt = clamp(crescent + moonHalo * 0.72 + stars + riverBand * 0.28 * brushWave, 0.0, 1.0);
        col = mix(col, vanGoghGold, goldAmt);

        // Apply hills & cypress foreground silhouette with subtle glowing warm windows
        float fgMask = max(inHill, inCypress);
        vec3 fgCol = mix(vec3(0.02, 0.05, 0.14), cypressCol, inCypress) * (0.45 + 0.55 * strandRibbon) + vec3(1.00, 0.78, 0.28) * windowGlow * 1.5;
        col = mix(col, fgCol, fgMask);

        float skyLum = 0.14 + 0.58 * skyCurrent + goldAmt * 0.46;
        float fgLum = 0.10 + 0.16 * inHill + windowGlow * 0.85;
        lum = clamp(mix(skyLum, fgLum, fgMask) * (1.0 + uAudioMid * 0.15) * reveal, 0.04, 1.0);
    } else if (uColorMode == 2) {
        // Burnt Orange & Mellow Gold Swirling Embers
        float tone = clamp(0.18 + imgLum * 0.85 + 0.30 * strandRibbon * brushWave, 0.0, 1.0);
        vec3 c0 = vec3(0.18, 0.04, 0.01);
        vec3 c1 = vec3(0.86, 0.32, 0.04);
        vec3 c2 = vec3(1.00, 0.84, 0.56);
        col = (tone < 0.58) ? mix(c0, c1, tone / 0.58) : mix(c1, c2, (tone - 0.58) / 0.42);
        float mask = mix(0.35 + 0.65 * strandRibbon, tex.a, uImageFidelity * 0.75);
        lum = clamp(tone * mask * reveal, 0.0, 1.0);
    } else if (uColorMode == 3) {
        // Northern Lights Aurora Swirl
        float tone = clamp(0.20 + imgLum * 0.80 + 0.32 * strandRibbon, 0.0, 1.0);
        float hueWave = 0.5 + 0.5 * sin(advP.x * 5.0 + advP.y * 3.5 + t * 0.35);
        vec3 emerald = vec3(0.08, 0.88, 0.58);
        vec3 violet = vec3(0.46, 0.24, 0.98);
        vec3 cyan = vec3(0.36, 0.88, 1.00);
        col = mix(mix(violet, emerald, hueWave), cyan, smoothstep(0.55, 0.95, tone));
        float mask = mix(0.35 + 0.65 * strandRibbon, tex.a, uImageFidelity * 0.72);
        lum = clamp(tone * mask * reveal, 0.0, 1.0);
    } else {
        // Image-Driven Swirling Painterly ASCII (uses exact uploaded photo colors + subtle dark blue swirl atmosphere!)
        float avg = (tex.r + tex.g + tex.b) / 3.0;
        vec3 vivid = max(mix(vec3(avg), tex.rgb, 1.32), vec3(0.0));
        // Subtle ambient swirling night-blue currents in empty background so the whole canvas feels alive
        vec3 ambientSwirl = vec3(0.05, 0.14, 0.42) * strandRibbon * brushWave * (1.0 - tex.a) * (1.0 - uImageFidelity * 0.75) * 0.42;
        col = vivid * (0.68 + 0.46 * strandRibbon + 0.20 * brushWave) + ambientSwirl;
        float bgLum = length(ambientSwirl) * 0.75;
        lum = clamp((imgLum * (0.72 + 0.38 * strandRibbon + 0.16 * brushWave) + bgLum + uAudioMid * 0.10 * tex.a) * reveal, 0.0, 1.0);
    }

    if (lum < 0.04) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    // Choose directional ASCII bin from local flow tangent angle!
    // Bin 0: Horizontal (- ~ =), Bin 1: Slash (/ r j), Bin 2: Vertical (| ! I), Bin 3: Backslash (\ v x), Bin 4: Star/Burst (* + # @)
    float angle = atan(dir.y, dir.x); // [-pi, pi]
    float aMod = mod(angle + 3.14159265, 3.14159265); // [0, pi)
    int dirBin = 0;
    if (lum > 0.84 && brushWave > 0.68) {
        dirBin = 4; // Luminous eddy star highlight
    } else if (aMod < 0.3927 || aMod >= 2.7489) {
        dirBin = 0; // Horizontal
    } else if (aMod < 1.1781) {
        dirBin = 1; // Diagonal /
    } else if (aMod < 1.9635) {
        dirBin = 2; // Vertical
    } else {
        dirBin = 3; // Backslash diagonal
    }
    dirBin = clamp(dirBin, 0, uDirBins - 1);

    // Subtle animated shimmer in character density
    float jitter = (hash21(cellIdx + floor(uTime * 8.0) * 0.11) - 0.5) * 0.08;
    float dLum = clamp(pow(lum, 0.95) + jitter, 0.0, 1.0);
    int dIdx = clamp(int(floor(dLum * float(uDensLevels - 1))), 0, uDensLevels - 1);

    // Sample 2D directional glyph atlas
    float padX = 0.03 / float(uDensLevels);
    float padY = 0.03 / float(uDirBins);
    float u0 = float(dIdx) / float(uDensLevels) + padX;
    float u1 = float(dIdx + 1) / float(uDensLevels) - padX;
    float v0 = float(dirBin) / float(uDirBins) + padY;
    float v1 = float(dirBin + 1) / float(uDirBins) - padY;

    float glyphMask = texture(uDirAtlas, vec2(mix(u0, u1, cellUV.x), mix(v0, v1, 1.0 - cellUV.y))).r;
    glyphMask = smoothstep(0.16, 0.76, glyphMask);

    vec3 outRgb = col * glyphMask * uBrightness;
    fragColor = vec4(outRgb, 1.0);
}
