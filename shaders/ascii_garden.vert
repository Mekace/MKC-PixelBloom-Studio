#version 330 core

layout(location = 0) in vec3 aLocalPos;
layout(location = 1) in vec3 aLocalNormal;
layout(location = 2) in vec3 aAnchor;
layout(location = 3) in vec3 aFlowerAxis;
layout(location = 4) in vec4 aMeta;   // x: partType (0=stem,1=leaf,2=petal,3=stamen), y: azimuth, z: openPitch, w: ringOrU
layout(location = 5) in vec4 aExtra;  // x: flowerDelay, y: uCoord, z: vCoord, w: flowerSeed

uniform mat4 uMVP;
uniform mat4 uTourMatrix;
uniform float uTime;
uniform float uIntro;
uniform float uBloomSpeed;
uniform float uDepthScale;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uAudioBass;
uniform float uAudioMid;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out float vPartType;
out float vUCoord;
out float vVCoord;
out float vRingT;
out float vSeed;
out float vGrowthMask; // > 0 means visible; <= 0 discards growing stem tip

mat3 rotX(float a) {
    float c = cos(a), s = sin(a);
    return mat3(
        1.0, 0.0, 0.0,
        0.0,   c,   s,
        0.0,  -s,   c
    );
}

mat3 rotY(float a) {
    float c = cos(a), s = sin(a);
    return mat3(
          c, 0.0,  -s,
        0.0, 1.0, 0.0,
          s, 0.0,   c
    );
}

mat3 rotZ(float a) {
    float c = cos(a), s = sin(a);
    return mat3(
          c,   s, 0.0,
         -s,   c, 0.0,
        0.0, 0.0, 1.0
    );
}

vec3 windOffset(vec3 p, float heightFactor, float seed) {
    float t = uTime * (0.65 + uBloomSpeed * 0.45);
    float hf = clamp(heightFactor, 0.0, 1.4);
    float hf2 = hf * hf;
    float wx = sin(t * 0.95 + seed * 6.2831 + p.z * 0.8) * 0.042
             + sin(t * 1.75 + seed * 11.3 + p.y * 1.3) * 0.015;
    float wz = cos(t * 0.82 + seed * 4.71 + p.x * 0.9) * 0.034;
    return vec3(wx * hf2, -abs(wx) * 0.12 * hf2, wz * hf2);
}

void main() {
    float partType = aMeta.x;
    float flowerDelay = aExtra.x;
    float uCoord = aExtra.y;
    float vCoord = aExtra.z;
    float seed = aExtra.w;

    // Staggered intro progression per flower (0 -> 1)
    float denom = max(1.0 - flowerDelay * 0.80, 0.25);
    float rawProg = clamp((uIntro - flowerDelay) / denom, 0.0, 1.0);

    // Stem grows smoothly from ground to flower receptacle over rawProg 0.00 .. 0.34
    float stemProg = smoothstep(0.0, 0.34, rawProg);

    vec3 worldPos = vec3(0.0);
    vec3 worldN = vec3(0.0, 0.0, 1.0);
    float growthMask = 1.0;

    if (partType < 0.5) {
        // --- 3D CURVED STEM ---
        // aFlowerAxis.y = growth_t along stem [0..1]
        float gt = aFlowerAxis.y;
        vec3 basePos = aAnchor + aLocalPos;
        float tipDelta = stemProg - gt;
        growthMask = tipDelta + 0.002;
        float tipPinch = smoothstep(0.0, 0.05, tipDelta);
        vec3 stemDirOffset = aLocalNormal * (1.0 - tipPinch) * -0.006;
        worldPos = basePos + stemDirOffset + windOffset(basePos, gt, seed);
        worldN = normalize(aLocalNormal);
    } else if (partType < 1.5) {
        // --- 3D BOTANICAL LEAF ---
        // aFlowerAxis = (leaf_yaw, leaf_pitch, node_t)
        float nodeT = aFlowerAxis.z;
        float leafStart = nodeT * 0.32;
        float leafProg = smoothstep(leafStart, leafStart + 0.22, rawProg);
        float leafEase = 1.0 - pow(1.0 - leafProg, 2.4);
        growthMask = leafEase - 0.005;

        // Unfurl pitch from tucked upward along stem -> graceful outward arch
        float foldAngle = mix(0.88, 0.0, leafEase);
        float leafBreath = sin(uTime * (0.9 + uBloomSpeed * 0.4) + seed * 9.0 + nodeT * 5.0) * 0.055 * leafEase;
        mat3 mLeaf = rotY(aFlowerAxis.x) * rotX(aFlowerAxis.y - foldAngle + leafBreath);

        vec3 lp = aLocalPos * max(leafEase, 0.001);
        worldPos = aAnchor + (mLeaf * lp) + windOffset(aAnchor, nodeT, seed);
        worldN = normalize(mLeaf * aLocalNormal);
    } else {
        // --- 3D MULTI-TIER DAHLIA / LOTUS PETALS (partType == 2) & CENTER CROWN (partType == 3) ---
        float azimuth = aMeta.y;
        float targetPitch = aMeta.z;
        float ringT = aMeta.w; // 0 = outer crown, 1 = inner bud heart

        // Bud emerges seamlessly right as stem arrives at receptacle (never floats detached!)
        float budAppear = smoothstep(0.30, 0.44, rawProg);
        // Outer rings unfurl first, cascading inward to inner crown
        float ringStart = 0.34 + ringT * 0.22;
        float ringEnd = min(0.80 + ringT * 0.20, 1.0);
        float ringProg = smoothstep(ringStart, ringEnd, rawProg);
        float bloomEase = 1.0 - pow(1.0 - ringProg, 2.5);

        growthMask = budAppear - 0.005;

        // Subtle organic living breath + audio bass bloom pulse
        float t = uTime * (0.85 + uBloomSpeed * 0.50);
        float breath = sin(t + seed * 6.2831 + ringT * 1.55 + azimuth * 0.5) * 0.045
                     + uAudioBass * 0.14 * (1.0 - ringT * 0.35);
        breath *= bloomEase;

        // Tight upright bud -> wide blooming layered dahlia rosette
        float closedPitch = 0.16 + (1.0 - ringT) * 0.12;
        float openPitch = targetPitch * (0.88 + uDepthScale * 0.20) + breath;
        float curPitch = mix(closedPitch, openPitch, bloomEase);

        // Petal size swells smoothly from compact bud to full pointed petal
        float petalScale = mix(0.24, 1.0, smoothstep(0.0, 0.92, budAppear * 0.40 + bloomEase * 0.60));

        // Graceful outward tip arch as petals unfold
        vec3 lp = aLocalPos * petalScale;
        float curl = uCoord * uCoord * (0.14 + uDepthScale * 0.10) * bloomEase * (1.0 - ringT * 0.40);
        lp.z += curl * 0.20 * petalScale;

        // Right-handed: rotX(+curPitch) tilts +Y outward toward +Z; rotY(azimuth) fans 360 deg rosette
        mat3 mPetal = rotY(azimuth) * rotX(curPitch);

        // Flower head 3D orientation (pitch ~ +1.18..1.34 tilts +Y_head cleanly toward +Z camera!)
        float headSwayY = sin(t * 0.72 + seed * 5.1) * 0.065;
        float headSwayX = cos(t * 0.58 + seed * 3.7) * 0.045;
        mat3 mHead = rotY(aFlowerAxis.x + headSwayY)
                   * rotX(aFlowerAxis.y + headSwayX)
                   * rotZ(aFlowerAxis.z);

        mat3 mTotal = mHead * mPetal;
        worldPos = aAnchor + (mTotal * lp) + windOffset(aAnchor, 1.0, seed);
        worldN = normalize(mTotal * aLocalNormal);
    }

    // Gentle interactive cursor breeze repulsion
    if (uMouseActive > 0.01) {
        vec3 diff = worldPos - uMouseWorld;
        float dist = length(diff.xy);
        float radius = 0.48;
        if (dist < radius && dist > 0.001) {
            float push = pow(1.0 - dist / radius, 2.0) * 0.14 * uMouseActive;
            worldPos.xy += normalize(diff.xy) * push;
            worldPos.z += push * 0.35;
        }
    }

    vec4 touredPos = uTourMatrix * vec4(worldPos, 1.0);
    mat3 tourRot = mat3(uTourMatrix);

    vWorldPos = touredPos.xyz;
    vWorldNormal = normalize(tourRot * worldN);
    vPartType = partType;
    vUCoord = uCoord;
    vVCoord = vCoord;
    vRingT = aMeta.w;
    vSeed = seed;
    vGrowthMask = growthMask;

    gl_Position = uMVP * touredPos;
}
