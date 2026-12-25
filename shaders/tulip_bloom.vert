#version 330 core

layout(location = 0) in vec3 aPosClosed;
layout(location = 1) in vec3 aPosOpen;
layout(location = 2) in vec3 aNrmClosed;
layout(location = 3) in vec3 aNrmOpen;
layout(location = 4) in vec3 aColor;
layout(location = 5) in vec4 aMeta; // x: order [0..1], y: partType (0=wrap/stem/leaf, 1=petal, 2=dewdrop, 3=stamen), z: flowerDelay, w: seed

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform float uBloomAmount;
uniform float uTurnSpeed;
uniform float uPointSize;
uniform vec2 uResolution;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uAudioBass;
uniform float uAudioMid;

out vec3 vColor;
out vec3 vNormal;
out vec3 vWorldPos;
out float vAlpha;
out float vPartType;
out float vSparkle;

mat3 rotY(float a) {
    float c = cos(a), s = sin(a);
    return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
}

mat3 rotX(float a) {
    float c = cos(a), s = sin(a);
    return mat3(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c);
}

vec3 safeNorm(vec3 v) {
    float l = length(v);
    return (l > 1e-5) ? (v / l) : vec3(0.0, 1.0, 0.0);
}

void main() {
    float order = aMeta.x;
    float partType = aMeta.y;
    float delay = aMeta.z;
    float seed = aMeta.w;

    // Phase 1 (uIntro 0.00..0.46): swirling assembly into closed tulip buds
    float buildP = clamp((uIntro - order * 0.24) / 0.30, 0.0, 1.0);
    float buildEase = 1.0 - pow(1.0 - buildP, 2.8);
    float vis = smoothstep(0.0, 0.20, buildP);

    // Phase 2 (uIntro 0.34..1.00): staggered closed-bud -> wide open tulip blooming morph!
    float bloomStart = 0.30 + delay * 0.28;
    float bloomP = clamp((uIntro - bloomStart) / max(1.0 - bloomStart, 0.25), 0.0, 1.0);
    float bloomEase = 1.0 - pow(1.0 - bloomP, 2.4);

    // Gentle living petal breath + audio bass bloom
    float breath = (0.045 * sin(uTime * 1.15 + delay * 9.0) + uAudioBass * 0.14) * bloomEase;
    float openT = clamp(bloomEase * uBloomAmount + breath, 0.0, 1.15);

    vec3 pos = mix(aPosClosed, aPosOpen, openT);
    vec3 nrm = safeNorm(mix(aNrmClosed, aNrmOpen, clamp(openT, 0.0, 1.0)));

    // Swirling particle crystallization during Phase 1
    if (buildEase < 0.999) {
        float inv = 1.0 - buildEase;
        float ang = inv * (2.4 + seed * 1.8);
        vec3 sp = rotY(ang) * pos;
        vec3 dirOut = normalize(vec3(pos.x, pos.y * 0.3, pos.z) + vec3(0.001, 0.0, 0.001));
        pos = sp + dirOut * (inv * inv * (0.48 + seed * 0.42)) + vec3(0.0, -inv * 0.24, 0.0);
    }

    // Soft botanical sway anchored at bouquet waist
    float hFactor = clamp((pos.y + 0.85) * 0.56, 0.0, 1.2);
    pos.x += sin(uTime * 0.95 + delay * 5.0 + pos.y * 1.4) * 0.014 * hFactor * hFactor;
    pos.z += cos(uTime * 0.80 + delay * 3.7) * 0.011 * hFactor * hFactor;

    // Smooth 360° turntable showcase rotation
    float turnAng = uTime * uTurnSpeed * 0.50;
    float tiltPitch = 0.16 + 0.05 * sin(uTime * 0.42);
    mat3 mTurn = rotX(tiltPitch) * rotY(turnAng);
    vec3 worldPos = mTurn * pos;
    vec3 worldNrm = safeNorm(mTurn * nrm);

    if (uMouseActive > 0.01) {
        vec3 d = worldPos - uMouseWorld;
        float dist = length(d.xy);
        if (dist < 0.42 && dist > 0.001) {
            float f = pow(1.0 - dist / 0.42, 2.0) * 0.10 * uMouseActive;
            worldPos.xy += normalize(d.xy) * f;
            worldPos.z += f * 0.35;
        }
    }

    vec4 clip = uMVP * vec4(worldPos, 1.0);
    gl_Position = clip;

    float resScale = clamp(min(uResolution.x, uResolution.y) / 900.0, 0.55, 2.2);
    float persp = clamp(2.85 / max(clip.w, 0.55), 0.55, 1.85);
    float sizeMul = (partType > 1.5 && partType < 2.5) ? 1.45 : (partType >= 2.5 ? 1.25 : 1.05);
    gl_PointSize = max(1.0, uPointSize * sizeMul * persp * resScale * (0.65 + 0.35 * vis));

    vColor = aColor;
    vNormal = worldNrm;
    vWorldPos = worldPos;
    vAlpha = vis;
    vPartType = partType;
    vSparkle = 0.5 + 0.5 * sin(uTime * (2.6 + seed * 3.0) + seed * 37.0);
}
