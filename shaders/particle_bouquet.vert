#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec4 aMeta; // x: order [0..1], y: partType, z: sizeMul, w: seed

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform float uTurnSpeed;
uniform float uPointSize;
uniform float uShowButterfly;
uniform vec2 uResolution;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uAudioBass;
uniform float uAudioMid;

out vec3 vColor;
out vec3 vNormal;
out vec3 vWorldPos;
out float vAlpha;
out float vSparkle;
out float vPartType;

mat3 rotY(float a) {
    float c = cos(a), s = sin(a);
    return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
}

mat3 rotX(float a) {
    float c = cos(a), s = sin(a);
    return mat3(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c);
}

mat3 rotZ(float a) {
    float c = cos(a), s = sin(a);
    return mat3(c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0);
}

vec3 safeNorm(vec3 v) {
    float l = length(v);
    return (l > 1e-5) ? (v / l) : vec3(0.0, 1.0, 0.0);
}

void main() {
    float order = aMeta.x;
    float partType = aMeta.y;
    float sizeMul = aMeta.z;
    float seed = aMeta.w;

    vec3 pos = aPos;
    vec3 nrm = safeNorm(aNormal);
    float vis = 1.0;

    // --- 1. ANIMATED 3D MORPHO BUTTERFLY (partType >= 3.5) ---
    if (partType >= 3.5) {
        if (uShowButterfly < 0.5) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            gl_PointSize = 0.0;
            vAlpha = 0.0;
            return;
        }
        // Butterfly enters softly once bouquet reaches 72% assembly
        float bAppear = smoothstep(0.68, 0.96, uIntro);
        vis = bAppear;

        // Wing flapping around body spine (X=0): partType 4 = right (+X), 5 = left (-X), 6 = body
        // Rhythmic fast flight flap slowing down gently when perched atop the hero lily
        float perchCycle = 0.5 + 0.5 * sin(uTime * 0.42 - 1.2);
        float perchFactor = smoothstep(0.55, 0.92, perchCycle);
        float flapSpeed = mix(9.5, 3.2, perchFactor);
        float flapAmp = mix(0.88, 0.48, perchFactor);
        float flap = sin(uTime * flapSpeed) * flapAmp + 0.16;

        if (partType < 4.5) {
            // Right wing (+X): rotate around Z axis
            mat3 mW = rotZ(flap);
            pos = mW * pos;
            nrm = mW * nrm;
        } else if (partType < 5.5) {
            // Left wing (-X): mirror rotation around Z
            mat3 mW = rotZ(-flap);
            pos = mW * pos;
            nrm = mW * nrm;
        }

        // Graceful 3D circling orbit around crown -> gliding down to perch on top hero lily!
        float orbitAng = uTime * 0.65;
        vec3 flightPos = vec3(
            sin(orbitAng) * 0.52,
            0.56 + sin(uTime * 1.45) * 0.14 + 0.12 * cos(orbitAng * 0.7),
            cos(orbitAng) * 0.48 + 0.12
        );
        vec3 perchPos = vec3(0.02, 0.52, 0.18);
        vec3 bCenter = mix(flightPos, perchPos, perchFactor);
        // Swoop in from above during entrance
        bCenter.y += (1.0 - bAppear) * 0.75;

        float heading = mix(orbitAng + 1.57, 0.25 * sin(uTime * 0.5), perchFactor);
        float bank = mix(0.24 * cos(orbitAng), -0.32, perchFactor);
        mat3 mB = rotY(heading) * rotX(bank);
        pos = bCenter + mB * pos;
        nrm = mB * nrm;
    } else {
        // --- 2. BOUQUET SWIRLING CRYSTALLIZATION INTRO (0 -> 1) ---
        float localP = clamp((uIntro - order * 0.52) / 0.48, 0.0, 1.0);
        float ease = 1.0 - pow(1.0 - localP, 3.0);
        vis = smoothstep(0.0, 0.22, localP);

        if (ease < 0.999) {
            float inv = 1.0 - ease;
            float swirlAng = inv * (2.6 + seed * 2.2);
            vec3 sp = rotY(swirlAng) * pos;
            // Glittering nebula expansion before condensing into tight botanical surfaces
            float radOut = inv * inv * (0.55 + seed * 0.50);
            vec3 dirOut = normalize(vec3(pos.x, pos.y * 0.35, pos.z) + vec3(0.001, 0.0, 0.001));
            pos = sp + dirOut * radOut + vec3(0.0, -inv * 0.28 + sin(seed * 25.0 + uTime * 2.0) * 0.08 * inv, 0.0);
        }

        // Subtle living bouquet breath + audio pulse
        float heightW = clamp((pos.y + 0.95) * 0.55, 0.0, 1.0);
        float breath = sin(uTime * 1.15 + seed * 6.283 + pos.x * 2.2) * 0.008 * heightW * heightW;
        pos.x += breath;
        pos.z += cos(uTime * 0.95 + seed * 4.5) * 0.006 * heightW * heightW;
        if (partType > 1.5 && partType < 3.5) {
            pos += nrm * (uAudioBass * 0.022);
        }
    }

    // --- 3. SMOOTH 360° 3D TURNTABLE ROTATION ---
    float turnAng = uTime * uTurnSpeed * 0.55;
    float tiltPitch = 0.14 + 0.05 * sin(uTime * 0.38);
    mat3 mTurn = rotX(tiltPitch) * rotY(turnAng);
    vec3 worldPos = mTurn * pos;
    vec3 worldNrm = safeNorm(mTurn * nrm);

    // Gentle cursor breeze
    if (uMouseActive > 0.01) {
        vec3 d = worldPos - uMouseWorld;
        float dist = length(d.xy);
        if (dist < 0.42 && dist > 0.001) {
            float f = pow(1.0 - dist / 0.42, 2.0) * 0.11 * uMouseActive;
            worldPos.xy += normalize(d.xy) * f;
            worldPos.z += f * 0.35;
        }
    }

    vec4 clip = uMVP * vec4(worldPos, 1.0);
    gl_Position = clip;

    float resScale = clamp(min(uResolution.x, uResolution.y) / 900.0, 0.55, 2.2);
    float persp = clamp(2.85 / max(clip.w, 0.55), 0.55, 1.85);
    float pt = uPointSize * sizeMul * persp * resScale * (0.65 + 0.35 * vis);
    gl_PointSize = max(1.0, pt);

    vColor = aColor;
    vNormal = worldNrm;
    vWorldPos = worldPos;
    vAlpha = vis;
    vPartType = partType;
    vSparkle = 0.5 + 0.5 * sin(uTime * (2.2 + seed * 3.5) + seed * 41.0);
}
