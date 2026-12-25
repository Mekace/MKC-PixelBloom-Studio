#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec4 aMeta; // x: order [0..1], y: partType, z: ao [0..1], w: seed

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform float uTurnSpeed;
uniform float uShowButterfly;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uAudioBass;

out vec3 vColor;
out vec3 vNormal;
out vec3 vWorldPos;
out float vOrder;
out float vAO;
out float vPartType;
out float vSeed;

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
    float ao = aMeta.z;
    float seed = aMeta.w;

    vec3 pos = aPos;
    vec3 nrm = safeNorm(aNormal);

    // --- 1. ANIMATED SOLID 3D MORPHO BUTTERFLY (partType >= 3.5) ---
    if (partType >= 3.5) {
        if (uShowButterfly < 0.5) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            vOrder = 99.0;
            return;
        }
        float bAppear = smoothstep(0.66, 0.96, uIntro);
        float perchCycle = 0.5 + 0.5 * sin(uTime * 0.45 - 1.0);
        float perchFactor = smoothstep(0.45, 0.90, perchCycle);
        float flapSpeed = mix(10.0, 3.6, perchFactor);
        float flapAmp = mix(0.85, 0.44, perchFactor);
        float flap = sin(uTime * flapSpeed) * flapAmp + 0.22;

        if (partType < 4.5) {
            mat3 mW = rotZ(flap);
            pos = mW * pos;
            nrm = mW * nrm;
        } else if (partType < 5.5) {
            mat3 mW = rotZ(-flap);
            pos = mW * pos;
            nrm = mW * nrm;
        }

        float orbitAng = uTime * 0.62;
        vec3 flightPos = vec3(
            sin(orbitAng) * 0.48,
            0.56 + sin(uTime * 1.4) * 0.12,
            cos(orbitAng) * 0.42 + 0.16
        );
        // Perched gracefully on top-left hero lily just like 09_hamko_bfly.jpg!
        vec3 perchPos = vec3(-0.16, 0.64, 0.26);
        vec3 bCenter = mix(flightPos, perchPos, perchFactor);
        bCenter.y += (1.0 - bAppear) * 0.65;

        float heading = mix(orbitAng + 1.57, -0.35 + 0.18 * sin(uTime * 0.5), perchFactor);
        float bank = mix(0.24 * cos(orbitAng), 0.36, perchFactor);
        mat3 mB = rotY(heading) * rotX(bank);
        pos = bCenter + mB * pos;
        nrm = mB * nrm;
    } else {
        // Gentle botanical breathing sway + audio bass bloom
        float h = clamp((pos.y + 0.95) * 0.56, 0.0, 1.15);
        pos.x += sin(uTime * 0.95 + seed * 6.28 + pos.y * 1.6) * 0.010 * h * h;
        pos.z += cos(uTime * 0.80 + seed * 4.1) * 0.008 * h * h;
        if (partType > 1.5 && partType < 3.5) {
            pos += nrm * (uAudioBass * 0.018);
        }
    }

    // Smooth 360° turntable showcase + inviting tilt so the lush lily/rose dome shines!
    float turnAng = uTime * uTurnSpeed * 0.48;
    float tiltPitch = 0.34 + 0.05 * sin(uTime * 0.36);
    mat3 mTurn = rotX(tiltPitch) * rotY(turnAng);
    vec3 worldPos = mTurn * pos;
    vec3 worldNrm = safeNorm(mTurn * nrm);

    if (uMouseActive > 0.01) {
        vec3 d = worldPos - uMouseWorld;
        float dist = length(d.xy);
        if (dist < 0.45 && dist > 0.001) {
            float f = pow(1.0 - dist / 0.45, 2.0) * 0.09 * uMouseActive;
            worldPos.xy += normalize(d.xy) * f;
            worldPos.z += f * 0.30;
        }
    }

    vColor = aColor;
    vNormal = worldNrm;
    vWorldPos = worldPos;
    vOrder = order;
    vAO = ao;
    vPartType = partType;
    vSeed = seed;

    gl_Position = uMVP * vec4(worldPos, 1.0);
}
