#version 330 core

layout(location = 0) in vec3 aPosClosed;
layout(location = 1) in vec3 aPosOpen;
layout(location = 2) in vec3 aNrmClosed;
layout(location = 3) in vec3 aNrmOpen;
layout(location = 4) in vec3 aColor;
layout(location = 5) in vec4 aMeta; // x: order [0..1], y: partType (0=wrap/bow/leaf, 1=petal, 2=stamen), z: flowerDelay, w: ao

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform float uBloomAmount;
uniform float uTurnSpeed;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uAudioBass;

out vec3 vColor;
out vec3 vNormal;
out vec3 vWorldPos;
out float vOrder;
out float vAO;
out float vPartType;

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
    float ao = aMeta.w;

    // Phase 2 (uIntro 0.32..1.00): staggered closed-bud -> wide open tulip blooming morph!
    float bloomStart = 0.28 + delay * 0.26;
    float bloomP = clamp((uIntro - bloomStart) / max(1.0 - bloomStart, 0.25), 0.0, 1.0);
    float bloomEase = 1.0 - pow(1.0 - bloomP, 2.3);

    float breath = (0.045 * sin(uTime * 1.10 + delay * 8.5) + uAudioBass * 0.14) * bloomEase;
    float openT = clamp(bloomEase * uBloomAmount + breath, 0.0, 1.15);

    vec3 pos = mix(aPosClosed, aPosOpen, openT);
    vec3 nrm = safeNorm(mix(aNrmClosed, aNrmOpen, clamp(openT, 0.0, 1.0)));

    // Gentle breeze anchored at bouquet waist
    float hFactor = clamp((pos.y + 0.55) * 0.65, 0.0, 1.2);
    pos.x += sin(uTime * 0.90 + delay * 5.0 + pos.y * 1.5) * 0.011 * hFactor * hFactor;
    pos.z += cos(uTime * 0.78 + delay * 3.8) * 0.008 * hFactor * hFactor;

    // Smooth 3D turntable or gentle romantic sway (just like 07_tulip!)
    float turnAng = (uTurnSpeed <= 1.15)
        ? sin(uTime * 0.42 * max(uTurnSpeed, 0.05)) * 0.42 * uTurnSpeed
        : uTime * (uTurnSpeed - 0.85) * 0.55;
    float tiltPitch = 0.18 + 0.04 * sin(uTime * 0.35);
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

    gl_Position = uMVP * vec4(worldPos, 1.0);
}
