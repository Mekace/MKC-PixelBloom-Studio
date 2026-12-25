#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aDir;   // surface normal (for solid flowers) OR ribbon cross-vector (for silk ribbons)
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec4 aMeta;  // x: uAlong/order, y: phase/crossV, z: ao/widthFactor, w: kind (0=solid flower, 1=silk ribbon)

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform float uThreadSpeed;
uniform float uThreadSwing;
uniform float uThreadGlow;
uniform float uTurnSpeed;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uAudioBass;
uniform float uAudioMid;

out vec3 vColor;
out vec3 vNormal;
out vec3 vWorldPos;
out float vOrder;
out float vCross;
out float vAO;
out float vKind;
out float vGlow;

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
    float u = aMeta.x;
    float p2 = aMeta.y;
    float p3 = aMeta.z;
    float kind = aMeta.w;

    vec3 pos = aPos;
    vec3 nrm = safeNorm(aDir);
    float order = u;
    float crossV = 0.0;
    float ao = p3;
    float glow = 1.0;

    if (kind < 0.5) {
        // --- SOLID VELVETY 3D PEONY / GARDEN-ROSE BLOOMS & STEMS ---
        float h = clamp((pos.y + 1.05) * 0.54, 0.0, 1.2);
        pos.x += sin(uTime * 0.78 + p2 + pos.y * 1.4) * 0.016 * h * h;
        pos.z += cos(uTime * 0.65 + p2 * 1.3) * 0.012 * h * h;
        pos += nrm * (uAudioBass * 0.016);
    } else {
        // --- CONTINUOUS CURLING TRANSLUCENT SILK LIGHT RIBBONS (08_threads_hero.jpg!) ---
        // aDir encodes ribbon normal/cross offset direction; p2 = cross [-1..+1]; p3 = phase
        crossV = p2;
        float phase = p3;
        float t = uTime * (0.55 + uThreadSpeed * 0.55);
        float swing = uThreadSwing * (1.0 + uAudioMid * 0.35);

        // Gentle hypnotic silk breathing undulation hugging the flowers
        float swayX = sin(u * 4.5 - t * 1.15 + phase) * 0.036 * swing * sin(u * 3.14159);
        float swayY = cos(u * 3.6 - t * 0.90 + phase * 1.4) * 0.028 * swing * sin(u * 3.14159);
        float swayZ = sin(u * 5.0 - t * 1.05 + phase * 0.8) * 0.025 * swing * sin(u * 3.14159);
        pos += vec3(swayX, swayY, swayZ);

        // Traveling silky luminous shimmer along each curling ribbon
        float pulse = 0.65 + 0.55 * pow(0.5 + 0.5 * sin(u * 6.5 - t * 2.1 + phase * 2.0), 2.0);
        float taperEnds = smoothstep(0.0, 0.14, u) * smoothstep(1.0, 0.82, u);
        glow = pulse * taperEnds * uThreadGlow * (1.0 + uAudioBass * 0.35);
        order = u;
        ao = 1.0;
    }

    // Gentle romantic pendulum sway (or 360° turn if slider > 1.25)
    float turnAng = (uTurnSpeed <= 1.25)
        ? sin(uTime * 0.36 * max(uTurnSpeed, 0.05)) * 0.34 * uTurnSpeed
        : uTime * (uTurnSpeed - 0.95) * 0.52;
    mat3 mTurn = rotX(0.10) * rotY(turnAng);
    vec3 worldPos = mTurn * pos;
    vec3 worldNrm = safeNorm(mTurn * nrm);

    if (uMouseActive > 0.01) {
        vec3 d = worldPos - uMouseWorld;
        float dist = length(d.xy);
        if (dist < 0.45 && dist > 0.001) {
            float f = pow(1.0 - dist / 0.45, 2.0) * (kind > 0.5 ? 0.14 : 0.08) * uMouseActive;
            worldPos.xy += normalize(d.xy) * f;
            worldPos.z += f * 0.28;
        }
    }

    vColor = aColor;
    vNormal = worldNrm;
    vWorldPos = worldPos;
    vOrder = order;
    vCross = crossV;
    vAO = ao;
    vKind = kind;
    vGlow = glow;

    gl_Position = uMVP * vec4(worldPos, 1.0);
}
