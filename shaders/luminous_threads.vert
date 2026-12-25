#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aDir;   // tangent or surface normal
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec4 aMeta;  // x: uAlong [0..1] or order, y: phase, z: sizeMul, w: kind (0=flower, 1=thread, 2=spark)

uniform mat4 uMVP;
uniform float uTime;
uniform float uIntro;
uniform float uThreadSpeed;
uniform float uThreadSwing;
uniform float uThreadGlow;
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
    float phase = aMeta.y;
    float sizeMul = aMeta.z;
    float kind = aMeta.w;

    vec3 pos = aPos;
    vec3 nrm = safeNorm(aDir);
    float vis = 1.0;
    float glow = 1.0;

    if (kind < 0.5) {
        // --- 3D RUFFLED SCULPTED BLOSSOMS & STEMS ---
        float p = clamp((uIntro - u * 0.35) / 0.40, 0.0, 1.0);
        float ease = 1.0 - pow(1.0 - p, 2.8);
        vis = smoothstep(0.0, 0.22, p);

        if (ease < 0.999) {
            float inv = 1.0 - ease;
            pos = rotY(inv * 1.8) * pos + vec3(0.0, -inv * 0.22, 0.0);
        }

        // Delicate underwater-like botanical sway
        float h = clamp((pos.y + 0.95) * 0.58, 0.0, 1.2);
        pos.x += sin(uTime * 0.85 + phase + pos.y * 1.6) * 0.024 * h * h;
        pos.z += cos(uTime * 0.70 + phase * 1.3) * 0.018 * h * h;
        pos += nrm * (uAudioBass * 0.018);
    } else if (kind < 1.5) {
        // --- FLOWING LUMINOUS SILK LIGHT-THREADS (Video #8 _strands / THREAD_SWING!) ---
        // Threads grow smoothly out along u [0..1] after flowers emerge!
        float threadStart = 0.22 + fract(phase * 0.159) * 0.32;
        float growProg = clamp((uIntro - threadStart) / 0.52, 0.0, 1.0);
        float tipMask = smoothstep(u - 0.08, u + 0.04, growProg * 1.08);

        // Undulating sinusoidal ribbon wave sweeping along the strand
        float t = uTime * (0.70 + uThreadSpeed * 0.75);
        float swing = uThreadSwing * (1.0 + uAudioMid * 0.45);
        float wave1 = sin(u * 5.4 - t * 1.45 + phase) * 0.14 * swing * u;
        float wave2 = cos(u * 3.8 - t * 1.05 + phase * 1.7) * 0.11 * swing * u;

        // Lateral displacement perpendicular to strand tangent
        vec3 side = normalize(cross(nrm, vec3(0.0, 0.0, 1.0)) + vec3(0.001, 0.002, 0.0));
        vec3 upv = normalize(cross(side, nrm) + vec3(0.0, 0.001, 0.0));
        pos += side * wave1 + upv * wave2;

        // Traveling luminous light pulse racing along every silk thread!
        float pulse = 0.68 + 0.72 * pow(0.5 + 0.5 * sin(u * 8.0 - t * 2.6 + phase * 2.3), 2.0);
        float endFade = smoothstep(0.0, 0.08, u) * smoothstep(1.0, 0.72, u);
        vis = tipMask * endFade * uThreadGlow;
        glow = pulse * (1.15 + uAudioBass * 0.50);
    } else {
        // --- FLOATING LUMINOUS SPARK MOTES ---
        float t = uTime * (0.55 + uThreadSpeed * 0.45);
        pos.x += sin(t * 0.9 + phase) * 0.12;
        pos.y += mod(aPos.y + uTime * 0.07 * (0.6 + u * 0.8) + 1.15, 2.30) - 1.15 - aPos.y;
        pos.z += cos(t * 0.75 + phase * 1.4) * 0.12;
        float tw = 0.45 + 0.55 * sin(uTime * 3.2 + phase * 4.0);
        vis = smoothstep(0.25, 0.75, uIntro) * tw * clamp(uThreadGlow, 0.0, 1.4);
        glow = 1.45 + uAudioMid * 0.55;
    }

    // Gentle orbital turn
    float turnAng = sin(uTime * 0.35 * uTurnSpeed) * 0.38 * clamp(uTurnSpeed, 0.0, 1.6);
    if (uTurnSpeed > 1.25) {
        turnAng = uTime * (uTurnSpeed - 1.0) * 0.55;
    }
    mat3 mTurn = rotX(0.10) * rotY(turnAng);
    vec3 worldPos = mTurn * pos;
    vec3 worldNrm = safeNorm(mTurn * nrm);

    if (uMouseActive > 0.01) {
        vec3 d = worldPos - uMouseWorld;
        float dist = length(d.xy);
        if (dist < 0.46 && dist > 0.001) {
            float f = pow(1.0 - dist / 0.46, 2.0) * (kind > 0.5 ? 0.22 : 0.09) * uMouseActive;
            worldPos.xy += normalize(d.xy) * f;
            worldPos.z += f * 0.35;
        }
    }

    vec4 clip = uMVP * vec4(worldPos, 1.0);
    gl_Position = clip;

    float resScale = clamp(min(uResolution.x, uResolution.y) / 900.0, 0.55, 2.2);
    float persp = clamp(2.80 / max(clip.w, 0.55), 0.55, 1.90);
    gl_PointSize = max(0.0, uPointSize * sizeMul * persp * resScale * (kind > 0.5 ? clamp(vis, 0.0, 1.2) : (0.65 + 0.35 * vis)));

    vColor = aColor;
    vNormal = worldNrm;
    vWorldPos = worldPos;
    vAlpha = vis;
    vKind = kind;
    vGlow = glow;
}
