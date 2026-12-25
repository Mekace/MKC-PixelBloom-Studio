#version 330 core

layout(location = 0) in vec2 aUV;

uniform mat4 uMVP;
uniform mat4 uTourMatrix;
uniform sampler2D uImageTex;
uniform sampler2D uDepthTex;
uniform vec2 uWorldHalfSize;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;
uniform int uBreathMode;
uniform float uBloomSpeed;
uniform float uDepthScale;
uniform vec3 uMouseWorld;
uniform float uMouseActive;
uniform float uAudioBass;

out vec2 vUV;
out float vReveal;
out float vDepth;

void main() {
    vec4 tex = texture(uImageTex, aUV);
    float depth = texture(uDepthTex, aUV).r;

    // 5 Cinematic Intro Modes reveal curve
    float reveal = 1.0;
    if (uIntro < 0.999) {
        if (uIntroMode == 1) {
            // Bottom-up bloom growth
            float wave = aUV.y - 0.06 * sin(aUV.x * 8.0);
            reveal = smoothstep(wave - 0.16, wave + 0.06, uIntro * 1.18 - 0.08);
        } else if (uIntroMode == 2) {
            // Horizontal sweep
            reveal = smoothstep(aUV.x - 0.18, aUV.x + 0.06, uIntro * 1.20 - 0.08);
        } else if (uIntroMode == 3) {
            // Center radial bloom
            float d = length((aUV - 0.5) * 2.0);
            reveal = smoothstep(d - 0.22, d + 0.06, uIntro * 1.48 - 0.08);
        } else if (uIntroMode == 4) {
            // Luminance crystallization
            float invL = 1.0 - depth;
            reveal = smoothstep(invL - 0.20, invL + 0.06, uIntro * 1.22 - 0.08);
        } else {
            // Classic cosmic gather
            reveal = smoothstep(0.0, 0.75, uIntro);
        }
    }

    vec2 xy = (aUV * 2.0 - 1.0) * uWorldHalfSize;
    float t = uTime * (0.75 + uBloomSpeed * 0.55);

    if (uBreathMode == 1) {
        // Video #1 (ascii.verse): slow hypnotic radial breathing swell + gentle upper-body tilt
        float br = 0.5 - 0.5 * cos(t * 1.15);
        float sc = 1.0 + (0.026 + uAudioBass * 0.03) * br;
        vec2 pivot = vec2(0.0, -uWorldHalfSize.y * 0.10);
        vec2 rel = (xy - pivot) * sc;
        // Subtle tilt on upper part of subject as it inhales
        float upper = smoothstep(0.28, 0.88, aUV.y);
        float ang = -0.026 * br * upper;
        float ca = cos(ang), sa = sin(ang);
        rel = vec2(rel.x * ca - rel.y * sa, rel.x * sa + rel.y * ca);
        xy = pivot + rel;
    }

    // Sculpted 3D depth relief + organic breathing wave
    float waveZ = sin(xy.x * 3.4 + t * 1.15) * cos(xy.y * 3.0 - t * 0.90) * 0.055 * (0.5 + uDepthScale * 0.5);
    float depthFactor = (uBreathMode == 1) ? 0.22 : 0.65;
    float z = (depth - 0.35) * uDepthScale * depthFactor * reveal + waveZ * tex.a * (uBreathMode == 1 ? 0.35 : 1.0);
    z += uAudioBass * 0.12 * depth;

    vec3 pos = vec3(xy, z);

    // Classic gather displacement when introMode == 0
    if (uIntroMode == 0 && uIntro < 0.999) {
        float scatter = pow(1.0 - uIntro, 2.2);
        vec2 dir = normalize(xy + vec2(0.0001));
        pos.xy += dir * scatter * (0.45 + 0.35 * sin(aUV.x * 19.0 + aUV.y * 13.0));
        pos.z -= scatter * 0.75;
    }

    // Cursor 3D ripple
    if (uMouseActive > 0.01) {
        vec2 d = pos.xy - uMouseWorld.xy;
        float dist = length(d);
        if (dist < 0.45 && dist > 0.001) {
            float f = pow(1.0 - dist / 0.45, 2.0) * uMouseActive;
            pos.xy += normalize(d) * f * 0.08;
            pos.z += f * 0.16;
        }
    }

    vUV = aUV;
    vReveal = reveal;
    vDepth = depth;

    gl_Position = uMVP * (uTourMatrix * vec4(pos, 1.0));
}
