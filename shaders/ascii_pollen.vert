#version 330 core

layout(location = 0) in vec3 aBasePos;
layout(location = 1) in vec4 aSeed; // x: phase, y: speed, z: size, w: colorMix

uniform mat4 uMVP;
uniform mat4 uTourMatrix;
uniform float uTime;
uniform float uIntro;
uniform float uBloomSpeed;
uniform float uPollenAmount;
uniform vec2 uResolution;
uniform float uAudioBass;
uniform float uAudioTreble;

out float vAlpha;
out float vColorMix;

void main() {
    float t = uTime * (0.45 + uBloomSpeed * 0.40) * aSeed.y;
    float phase = aSeed.x;

    // Lazy 3D drifting firefly / pollen motion
    vec3 p = aBasePos;
    p.x += sin(t * 0.9 + phase) * 0.14 + cos(t * 0.45 + phase * 1.7) * 0.07;
    p.y += mod(aBasePos.y + uTime * 0.045 * aSeed.y + 1.35, 2.70) - 1.35 - aBasePos.y;
    p.z += cos(t * 0.8 + phase * 1.3) * 0.14;

    vec4 toured = uTourMatrix * vec4(p, 1.0);
    vec4 clip = uMVP * toured;
    gl_Position = clip;

    // Gentle twinkle + fade in with intro
    float twinkle = 0.48 + 0.52 * sin(uTime * (1.8 + aSeed.y * 2.2) + phase * 3.1);
    float introVis = smoothstep(0.02, 0.35, uIntro);
    float distScale = clamp(2.6 / max(clip.w, 0.45), 0.45, 2.2);

    float resScale = clamp(min(uResolution.x, uResolution.y) / 900.0, 0.55, 2.2);
    float ptSize = aSeed.z * (4.2 + uAudioTreble * 3.2) * distScale * resScale * clamp(uPollenAmount, 0.0, 1.6);

    gl_PointSize = max(ptSize, 0.0);
    vAlpha = twinkle * introVis * clamp(uPollenAmount, 0.0, 1.4) * (0.65 + uAudioBass * 0.35);
    vColorMix = aSeed.w;
}
