#version 330 core

layout(location = 0) in vec4 aSeed; // x: angle, y: radiusJitter, z: phase, w: size

uniform float uTime;
uniform float uBurnProg;
uniform float uSparkAmount;
uniform vec2 uResolution;
uniform float uAudioBass;

out float vHeat;
out float vAlpha;

void main() {
    // Active ember sparks erupt right off the expanding burning ring and float upward!
    float burnActivity = sin(clamp(uBurnProg, 0.0, 1.0) * 3.14159265);
    float life = fract(aSeed.z + uTime * (0.48 + aSeed.y * 0.45));

    // Spawn near the active fire ring radius
    float ringR = clamp(uBurnProg * 0.56 - 0.04, 0.02, 0.52) + (aSeed.y - 0.5) * 0.14;
    float ang = aSeed.x + sin(uTime * 1.4 + aSeed.z * 6.283) * 0.35;

    vec2 spawn = vec2(0.50, 0.48) + vec2(cos(ang) * ringR * 0.85, sin(ang) * ringR * 0.68);
    // Buoyant rising ember drift + curl turbulence
    vec2 drift = vec2(
        sin(life * 8.0 + aSeed.x * 3.0) * 0.045 * life,
        life * (0.20 + aSeed.y * 0.16)
    );
    vec2 uv = spawn + drift;
    vec2 ndc = uv * 2.0 - 1.0;

    gl_Position = vec4(ndc, 0.0, 1.0);

    float fade = sin(life * 3.14159265) * burnActivity * clamp(uSparkAmount, 0.0, 1.8);
    float resScale = clamp(min(uResolution.x, uResolution.y) / 900.0, 0.55, 2.2);
    gl_PointSize = max(0.0, aSeed.w * (4.8 + uAudioBass * 3.5) * resScale * (0.45 + 0.75 * fade));

    vHeat = clamp(1.0 - life * 0.75 + uAudioBass * 0.25, 0.0, 1.0);
    vAlpha = fade;
}
