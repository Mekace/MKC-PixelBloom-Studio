#version 330 core

layout(location = 0) in vec2 aSparkUv;
layout(location = 1) in vec4 aRandom;

uniform mat4 uMVP;
uniform sampler2D uImageTex;
uniform sampler2D uDepthTex;
uniform vec2 uWorldHalfSize;
uniform vec2 uResolution;
uniform float uTime;
uniform float uIntro;
uniform int uIntroMode;
uniform float uDepthScale;
uniform float uSmokeSpeed;
uniform float uSparkAmount;
uniform float uAudioTreble;

out vec3 vColor;
out float vAlpha;
out float vTwinkle;

void main() {
    vec4 img = texture(uImageTex, aSparkUv);
    if (img.a < 0.10 || uSparkAmount <= 0.01) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        vAlpha = 0.0;
        return;
    }

    float depth = texture(uDepthTex, aSparkUv).r - 0.5;
    float t = uTime * uSmokeSpeed;

    // Yukarı doğru süzülen ince kristal kıvılcımlar ve duman tozları
    float life = fract(t * (0.14 + aRandom.x * 0.18) + aRandom.y);
    float fadeLife = sin(life * 3.14159265);

    vec2 baseXY = (aSparkUv * 2.0 - 1.0) * uWorldHalfSize;
    vec3 pos = vec3(
        baseXY.x + sin(t * 1.4 + aRandom.z * 6.283) * 0.055 * life,
        baseXY.y + life * (0.14 + aRandom.w * 0.18),
        depth * uDepthScale + 0.05 + (aRandom.z - 0.5) * 0.18
    );

    float introFade = 1.0;
    if (uIntro < 0.999) {
        if (uIntroMode == 1) {
            introFade = smoothstep(aSparkUv.y - 0.15, aSparkUv.y + 0.05, uIntro * 1.15);
        } else {
            introFade = smoothstep(0.15, 0.90, uIntro);
        }
    }

    vec4 clipPos = uMVP * vec4(pos, 1.0);
    gl_Position = clipPos;

    float resScale = uResolution.y / 860.0;
    float perspScale = 2.7 / max(clipPos.w, 0.35);
    float twinkle = pow(0.5 + 0.5 * sin(uTime * (3.5 + aRandom.x * 4.0) + aRandom.y * 6.283), 2.5);

    float ptSize = (4.5 + 7.5 * aRandom.w) * resScale * perspScale * (0.55 + 0.65 * twinkle) * fadeLife;
    gl_PointSize = clamp(ptSize, 1.5, 28.0);

    vec3 sparkTint = mix(img.rgb * 1.4, vec3(1.0, 0.92, 0.96), 0.50);
    vColor = sparkTint * uSparkAmount * (0.75 + 0.95 * twinkle + uAudioTreble * 0.85);
    vAlpha = img.a * fadeLife * introFade;
    vTwinkle = twinkle;
}
