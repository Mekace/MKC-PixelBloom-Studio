#version 330 core

uniform sampler2D uImage;
uniform vec2 uDirection;
uniform float uSpread;

in vec2 vUv;
out vec4 fragColor;

void main() {
    vec2 texelSize = (1.0 / vec2(textureSize(uImage, 0))) * uSpread;

    // 9-tap doğrusal örneklemeli ayrıştırılabilir Gaussian bulanıklaştırma
    vec3 result = texture(uImage, vUv).rgb * 0.2270270270;

    vec2 off1 = uDirection * texelSize * 1.3846153846;
    vec2 off2 = uDirection * texelSize * 3.2307692308;

    result += texture(uImage, vUv + off1).rgb * 0.3162162162;
    result += texture(uImage, vUv - off1).rgb * 0.3162162162;
    result += texture(uImage, vUv + off2).rgb * 0.0702702703;
    result += texture(uImage, vUv - off2).rgb * 0.0702702703;

    fragColor = vec4(result, 1.0);
}
