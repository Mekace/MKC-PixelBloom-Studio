#version 330 core

uniform sampler2D uSceneTex;
uniform float uThreshold;
uniform float uKnee;

in vec2 vUv;
out vec4 fragColor;

void main() {
    vec3 color = texture(uSceneTex, vUv).rgb;
    if (any(isnan(color)) || any(isinf(color))) {
        color = vec3(0.0);
    }
    color = clamp(color, vec3(0.0), vec3(12.0));
    float brightness = max(max(color.r, color.g), color.b);

    // Yumuşak diz (soft-knee) HDR parlaklık eşiği
    float knee = max(uThreshold * uKnee, 0.0001);
    float soft = brightness - uThreshold + knee;
    soft = clamp(soft, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 0.00001);

    float contrib = max(soft, brightness - uThreshold) / max(brightness, 0.0001);
    vec3 result = color * max(contrib, 0.0);

    fragColor = vec4(result, 1.0);
}
