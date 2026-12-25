#version 330 core

in vec2 vUv;

uniform sampler2D uCurrentTex;
uniform sampler2D uPrevTrailTex;
uniform float uTrailDecay;

out vec4 fragColor;

void main() {
    vec3 curr = texture(uCurrentTex, vUv).rgb;
    vec3 prev = texture(uPrevTrailTex, vUv).rgb * uTrailDecay;

    // Peak-hold phosphor trail (matches BLEND_MAX + smooth fade from reference)
    vec3 merged = max(curr, prev * 0.92) + curr * 0.08;
    fragColor = vec4(merged, 1.0);
}
