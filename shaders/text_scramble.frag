#version 330 core

in vec2 vAtlasUv;
in vec2 vLocalUv;
in vec3 vColor;
in float vAlpha;
in float vLockFlash;
in float vIsCursor;
in float vScrambled;

uniform sampler2D uAtlasTex;
uniform float uTime;
uniform float uBrightness;
uniform float uScanlines;    // 0.0 = kapalı, 1.0 = minimal CRT scanline
uniform float uAudioBass;

out vec4 fragColor;

void main() {
    if (vAlpha < 0.004) {
        discard;
    }

    float mask;
    if (vIsCursor > 0.5) {
        // Keskin ama hafif yumuşak kenarlı terminal blok imleci
        vec2 edge = smoothstep(0.0, 0.14, vLocalUv) * smoothstep(0.0, 0.14, 1.0 - vLocalUv);
        mask = edge.x * edge.y;
    } else {
        mask = texture(uAtlasTex, vAtlasUv).r;
    }

    if (mask < 0.015) {
        discard;
    }

    // Minimal CRT tarama çizgileri (isteğe bağlı)
    float scan = 1.0;
    if (uScanlines > 0.01) {
        float wave = 0.5 + 0.5 * sin(gl_FragCoord.y * 1.85 + uTime * 3.0);
        scan = mix(1.0, 0.78 + 0.22 * wave, clamp(uScanlines, 0.0, 1.0));
    }

    // Çözülürken hafif terminal/fosfor vurgusu, kilitlendiğinde parlak anlık flaş
    vec3 col = vColor;
    if (vScrambled > 0.5) {
        col = mix(col, col * 1.25 + vec3(0.06, 0.14, 0.10), 0.35);
    }
    col = mix(col, vec3(1.0, 0.97, 0.92), clamp(vLockFlash * 0.65, 0.0, 0.65));

    float energy = uBrightness * scan * (1.05 + 0.55 * vLockFlash + 0.18 * uAudioBass);
    float outAlpha = clamp(mask * vAlpha, 0.0, 1.0);
    fragColor = vec4(col * energy * outAlpha, outAlpha);
}
