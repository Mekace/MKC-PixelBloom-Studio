#version 330 core

uniform sampler2D uSceneTex;
uniform sampler2D uBloomTex;
uniform float uBloomIntensity;
uniform float uExposure;
uniform float uTransparentMode;   // 0.0 = saf siyah #000000, 1.0 = RGBA şeffaf alfa
uniform float uShowCheckerboard;  // 1.0 = canlı önizlemede dama deseni, 0.0 = gerçek şeffaf PNG çıktısı

in vec2 vUv;
out vec4 fragColor;

// ACES Filmic ton haritalama — canlı parlak renkleri doygun korur
vec3 acesFilm(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec4 sceneSample = texture(uSceneTex, vUv);
    vec3 bloom = texture(uBloomTex, vUv).rgb;

    vec3 hdr = sceneSample.rgb + bloom * uBloomIntensity;
    hdr *= uExposure;

    vec3 mapped = acesFilm(hdr);
    mapped = pow(mapped, vec3(1.0 / 1.12));

    if (uTransparentMode < 0.5) {
        // Saf siyah arka planı koru (#000000)
        fragColor = vec4(mapped, 1.0);
        return;
    }

    // Şeffaf Alpha (RGBA) çıktısı: sahne alfası + bloom ışıltı alfasını temiz şekilde koru
    float bloomPeak = max(max(bloom.r, bloom.g), bloom.b) * uBloomIntensity * uExposure;
    float bloomAlpha = clamp(pow(clamp(bloomPeak * 1.45, 0.0, 1.0), 0.78), 0.0, 1.0);
    float lumAlpha = clamp(max(max(mapped.r, mapped.g), mapped.b) * 1.15, 0.0, 1.0);
    float outAlpha = clamp(max(max(sceneSample.a, bloomAlpha), lumAlpha * 0.85), 0.0, 1.0);

    // Video editörlerinde koyu hale bırakmamak için yumuşak düz (straight) RGB geri kazanımı
    vec3 straightRgb = outAlpha > 0.004
        ? clamp(mapped / pow(outAlpha, 0.72), 0.0, 1.0)
        : vec3(0.0);

    if (uShowCheckerboard > 0.5) {
        vec2 cell = floor(gl_FragCoord.xy / 14.0);
        float chk = mod(cell.x + cell.y, 2.0);
        vec3 bg = mix(vec3(0.065, 0.072, 0.092), vec3(0.105, 0.115, 0.142), chk);
        vec3 comp = mix(bg, straightRgb, outAlpha);
        fragColor = vec4(comp, 1.0);
        return;
    }

    fragColor = vec4(straightRgb, outAlpha);
}
