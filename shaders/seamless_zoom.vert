#version 330 core

// Pass 0 (3D Tunnel Layer): aPos = grid UV (0..1, 0..1, 0)
// Pass 1 (3D Dispersion Particles): aPos = (u, v, depth), aColor = rgb, aRandom = rand4
// Pass 2 (Color Bridge / Portal Marker): aPos = fullscreen NDC (-1..1, -1..1, 0)
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec4 aRandom;

uniform int uPassMode;           // 0 = 3D tunnel layer, 1 = 3D dispersion particles, 2 = bridge/marker
uniform mat4 uTunnelMVP;         // 3D perspective + user orbit matrix
uniform float uViewAspect;       // viewport width / height
uniform float uLayerDepth;       // layer distance along -Z in camera-aligned space (> 0)
uniform vec2 uLayerCenter;       // layer center offset (x, y) in 3D space
uniform float uLayerOverscan;    // subtle overscan (>= 1.0) so roll/orbit never exposes corners
uniform float uReliefScale;      // depth-map Z relief strength
uniform sampler2D uDepthTex;
uniform float uImgAspect;        // texture width / height

// Particle dispersion uniforms (Pass 1)
uniform float uZoomProgress;     // exponential zoom [0..1]
uniform vec2 uPortalScreenUv;    // portal in viewport-cover UV [0..1]
uniform vec2 uPortalProjNdc;     // projected portal NDC (-1..1)
uniform float uDispersionAmt;    // particle strength
uniform float uTime;
uniform vec2 uResolution;
uniform float uAudioBass;

out vec2 vGridUv;
out vec2 vTexUv;
out vec2 vNdc;
out vec3 vColor;
out float vAlpha;
out float vSpeed;

vec2 coverFitUv(vec2 screenUv, float viewAspect, float imgAspect) {
    vec2 uv = screenUv;
    float va = max(viewAspect, 0.05);
    float ia = max(imgAspect, 0.05);
    if (ia > va) {
        float scale = va / ia;
        uv.x = 0.5 + (screenUv.x - 0.5) * scale;
    } else {
        float scale = ia / va;
        uv.y = 0.5 + (screenUv.y - 0.5) * scale;
    }
    return uv;
}

void main() {
    if (uPassMode == 0) {
        // --- PASS 0: 3D Z-Axis Tunnel Photo Layer ---
        vec2 guv = aPos.xy;
        vec2 texUv = coverFitUv(guv, uViewAspect, uImgAspect);

        // Pin outer border vertices flush to the frame so Z-relief never pulls borders inward
        float borderMin = min(min(guv.x, 1.0 - guv.x), min(guv.y, 1.0 - guv.y));
        float edgePin = smoothstep(0.0, 0.16, borderMin);
        float d = texture(uDepthTex, clamp(texUv, 0.002, 0.998)).r;
        float relief = (d - 0.5) * uReliefScale * edgePin;

        float os = max(1.0, uLayerOverscan);
        vec3 worldPos = vec3(
            uLayerCenter.x + (guv.x * 2.0 - 1.0) * uViewAspect * os,
            uLayerCenter.y + (guv.y * 2.0 - 1.0) * os,
            -uLayerDepth + relief
        );

        vec4 clipPos = uTunnelMVP * vec4(worldPos, 1.0);
        gl_Position = clipPos;
        vGridUv = guv;
        vTexUv = texUv;
        vNdc = clipPos.xy / max(abs(clipPos.w), 1e-4);
        vColor = vec3(1.0);
        vAlpha = 1.0;
        vSpeed = 0.0;
        return;
    }

    if (uPassMode == 1) {
        // --- PASS 1: 3D Portal Dispersion Particles ---
        vec2 guv = aPos.xy;
        float depthVal = aPos.z;
        vec2 deltaUv = (guv - uPortalScreenUv) * vec2(uViewAspect, 1.0);
        float dist = length(deltaUv);
        vec2 dir = dist > 1e-4 ? (deltaUv / dist) : vec2(cos(aRandom.x * 6.28318), sin(aRandom.x * 6.28318));
        vec2 perp = vec2(-dir.y, dir.x);

        // Activation wave radiates outward from the opening portal ring
        float activeWindow = smoothstep(0.10, 0.34, uZoomProgress) * (1.0 - smoothstep(0.88, 0.995, uZoomProgress));
        float waveStart = 0.08 + dist * 0.44 + (aRandom.y - 0.5) * 0.14;
        float burst = clamp((uZoomProgress - waveStart) / 0.44, 0.0, 1.0);
        float burstEase = burst * burst * (3.0 - 2.0 * burst);

        float radialPush = burstEase * (0.42 + 1.55 * aRandom.x) * (0.75 + 0.55 * uDispersionAmt);
        float swirl = sin(uTime * 2.6 + aRandom.z * 6.28318) * 0.09 * burstEase;
        float zForward = burstEase * (0.60 + 1.15 * aRandom.w) * uLayerDepth * 0.85;

        vec3 worldPos = vec3(
            uLayerCenter.x + (guv.x * 2.0 - 1.0) * uViewAspect + dir.x * radialPush + perp.x * swirl,
            uLayerCenter.y + (guv.y * 2.0 - 1.0) + dir.y * radialPush + perp.y * swirl,
            -uLayerDepth + (depthVal - 0.5) * 0.14 + zForward
        );

        vec4 clipPos = uTunnelMVP * vec4(worldPos, 1.0);
        gl_Position = clipPos;
        vGridUv = guv;
        vTexUv = coverFitUv(guv, uViewAspect, uImgAspect);
        vNdc = clipPos.xy / max(abs(clipPos.w), 1e-4);
        vColor = aColor;

        float ringMask = smoothstep(0.0, 0.16, burst) * (1.0 - smoothstep(0.58, 1.0, burst));
        float nearFade = smoothstep(0.08, 0.34, clipPos.w);
        vAlpha = ringMask * activeWindow * nearFade * clamp(uDispersionAmt, 0.0, 1.5);
        vSpeed = burstEase;

        float resScale = clamp(uResolution.y / 900.0, 0.65, 2.2);
        float depthSize = clamp(2.3 / max(clipPos.w, 0.24), 0.55, 4.8);
        float basePt = (2.6 + 3.8 * aRandom.z) * (1.0 + 0.65 * burstEase + 0.25 * uAudioBass);
        gl_PointSize = clamp(basePt * depthSize * resScale * (vAlpha > 0.01 ? 1.0 : 0.0), 0.0, 30.0);
        return;
    }

    // --- PASS 2: Fullscreen Color Bridge Veil & Optional Manual Portal Reticle ---
    gl_Position = vec4(aPos.xy, 0.0, 1.0);
    vGridUv = aPos.xy * 0.5 + 0.5;
    vTexUv = vGridUv;
    vNdc = aPos.xy;
    vColor = vec3(1.0);
    vAlpha = 1.0;
    vSpeed = 0.0;
}
