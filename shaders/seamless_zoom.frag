#version 330 core

in vec2 vGridUv;
in vec2 vTexUv;
in vec2 vNdc;
in vec3 vColor;
in float vAlpha;
in float vSpeed;

uniform int uPassMode;           // 0 = 3D tunnel layer, 1 = 3D particles, 2 = bridge/marker
uniform int uLayerRole;          // 0 = Front (A), 1 = Emerging (B), 2 = Deep (C)
uniform sampler2D uImageTex;
uniform float uViewAspect;
uniform float uImgAspect;
uniform float uZoomProgress;     // exponential zoom [0..1]
uniform float uNextScale;        // emerging layer B screen half-height = exp(D*(u-1)) in NDC [0..1]
uniform vec2 uPortalScreenUv;    // portal in layer A's grid UV [0..1]
uniform vec2 uPortalProjNdc;     // projected portal position in screen NDC [-1..1]
uniform float uRadialBlur;       // radial motion blur strength
uniform float uBloomBridge;      // color bridge glow strength
uniform vec3 uBridgeColor;       // CIELAB-matched chromatic bridge RGB
uniform float uTime;
uniform float uAudioBass;
uniform float uShowPortalMarker; // 1.0 only in interactive manual preview, 0.0 in export
uniform float uIsManualPortal;   // 1.0 if manually overridden, 0.0 if auto

out vec4 fragColor;

vec3 sampleRadialBlur(vec2 texUv, vec2 blurDirUv, float strength) {
    if (strength <= 0.0004) {
        return texture(uImageTex, clamp(texUv, 0.001, 0.999)).rgb;
    }
    const int TAPS = 12;
    vec3 acc = vec3(0.0);
    float wSum = 0.0;
    for (int i = 0; i < TAPS; ++i) {
        float f = (float(i) / float(TAPS - 1)) - 0.35;
        float w = 1.0 - 0.50 * abs(f);
        vec2 sampleUv = clamp(texUv + blurDirUv * (f * strength), 0.001, 0.999);
        acc += texture(uImageTex, sampleUv).rgb * w;
        wSum += w;
    }
    return acc / max(wSum, 1e-4);
}

void main() {
    if (uPassMode == 0) {
        // --- PASS 0: 3D Tunnel Layer Rendering ---
        float rush = sin(3.14159265 * clamp(uZoomProgress, 0.0, 1.0));
        vec2 screenDelta = vNdc - uPortalProjNdc; // NDC half-height = 1.0
        vec2 aspectDelta = vec2(screenDelta.x * uViewAspect, screenDelta.y);
        float screenDist = length(aspectDelta);

        // Direction in texture UV space pointing radially from portal
        vec2 uvFromPortal = vGridUv - uPortalScreenUv;
        float uvDist = length(uvFromPortal);
        vec2 radialDirUv = uvDist > 1e-4 ? (uvFromPortal / uvDist) : vec2(0.0);
        float va = max(uViewAspect, 0.05);
        float ia = max(uImgAspect, 0.05);
        vec2 uvScale = ia > va ? vec2(va / ia, 1.0) : vec2(1.0, ia / va);
        vec2 texRadialDir = radialDirUv * uvScale;

        if (uLayerRole == 0) {
            // === FRONT LAYER (Photo A): Silky Lp-Superellipse Portal Opening STRICTLY Inside Photo B ===
            // In NDC space, Photo B covers [-uNextScale, +uNextScale] in BOTH x and y around uPortalProjNdc!
            vec2 q = max(abs(screenDelta), vec2(1e-5));
            float shapeBlend = smoothstep(0.45, 0.96, uZoomProgress);
            // Smooth Lp norm transitions organically from circle (p=2) to soft-corner frame (p=4.5) with zero hard corners
            float lp = mix(2.0, 4.5, shapeBlend);
            float portalDist = pow(pow(q.x, lp) + pow(q.y, lp), 1.0 / lp);

            float ang = atan(aspectDelta.y, aspectDelta.x);
            float organic = (0.036 * sin(ang * 5.0 + uTime * 2.1) + 0.020 * cos(ang * 8.0 - uTime * 1.5))
                            * uNextScale * (1.0 - shapeBlend);

            float openRamp = smoothstep(0.05, 0.28, uZoomProgress);
            // Lush silky feather strictly tucked inside uNextScale so Photo B backs every single opened pixel
            float feather = max(0.08, uNextScale * mix(0.42, 0.28, shapeBlend)) * openRamp;
            float rOpen = max(0.0, uNextScale * mix(0.76, 0.94, smoothstep(0.55, 0.98, uZoomProgress)) - feather * 0.52) * openRamp;

            float keepMask = mix(
                1.0,
                smoothstep(rOpen - feather, rOpen + feather, portalDist + organic),
                openRamp
            );
            // Fade outer residual rim smoothly as Photo B locks into 100% full screen
            float endFade = 1.0 - smoothstep(0.94, 0.998, uZoomProgress);
            float alpha = keepMask * endFade;
            if (alpha < 0.004) {
                discard;
            }

            // Soft outward dispersion stretch along the parting portal zone (zero hard outline, zero pixelation)
            float rimProximity = exp(-pow((portalDist - rOpen) / max(feather * 1.45, 0.08), 2.0));
            float dispersePull = rimProximity * 0.042 * openRamp * (1.0 - smoothstep(0.84, 1.0, uZoomProgress));
            vec2 dispUv = vTexUv - texRadialDir * dispersePull;

            // Radial Motion Blur accelerating toward the outer edges during zoom rush
            float edgeWeight = smoothstep(0.04, 0.95, screenDist);
            float blurStrength = uRadialBlur * (0.006 + 0.095 * pow(rush, 1.15)) * edgeWeight;
            vec3 col = sampleRadialBlur(dispUv, texRadialDir, blurStrength);

            // Subtle peripheral chromatic dispersion during peak velocity
            if (blurStrength > 0.010) {
                float ca = blurStrength * 0.16;
                float rCh = texture(uImageTex, clamp(dispUv + texRadialDir * ca, 0.001, 0.999)).r;
                float bCh = texture(uImageTex, clamp(dispUv - texRadialDir * ca, 0.001, 0.999)).b;
                col.r = mix(col.r, rCh, 0.35);
                col.b = mix(col.b, bCh, 0.35);
            }

            // Broad velvety Color Bridge glow woven seamlessly across the feathered handover zone
            float bridgeGlow = rimProximity * openRamp * (1.0 - smoothstep(0.86, 1.0, uZoomProgress))
                               * uBloomBridge * (0.42 + 0.18 * uAudioBass);
            col = mix(col, max(col, uBridgeColor * 1.15), clamp(bridgeGlow * 0.38, 0.0, 0.50));
            col += uBridgeColor * (bridgeGlow * 0.42);

            fragColor = vec4(col, alpha);
            return;
        }

        if (uLayerRole == 1) {
            // === EMERGING LAYER (Photo B): Sharpens Smoothly from Depth to 100% Crisp Full Frame ===
            float arrival = smoothstep(0.05, 0.88, uZoomProgress);
            float edgeWeight = smoothstep(0.12, 1.05, screenDist);
            float blurStrength = uRadialBlur * 0.070 * pow(rush, 1.25) * (1.0 - smoothstep(0.72, 0.96, uZoomProgress)) * edgeWeight;
            vec3 col = sampleRadialBlur(vTexUv, texRadialDir, blurStrength);

            // While deep inside A's portal, lightly harmonize with the CIELAB bridge hue, clearing cleanly to 0 before arrival
            float bridgeHarmonize = (1.0 - smoothstep(0.16, 0.78, uZoomProgress)) * clamp(uBloomBridge * 0.32, 0.0, 0.42);
            col = mix(col, uBridgeColor * 1.08, bridgeHarmonize);

            float brightnessLift = mix(0.88, 1.0, arrival);
            fragColor = vec4(col * brightnessLift, 1.0);
            return;
        }

        // === DEEP LAYER (Photo C): Subtle Deep Tunnel Layer ===
        vec3 colC = texture(uImageTex, clamp(vTexUv, 0.001, 0.999)).rgb;
        fragColor = vec4(colC * 0.82, 1.0);
        return;
    }

    if (uPassMode == 1) {
        // --- PASS 1: Glowing 3D Portal Dispersion Particles ---
        vec2 p = gl_PointCoord * 2.0 - 1.0;
        float r2 = dot(p, p);
        if (r2 > 1.0) {
            discard;
        }
        float core = exp(-r2 * 4.0);
        float halo = exp(-r2 * 1.55) * 0.52;
        float shape = core + halo;

        vec3 col = mix(vColor, uBridgeColor * 1.28, clamp(vSpeed * 0.55, 0.0, 0.65));
        col *= (1.05 + 0.75 * vSpeed + 0.30 * uAudioBass);
        float alpha = vAlpha * shape * 0.82;
        fragColor = vec4(col * alpha, alpha);
        return;
    }

    // --- PASS 2: Transition Color Bridge Bloom Veil + Interactive Manual Portal Marker ---
    vec2 d = vNdc - uPortalProjNdc;
    vec2 da = vec2(d.x * uViewAspect, d.y);
    float dist = length(da);

    // Brief silky chromatic bloom bridge peaking during handover (premultiplied additive: alpha=0)
    float bridgePulse = pow(sin(3.14159265 * smoothstep(0.16, 0.94, uZoomProgress)), 2.2);
    float ringDist = abs(length(d) - uNextScale * 0.82);
    float radialVeil = exp(-dist * dist * 1.9) * 0.48 + exp(-ringDist * ringDist * 14.0) * 0.52;
    vec3 glowRgb = uBridgeColor * (bridgePulse * radialVeil * uBloomBridge * (0.42 + 0.16 * uAudioBass));
    vec3 outRgb = glowRgb;
    float outAlpha = 0.0;

    // Subtle interactive target reticle ONLY in interactive manual portal mode (never exported)
    if (uShowPortalMarker > 0.5) {
        float pulse = 1.0 + 0.08 * sin(uTime * 5.0);
        float rOuter = 0.072 * pulse;
        float rInner = 0.014;
        float ring = smoothstep(0.0085, 0.0022, abs(dist - rOuter));
        float dotC = smoothstep(rInner, rInner * 0.45, dist);

        float crossH = smoothstep(0.0045, 0.0012, abs(da.y))
                       * smoothstep(rOuter + 0.008, rOuter + 0.016, abs(da.x))
                       * (1.0 - smoothstep(rOuter + 0.042, rOuter + 0.052, abs(da.x)));
        float crossV = smoothstep(0.0045, 0.0012, abs(da.x))
                       * smoothstep(rOuter + 0.008, rOuter + 0.016, abs(da.y))
                       * (1.0 - smoothstep(rOuter + 0.042, rOuter + 0.052, abs(da.y)));

        float reticle = clamp(ring * 0.92 + dotC * 0.95 + (crossH + crossV) * 0.82, 0.0, 1.0);
        float shadowRing = smoothstep(0.016, 0.005, abs(dist - rOuter)) * 0.48;
        float markerAlpha = clamp(max(reticle * 0.94, shadowRing), 0.0, 1.0);
        if (markerAlpha > 0.01) {
            vec3 markerCol = uIsManualPortal > 0.5
                ? vec3(0.95, 0.44, 0.11)
                : vec3(0.95, 0.93, 0.88);
            vec3 finalMarker = mix(vec3(0.04, 0.04, 0.06), markerCol, clamp(reticle / max(markerAlpha, 1e-4), 0.0, 1.0));
            outRgb = glowRgb * (1.0 - markerAlpha) + finalMarker * markerAlpha;
            outAlpha = markerAlpha;
        }
    }

    if (outAlpha < 0.002 && dot(outRgb, outRgb) < 1e-6) {
        discard;
    }
    fragColor = vec4(outRgb, outAlpha);
}
