/**
 * Cycles Lightmap & PBR Fidelity Material Patch for Three.js 0.188.0
 *
 * Bridges Blender 5.3 Cycles baked irradiance maps (exported via glTF
 * Material Output -> Occlusion on TEXCOORD_1 / uv1) into Three.js lightMap
 * while preserving MeshPhysicalMaterial clearcoat, specular reflections from
 * RoomEnvironment PMREM, AgX tone mapping calibration, crisp alpha-blended
 * architectural glass, and 3000K LED strip emission.
 */

import * as THREE from '../vendor/three/three.module.js';

export const DEFAULT_LIGHTMAP_CONFIG = Object.freeze({
    lightmapIntensity: 1.35,
    iblDiffuseBleed: 0.22,
    highlightShoulder: 0.12,
    envMapIntensity: 1.35,
    exposure: 1.15,
});

/**
 * Configure WebGLRenderer to match Blender 5.3 Cycles AgX color pipeline.
 */
export function configureRendererForAgX(renderer, options = {}) {
    const exposure = options.exposure ?? DEFAULT_LIGHTMAP_CONFIG.exposure;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.AgXToneMapping;
    renderer.toneMappingExposure = exposure;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    return renderer;
}

/**
 * Build a calibrated kitchen-matched PMREM cubemap instead of an overly bright
 * white photobooth RoomEnvironment, so dark polished granite stays deep jet-black
 * while ivory cabinets, brushed stainless steel, and chrome keep crisp specular
 * highlights from the rear daylight window and warm 3000K/3600K LED strips.
 */
export function createKitchenEnvironment(renderer) {
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    pmremGenerator.compileEquirectangularShader();

    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0x161412);

    const boxGeo = new THREE.BoxGeometry(1, 1, 1);
    const disposables = [boxGeo];
    const addPanel = (pos, scale, colorHex, emissiveHex, emissiveIntensity) => {
        const mat = new THREE.MeshBasicMaterial({
            color: emissiveHex !== undefined ? emissiveHex : colorHex,
        });
        if (emissiveIntensity !== undefined && emissiveIntensity > 1) {
            mat.color.multiplyScalar(emissiveIntensity);
        }
        const mesh = new THREE.Mesh(boxGeo, mat);
        mesh.position.set(...pos);
        mesh.scale.set(...scale);
        envScene.add(mesh);
        disposables.push(mat);
    };

    // Warm-ivory architectural enclosure for realistic interior bounce
    const wallMat = new THREE.MeshBasicMaterial({ color: 0xd4cec4, side: THREE.BackSide });
    const enclosure = new THREE.Mesh(boxGeo, wallMat);
    enclosure.scale.set(22, 16, 24);
    envScene.add(enclosure);
    disposables.push(wallMat);

    // Subtle muted ceiling & warm floor bounce
    addPanel([0, 7.8, 0], [18, 0.2, 20], 0x2a2621);
    addPanel([0, -7.8, 0], [18, 0.2, 20], 0x1e1b18);

    // Rear daylight window bright specular card (-Z)
    addPanel([0.6, 1.8, -10.5], [5.8, 5.2, 0.2], 0xdce9f5, 0xdce9f5, 3.2);

    // Three warm 3600K ceiling downlight discs along centerline (+Y)
    for (const zPos of [-4.5, 0.0, 4.5]) {
        addPanel([0.0, 7.4, zPos], [1.1, 0.15, 1.1], 0xffe4bc, 0xffe4bc, 5.5);
    }

    // Warm 3000K under-shelf & hood linear LED highlights (left & right upper bays)
    addPanel([-8.5, 2.2, -1.0], [0.2, 0.45, 9.0], 0xffd79e, 0xffd79e, 4.0);
    addPanel([8.5, 2.4, -2.5], [0.2, 0.45, 5.5], 0xffd79e, 0xffd79e, 3.6);

    // Soft warm fill card behind entrance (+Z) for front cabinetry & fridge highlights
    addPanel([0.0, 1.5, 10.5], [8.0, 5.0, 0.2], 0x5c5347, 0x5c5347, 1.3);

    const renderTarget = pmremGenerator.fromScene(envScene, 0.035);
    for (const d of disposables) d.dispose();
    pmremGenerator.dispose();
    return renderTarget;
}

/**
 * Attach an irradiance + AgX highlight-rolloff calibration hook so Cycles
 * lightMap provides true GI shadowing without diffuse double-counting from
 * RoomEnvironment PMREM, while keeping specular and clearcoat reflections full.
 */
function attachLightmapIrradiancePatch(material, config, role = 'standard') {
    if (!material || material.userData.__kitchenLightmapPatched) return;
    material.userData.__kitchenLightmapPatched = true;

    const isGranite = role === 'polished_granite';
    const iblDiffuseBleed = isGranite ? 0.0 : (config.iblDiffuseBleed ?? DEFAULT_LIGHTMAP_CONFIG.iblDiffuseBleed);
    const lmDiffuseScale = isGranite ? 0.35 : 1.0;
    const highlightShoulder = config.highlightShoulder ?? DEFAULT_LIGHTMAP_CONFIG.highlightShoulder;
    const prevCacheKey = typeof material.customProgramCacheKey === 'function'
        ? material.customProgramCacheKey.bind(material)
        : null;
    const prevBeforeCompile = typeof material.onBeforeCompile === 'function'
        ? material.onBeforeCompile.bind(material)
        : null;

    material.customProgramCacheKey = () => {
        const baseKey = prevCacheKey ? prevCacheKey() : '';
        return `${baseKey}|kitchen_cycles_lm_v2_${iblDiffuseBleed.toFixed(2)}_${lmDiffuseScale.toFixed(2)}_${highlightShoulder.toFixed(2)}`;
    };

    material.onBeforeCompile = (shader, renderer) => {
        if (prevBeforeCompile) prevBeforeCompile(shader, renderer);

        shader.uniforms.uKitchenIblDiffuseBleed = { value: iblDiffuseBleed };
        shader.uniforms.uKitchenLmDiffuseScale = { value: lmDiffuseScale };
        shader.uniforms.uKitchenHighlightShoulder = { value: highlightShoulder };

        if (!shader.fragmentShader.includes('uKitchenIblDiffuseBleed')) {
            shader.fragmentShader = shader.fragmentShader.replace(
                '#include <lightmap_pars_fragment>',
                `#include <lightmap_pars_fragment>
                uniform float uKitchenIblDiffuseBleed;
                uniform float uKitchenLmDiffuseScale;
                uniform float uKitchenHighlightShoulder;`
            );
        }

        shader.fragmentShader = shader.fragmentShader.replace(
            '#include <lights_fragment_maps>',
            `#if defined( RE_IndirectDiffuse )
                #ifdef USE_LIGHTMAP
                    vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );
                    vec3 rawLm = lightMapTexel.rgb * lightMapIntensity * uKitchenLmDiffuseScale;
                    // Soft AgX-friendly highlight shoulder prevents whitewash near 3000K LEDs
                    vec3 lightMapIrradiance = rawLm / ( 1.0 + uKitchenHighlightShoulder * rawLm );
                    irradiance += lightMapIrradiance;
                #endif
                #if defined( USE_ENVMAP ) && defined( ENVMAP_TYPE_PMREM )
                    #if defined( STANDARD ) || defined( LAMBERT ) || defined( PHONG )
                        #ifdef USE_LIGHTMAP
                            irradiance += getIBLIrradiance( geometryNormal ) * uKitchenIblDiffuseBleed;
                        #else
                            irradiance += getIBLIrradiance( geometryNormal );
                        #endif
                    #endif
                #endif
            #endif
            #if defined( USE_ENVMAP ) && defined( RE_IndirectSpecular )
                #ifdef USE_ANISOTROPY
                    vec3 iblRadiance = getIBLAnisotropyRadiance( geometryViewDir, geometryNormal, material.roughness, material.anisotropyB, material.anisotropy );
                #else
                    vec3 iblRadiance = getIBLRadiance( geometryViewDir, geometryNormal, material.roughness );
                #endif
                #ifdef USE_RETROREFLECTION
                    #ifdef USE_ANISOTROPY
                        vec3 retroIBLRadiance = getIBLAnisotropyRetroRadiance( geometryViewDir, geometryNormal, material.roughness, material.anisotropyB, material.anisotropy );
                    #else
                        vec3 retroIBLRadiance = getIBLRetroRadiance( geometryViewDir, geometryNormal, material.roughness );
                    #endif
                    iblRadiance = mix( iblRadiance, retroIBLRadiance, saturate( material.retroreflectivity ) );
                #endif
                radiance += iblRadiance;
                #ifdef USE_CLEARCOAT
                    clearcoatRadiance += getIBLRadiance( geometryViewDir, geometryClearcoatNormal, material.clearcoatRoughness );
                #endif
            #endif`
        );
    };
}

function classifyMaterialRole(matName, meshName) {
    const matLower = (matName || '').toLowerCase();
    const name = `${matLower} ${(meshName || '').toLowerCase()}`;

    if (matLower.includes('black_glass') || name.includes('glassfascia') || name.includes('fascia')) {
        return 'black_glass';
    }
    if (matLower.includes('window_glass') || matLower.includes('clear_glass') || name.includes('window_glass') || name.includes('clear_glass')) {
        return 'glass';
    }
    if (name.includes('glass')) {
        if (!name.includes('hob') && !name.includes('fridge') && !name.includes('panel') && !name.includes('display') && !name.includes('ui') && !name.includes('icon')) {
            return 'glass';
        }
    }
    if (name.includes('warm_led') || name.includes('led_3000k') || name.includes('downlight_lens')) {
        return 'emissive';
    }
    if (name.includes('cabinet_ivory')) return 'gloss_cabinet';
    if (name.includes('marble_floor')) return 'polished_floor';
    if (name.includes('countertop_stone') || name.includes('granite')) return 'polished_granite';
    if (name.includes('marble_wall')) return 'satin_marble';
    if (matLower.includes('hob_brushed_steel') || matLower.includes('brushed_steel')) return 'hob_steel';
    if (matLower.includes('cast_iron') || name.includes('pansupport')) return 'cast_iron';
    if (matLower.includes('appliance_white')) return 'appliance_white';
    if (name.includes('stainless') || name.includes('chrome')) return 'metal';
    return 'standard';
}

/**
 * Traverse a loaded glTF scene, rebinding Cycles TEXCOORD_1 occlusionMaps to
 * Three.js lightMaps and calibrating PBR clearcoat, glass, and LED materials.
 */
export function applyCyclesLightmapAndPBR(root, options = {}) {
    const config = { ...DEFAULT_LIGHTMAP_CONFIG, ...options };
    const processed = new Set();
    const stats = {
        meshesVisited: 0,
        materialsPatched: 0,
        lightmappedMaterials: 0,
        glassMaterials: 0,
        emissiveMaterials: 0,
        hobSteelMaterials: 0,
        castIronMaterials: 0,
    };

    root.traverse((obj) => {
        if (!obj.isMesh) return;
        stats.meshesVisited += 1;

        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const mat of mats) {
            if (!mat) continue;

            const role = classifyMaterialRole(mat.name, obj.name);

            if (role === 'glass') {
                obj.renderOrder = 10;
            }

            if (processed.has(mat.uuid)) continue;
            processed.add(mat.uuid);
            stats.materialsPatched += 1;

            // Rebind Blender glTF Material Output -> Occlusion (TEXCOORD_1) to Three.js lightMap
            if (mat.aoMap) {
                mat.lightMap = mat.aoMap;
                mat.aoMap = null;
                mat.lightMap.channel = 1;
                mat.lightMap.colorSpace = THREE.SRGBColorSpace;
                mat.lightMap.needsUpdate = true;
                mat.lightMapIntensity = config.lightmapIntensity;
                attachLightmapIrradiancePatch(mat, config, role);
                stats.lightmappedMaterials += 1;
            }

            if ('envMapIntensity' in mat) {
                mat.envMapIntensity = config.envMapIntensity;
            }

            if (role === 'glass') {
                mat.transparent = true;
                mat.blending = THREE.NormalBlending;
                mat.depthWrite = false;
                mat.side = THREE.DoubleSide;
                if ('transmission' in mat && mat.transmission > 0) {
                    mat.transmission = 0;
                }
                if (typeof mat.opacity === 'number' && mat.opacity > 0.45) {
                    mat.opacity = 0.20;
                }
                if ('roughness' in mat) {
                    mat.roughness = Math.min(mat.roughness ?? 0.05, 0.06);
                }
                mat.envMapIntensity = 1.25;
                stats.glassMaterials += 1;
            } else if (role === 'black_glass') {
                mat.transparent = false;
                mat.depthWrite = true;
                if ('clearcoat' in mat) {
                    mat.clearcoat = Math.max(mat.clearcoat ?? 0, 0.85);
                    mat.clearcoatRoughness = Math.min(mat.clearcoatRoughness ?? 0.04, 0.03);
                }
                mat.envMapIntensity = Math.max(mat.envMapIntensity ?? 1.0, 1.20);
            } else if (role === 'emissive') {
                if (mat.emissiveIntensity === undefined || mat.emissiveIntensity < 1.5) {
                    mat.emissiveIntensity = 2.8;
                }
                mat.toneMapped = true;
                stats.emissiveMaterials += 1;
            } else if (role === 'gloss_cabinet') {
                if ('roughness' in mat) {
                    mat.roughness = Math.min(mat.roughness ?? 0.12, 0.12);
                }
                if ('clearcoat' in mat) {
                    mat.clearcoat = 1.0;
                    mat.clearcoatRoughness = 0.04;
                }
                mat.envMapIntensity = 1.45;
            } else if (role === 'polished_floor') {
                if ('roughness' in mat) {
                    mat.roughness = Math.min(mat.roughness ?? 0.08, 0.08);
                }
                if ('clearcoat' in mat) {
                    mat.clearcoat = 1.0;
                    mat.clearcoatRoughness = 0.03;
                }
                mat.envMapIntensity = 1.65;
            } else if (role === 'polished_granite') {
                if (mat.color) {
                    mat.color.setHex(0x16171a);
                }
                if ('roughness' in mat) {
                    mat.roughness = 0.06;
                }
                if ('metalness' in mat) {
                    mat.metalness = 0.08;
                }
                if ('clearcoat' in mat) {
                    mat.clearcoat = 1.0;
                    mat.clearcoatRoughness = 0.025;
                }
                mat.envMapIntensity = 2.4;
            } else if (role === 'satin_marble') {
                if ('roughness' in mat) {
                    mat.roughness = Math.min(mat.roughness ?? 0.16, 0.16);
                }
                if ('clearcoat' in mat) {
                    mat.clearcoat = 0.55;
                    mat.clearcoatRoughness = 0.06;
                }
                mat.envMapIntensity = 1.25;
            } else if (role === 'appliance_white') {
                if ('roughness' in mat) {
                    mat.roughness = Math.min(mat.roughness ?? 0.10, 0.10);
                }
                if ('clearcoat' in mat) {
                    mat.clearcoat = 0.85;
                    mat.clearcoatRoughness = 0.04;
                }
                mat.envMapIntensity = 1.40;
            } else if (role === 'hob_steel') {
                if ('metalness' in mat) {
                    mat.metalness = Math.max(mat.metalness ?? 0, 0.92);
                }
                if ('roughness' in mat && typeof mat.roughness === 'number') {
                    mat.roughness = Math.min(0.28, Math.max(0.16, mat.roughness));
                }
                mat.envMapIntensity = Math.max(mat.envMapIntensity ?? 1.0, 1.20);
                stats.hobSteelMaterials += 1;
            } else if (role === 'cast_iron') {
                if ('roughness' in mat) {
                    mat.roughness = Math.max(mat.roughness ?? 0.68, 0.62);
                }
                if ('clearcoat' in mat) {
                    mat.clearcoat = 0.0;
                }
                mat.envMapIntensity = Math.min(mat.envMapIntensity ?? 0.90, 0.90);
                stats.castIronMaterials += 1;
            } else if (role === 'metal') {
                mat.envMapIntensity = Math.max(mat.envMapIntensity ?? 1.0, 1.15);
            }

            mat.needsUpdate = true;
        }
    });

    return stats;
}

let __inPlanarReflectionPass = false;

/**
 * Create a lightweight, Fresnel-blended real-time planar reflector mesh for
 * horizontal architectural surfaces (marble floor, black granite countertops).
 */
export function createPlanarReflector({
    width,
    height,
    position,
    reflectivity = 0.36,
    fresnelBias = 0.14,
    tint = 0xffffff,
    textureSize = 512,
    clipBias = 0.003,
}) {
    const geometry = new THREE.PlaneGeometry(width, height);
    geometry.rotateX(-Math.PI / 2);

    const renderTarget = new THREE.WebGLRenderTarget(textureSize, textureSize, {
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        format: THREE.RGBAFormat,
        depthBuffer: true,
    });

    const reflectorPlane = new THREE.Plane();
    const normal = new THREE.Vector3(0, 1, 0);
    const reflectorWorldPosition = new THREE.Vector3();
    const cameraWorldPosition = new THREE.Vector3();
    const rotationMatrix = new THREE.Matrix4();
    const lookAtPosition = new THREE.Vector3(0, 0, -1);
    const clipPlane = new THREE.Vector4();
    const view = new THREE.Vector3();
    const target = new THREE.Vector3();
    const q = new THREE.Vector4();
    const textureMatrix = new THREE.Matrix4();
    const virtualCamera = new THREE.PerspectiveCamera();

    const material = new THREE.ShaderMaterial({
        uniforms: {
            tDiffuse: { value: renderTarget.texture },
            tMatrix: { value: textureMatrix },
            uColor: { value: new THREE.Color(tint) },
            uReflectivity: { value: reflectivity },
            uFresnelBias: { value: fresnelBias },
        },
        vertexShader: `
            uniform mat4 tMatrix;
            varying vec4 vUv;
            varying vec3 vWorldPos;
            void main() {
                vec4 worldPos = modelMatrix * vec4(position, 1.0);
                vWorldPos = worldPos.xyz;
                vUv = tMatrix * worldPos;
                gl_Position = projectionMatrix * viewMatrix * worldPos;
            }
        `,
        fragmentShader: `
            uniform sampler2D tDiffuse;
            uniform vec3 uColor;
            uniform float uReflectivity;
            uniform float uFresnelBias;
            varying vec4 vUv;
            varying vec3 vWorldPos;
            void main() {
                vec4 refl = texture2DProj(tDiffuse, vUv);
                vec3 viewDir = normalize(cameraPosition - vWorldPos);
                float ndotv = clamp(abs(viewDir.y), 0.0, 1.0);
                float fresnel = uFresnelBias + (1.0 - uFresnelBias) * pow(1.0 - ndotv, 3.0);
                float alpha = clamp(fresnel * uReflectivity, 0.0, 0.72);
                gl_FragColor = vec4(refl.rgb * uColor, alpha);
                #include <tonemapping_fragment>
                #include <colorspace_fragment>
            }
        `,
        transparent: true,
        depthWrite: false,
    });

    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(...position);
    mesh.renderOrder = 2;

    mesh.onBeforeRender = function (renderer, scene, camera) {
        if (__inPlanarReflectionPass) return;

        reflectorWorldPosition.setFromMatrixPosition(mesh.matrixWorld);
        cameraWorldPosition.setFromMatrixPosition(camera.matrixWorld);

        // Only render reflection when camera is above the reflector plane
        if (cameraWorldPosition.y <= reflectorWorldPosition.y + 0.005) return;

        rotationMatrix.extractRotation(mesh.matrixWorld);
        normal.set(0, 1, 0).applyMatrix4(rotationMatrix);

        view.subVectors(reflectorWorldPosition, cameraWorldPosition);
        if (view.dot(normal) > 0) return;

        view.reflect(normal).negate();
        view.add(reflectorWorldPosition);

        rotationMatrix.extractRotation(camera.matrixWorld);
        lookAtPosition.set(0, 0, -1).applyMatrix4(rotationMatrix);
        lookAtPosition.add(cameraWorldPosition);

        target.subVectors(reflectorWorldPosition, lookAtPosition);
        target.reflect(normal).negate();
        target.add(reflectorWorldPosition);

        virtualCamera.position.copy(view);
        virtualCamera.up.set(0, 1, 0).applyMatrix4(rotationMatrix);
        virtualCamera.up.reflect(normal);
        virtualCamera.lookAt(target);

        virtualCamera.far = camera.far;
        virtualCamera.near = camera.near;
        virtualCamera.fov = camera.fov;
        virtualCamera.aspect = camera.aspect;
        virtualCamera.updateMatrixWorld();
        virtualCamera.projectionMatrix.copy(camera.projectionMatrix);

        textureMatrix.set(
            0.5, 0.0, 0.0, 0.5,
            0.0, 0.5, 0.0, 0.5,
            0.0, 0.0, 0.5, 0.5,
            0.0, 0.0, 0.0, 1.0
        );
        textureMatrix.multiply(virtualCamera.projectionMatrix);
        textureMatrix.multiply(virtualCamera.matrixWorldInverse);

        reflectorPlane.setFromNormalAndCoplanarPoint(normal, reflectorWorldPosition);
        reflectorPlane.applyMatrix4(virtualCamera.matrixWorldInverse);
        clipPlane.set(
            reflectorPlane.normal.x,
            reflectorPlane.normal.y,
            reflectorPlane.normal.z,
            reflectorPlane.constant
        );

        const projectionMatrix = virtualCamera.projectionMatrix;
        q.x = (Math.sign(clipPlane.x) + projectionMatrix.elements[8]) / projectionMatrix.elements[0];
        q.y = (Math.sign(clipPlane.y) + projectionMatrix.elements[9]) / projectionMatrix.elements[5];
        q.z = -1.0;
        q.w = (1.0 + projectionMatrix.elements[10]) / projectionMatrix.elements[14];
        clipPlane.multiplyScalar(2.0 / clipPlane.dot(q));
        projectionMatrix.elements[2] = clipPlane.x;
        projectionMatrix.elements[6] = clipPlane.y;
        projectionMatrix.elements[10] = clipPlane.z + 1.0 - clipBias;
        projectionMatrix.elements[14] = clipPlane.w;

        mesh.visible = false;
        const currentRenderTarget = renderer.getRenderTarget();
        const currentShadowAutoUpdate = renderer.shadowMap.autoUpdate;
        renderer.shadowMap.autoUpdate = false;
        __inPlanarReflectionPass = true;

        try {
            renderer.setRenderTarget(renderTarget);
            renderer.state.buffers.depth.setMask(true);
            if (renderer.autoClear === false) renderer.clear();
            renderer.render(scene, virtualCamera);
        } finally {
            __inPlanarReflectionPass = false;
            renderer.shadowMap.autoUpdate = currentShadowAutoUpdate;
            renderer.setRenderTarget(currentRenderTarget);
            mesh.visible = true;
        }
    };

    mesh.userData.disposeReflector = () => {
        geometry.dispose();
        material.dispose();
        renderTarget.dispose();
    };

    return mesh;
}
