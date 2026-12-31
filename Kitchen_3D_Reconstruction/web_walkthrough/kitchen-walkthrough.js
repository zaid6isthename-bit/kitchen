/**
 * Kitchen 3D Walkthrough — Standalone & Embeddable Architectural Viewer
 *
 * Exports:
 *   - mountKitchenWalkthrough(container, options)
 *   - KitchenWalkthroughElement (<kitchen-walkthrough> Web Component, Shadow DOM)
 *   - KITCHEN_PRESETS, KITCHEN_DIMENSIONS, KITCHEN_FINISHES, WALKTHROUGH_BOUNDS
 *
 * Coordinate System Mapping (Blender Z-up -> glTF 2.0 Y-up):
 *   X_gltf = X_blender   (0.00 Left Wall .. 2.10 Right Wall)
 *   Y_gltf = Z_blender   (0.00 Floor     .. 2.65 Ceiling; eye = 1.50 m)
 *   Z_gltf = -Y_blender  (0.00 Entrance  .. -2.80 Rear Window Wall)
 */

import * as THREE from './vendor/three/three.module.js';
import { GLTFLoader } from './vendor/three/GLTFLoader.js';
import { OrbitControls } from './vendor/three/OrbitControls.js';
import {
    configureRendererForAgX,
    createKitchenEnvironment,
    applyCyclesLightmapAndPBR,
    createPlanarReflector,
} from './shaders/lightmapMaterial.js';

export const WALKTHROUGH_BOUNDS = Object.freeze({
    minX: 0.68,
    maxX: 1.42,
    minZ: -2.62, // Y_blender = 2.62 m
    maxZ: -0.08, // Y_blender = 0.08 m
    eyeHeight: 1.50,
    orbitTarget: [1.05, 1.15, -1.40],
});

export const KITCHEN_PRESETS = Object.freeze([
    {
        id: 'entrance',
        index: 1,
        label: 'Entrance Hero',
        shortLabel: '1. Entrance',
        description: 'Full galley perspective from threshold toward the asymmetric rear window.',
        position: [1.05, 1.34, 0.24],
        target: [1.05, 1.24, -2.35],
        fov: 58,
    },
    {
        id: 'washer-sink',
        index: 2,
        label: 'Washer & Sink Bay',
        shortLabel: '2. Washer & Sink',
        description: 'Left counter run: LG front-load washer, dishwasher, undermount sink, gooseneck mixer & walnut shelf.',
        position: [1.35, 1.38, 0.06],
        target: [0.30, 0.78, -1.06],
        fov: 56,
    },
    {
        id: 'cooking-hob',
        index: 3,
        label: 'Cooking Hob & Faber Hood',
        shortLabel: '3. Hob & Hood',
        description: 'Confirmed 1.45 m (57") right cooking bay with FABER 4-burner brushed stainless-steel gas hob (3-bay burner layout, cast-iron pan supports, front rotary knobs) centered under the Faber chimney hood.',
        position: [0.76, 1.48, -1.18],
        target: [1.80, 1.14, -1.92],
        fov: 50,
    },
    {
        id: 'pantry-fridge',
        index: 4,
        label: 'Produce Pantry & Fridge',
        shortLabel: '4. Pantry & Fridge',
        description: 'LG 4-door refrigerator alcove & 2-tier produce open cubby with wicker baskets.',
        position: [0.68, 1.18, -1.52],
        target: [1.72, 0.72, -0.92],
        fov: 54,
    },
    {
        id: 'rear-lookback',
        index: 5,
        label: 'Rear Window Look-Back',
        shortLabel: '5. Look-Back',
        description: 'View from rear window back toward entrance, drop beams & recessed ceiling lights.',
        position: [1.05, 1.50, -2.48],
        target: [1.05, 1.24, 0.00],
        fov: 52,
    },
]);

export const KITCHEN_DIMENSIONS = Object.freeze({
    confirmed: [
        {
            id: 'right-cooking-bay',
            label: 'Right Cooking Bay',
            value: '1.45 m (57")',
            confidence: 'CONFIRMED',
            note: 'Direct tape measure verification from rear wall edge to black granite divider (0" to ~57").',
            anchor: [1.76, 0.92, -2.075],
            pinLabel: '1.45 m (57") Cooking Bay',
        },
    ],
    estimated: [
        {
            id: 'room-envelope',
            label: 'Room Envelope (W × L × H)',
            value: '2.10 m × 2.80 m × 2.65 m',
            confidence: 'ESTIMATED',
            note: 'Verify on site with laser measure prior to millwork fabrication.',
            anchor: [1.05, 2.48, -1.40],
            pinLabel: '2.10 × 2.80 × 2.65 m (Est.)',
        },
        {
            id: 'counter-depth',
            label: 'Countertop Height & Depth',
            value: '0.85 m H × 0.60 m D',
            confidence: 'ESTIMATED',
            note: 'Verify on site; sized for standard under-counter washer & dishwasher.',
            anchor: [0.42, 0.88, -1.25],
            pinLabel: '0.85 m H × 0.60 m D (Est.)',
        },
        {
            id: 'walkway-width',
            label: 'Walkway Clear Width',
            value: '0.90 m',
            confidence: 'ESTIMATED',
            note: 'Derived clear span between 0.60 m opposing counters; verify on site.',
            anchor: [1.05, 0.08, -1.45],
            pinLabel: '0.90 m Walkway (Est.)',
        },
        {
            id: 'rear-window',
            label: 'Asymmetric Rear Window',
            value: '1.35 m W × 1.40 m H',
            confidence: 'ESTIMATED',
            note: 'Sill at 0.90 m, 0.60 m left pier, 0.15 m right return; verify on site.',
            anchor: [1.28, 1.62, -2.76],
            pinLabel: '1.35 × 1.40 m Window (Est.)',
        },
        {
            id: 'drop-beams',
            label: 'Ceiling Drop Beams',
            value: '2.45 m Soffit',
            confidence: 'ESTIMATED',
            note: 'Two transverse soffit beams (mid & rear) with centered downlights.',
        },
        {
            id: 'entrance-opening',
            label: 'Entrance Opening',
            value: '0.95 m W × 2.15 m H',
            confidence: 'ESTIMATED',
            note: 'Threshold at Y = 0.00 m, X = 0.60..1.55 m; verify jamb width on site.',
        },
    ],
});

export const KITCHEN_FINISHES = Object.freeze([
    {
        name: 'Warm Ivory Gloss Lacquer',
        detail: 'High-gloss handleless cabinet fronts & upper fascia (#EFE6D8, clearcoat finish)',
        swatch: '#EFE6D8',
    },
    {
        name: 'Calacatta Marble Porcelain Tile',
        detail: '60×120 cm satin wall courses & 60×60 cm polished marble floor tiles',
        swatch: '#F1EFEA',
    },
    {
        name: 'Black Galaxy Granite',
        detail: 'Polished 35 mm countertops, 50 mm upstands & cooking bay vertical divider',
        swatch: '#181A1D',
    },
    {
        name: 'Walnut Open Shelf',
        detail: 'Warm honey-walnut open shelving with recessed 3000K architectural LED channels',
        swatch: '#9C6B43',
    },
    {
        name: 'Brushed Stainless Steel & Cast Iron',
        detail: 'FABER 4-burner brushed stainless-steel gas hob (3-bay burner layout, cast-iron pan supports, 4 front rotary knobs) centered under Faber chimney hood',
        swatch: '#B4B8BC',
    },
]);

const FLOOR_WAYPOINTS = Object.freeze([
    { id: 'wp-entrance', label: 'Threshold', x: 1.05, z: -0.25 },
    { id: 'wp-front', label: 'Washer / Fridge', x: 1.05, z: -0.75 },
    { id: 'wp-mid', label: 'Center Galley', x: 1.05, z: -1.40 },
    { id: 'wp-hob', label: 'Sink & Hob', x: 1.05, z: -2.00 },
    { id: 'wp-rear', label: 'Rear Window', x: 1.05, z: -2.45 },
]);

const COMPONENT_STYLES = `
:host {
    display: block;
    position: relative;
    width: 100%;
    height: var(--kw-height, 640px);
    min-height: 360px;
    font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F4EFE6;
    background: #141311;
    overflow: hidden;
    border-radius: var(--kw-radius, 12px);
    box-sizing: border-box;
    user-select: none;
    -webkit-font-smoothing: antialiased;
}
:host *, :host *::before, :host *::after {
    box-sizing: border-box;
}
.kw-root {
    position: relative;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: radial-gradient(circle at 50% 35%, #23201C 0%, #12110F 100%);
}
.kw-canvas-wrap {
    position: absolute;
    inset: 0;
    cursor: grab;
    touch-action: none;
}
.kw-canvas-wrap.is-dragging {
    cursor: grabbing;
}
.kw-canvas-wrap.is-orbit {
    cursor: move;
}
.kw-canvas-wrap canvas {
    display: block;
    width: 100%;
    height: 100%;
}

/* 3D HUD Dimension Pins */
.kw-pins-layer {
    position: absolute;
    inset: 0;
    pointer-events: none;
    overflow: hidden;
    z-index: 4;
}
.kw-pins-layer.is-hidden {
    display: none;
}
.kw-pin {
    position: absolute;
    transform: translate(-50%, -100%);
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.01em;
    white-space: nowrap;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
    pointer-events: auto;
    cursor: pointer;
    transition: opacity 0.18s ease, transform 0.18s ease;
}
.kw-pin::after {
    content: "";
    position: absolute;
    left: 50%;
    bottom: -6px;
    transform: translateX(-50%);
    width: 2px;
    height: 6px;
    background: currentColor;
    opacity: 0.7;
}
.kw-pin--confirmed {
    background: rgba(16, 48, 32, 0.88);
    border: 1px solid rgba(52, 211, 153, 0.75);
    color: #A7F3D0;
}
.kw-pin--estimated {
    background: rgba(45, 33, 14, 0.86);
    border: 1px solid rgba(251, 191, 36, 0.65);
    color: #FDE68A;
}
.kw-pin-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
}
.kw-pin--confirmed .kw-pin-dot {
    background: #34D399;
    box-shadow: 0 0 8px #34D399;
}
.kw-pin--estimated .kw-pin-dot {
    background: #FBBF24;
}

/* Top Header Bar */
.kw-topbar {
    position: absolute;
    top: 14px;
    left: 14px;
    right: 14px;
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    pointer-events: none;
    z-index: 10;
}
.kw-brand {
    pointer-events: auto;
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding: 9px 14px;
    border-radius: 10px;
    background: rgba(20, 18, 15, 0.76);
    border: 1px solid rgba(239, 230, 216, 0.14);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}
.kw-brand-title {
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: #F7F2EA;
}
.kw-brand-sub {
    font-size: 11px;
    color: #C7BEB0;
}
.kw-actions {
    pointer-events: auto;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: flex-end;
    gap: 6px;
}
.kw-seg {
    display: inline-flex;
    padding: 3px;
    border-radius: 9px;
    background: rgba(20, 18, 15, 0.78);
    border: 1px solid rgba(239, 230, 216, 0.14);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}
.kw-btn {
    appearance: none;
    border: 1px solid rgba(239, 230, 216, 0.15);
    background: rgba(20, 18, 15, 0.78);
    color: #EAE3D7;
    font-family: inherit;
    font-size: 12px;
    font-weight: 500;
    padding: 7px 11px;
    border-radius: 8px;
    cursor: pointer;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    transition: background 0.16s ease, border-color 0.16s ease, color 0.16s ease;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}
.kw-seg .kw-btn {
    border-color: transparent;
    background: transparent;
    backdrop-filter: none;
    padding: 6px 10px;
}
.kw-btn:hover {
    background: rgba(48, 43, 36, 0.9);
    border-color: rgba(239, 230, 216, 0.32);
}
.kw-btn.is-active {
    background: #EFE6D8;
    color: #191714;
    border-color: #EFE6D8;
    font-weight: 600;
}

/* Bottom Preset Tour Bar */
.kw-bottombar {
    position: absolute;
    left: 14px;
    right: 14px;
    bottom: 14px;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 12px;
    pointer-events: none;
    z-index: 10;
}
.kw-presets {
    pointer-events: auto;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding: 6px;
    border-radius: 11px;
    background: rgba(20, 18, 15, 0.78);
    border: 1px solid rgba(239, 230, 216, 0.14);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    max-width: 100%;
}
.kw-preset-btn {
    appearance: none;
    border: 1px solid transparent;
    background: rgba(255, 255, 255, 0.04);
    color: #DDD5C8;
    font-family: inherit;
    font-size: 11.5px;
    font-weight: 500;
    padding: 6px 10px;
    border-radius: 7px;
    cursor: pointer;
    transition: all 0.16s ease;
    white-space: nowrap;
    flex-shrink: 0;
}
.kw-preset-btn:hover {
    background: rgba(239, 230, 216, 0.14);
    color: #FFFDF9;
}
.kw-preset-btn.is-active {
    background: #EFE6D8;
    color: #191714;
    font-weight: 600;
}
.kw-hint-pill {
    pointer-events: auto;
    padding: 7px 11px;
    border-radius: 9px;
    background: rgba(20, 18, 15, 0.76);
    border: 1px solid rgba(239, 230, 216, 0.12);
    color: #C7BEB0;
    font-size: 11px;
    backdrop-filter: blur(10px);
    white-space: nowrap;
}

/* R7 Specs & Measurement Confidence Drawer */
.kw-drawer {
    position: absolute;
    top: 66px;
    right: 14px;
    bottom: 68px;
    width: min(352px, calc(100% - 28px));
    background: rgba(20, 18, 15, 0.90);
    border: 1px solid rgba(239, 230, 216, 0.16);
    border-radius: 12px;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    z-index: 12;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    transform: translateX(12px);
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
    transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.2s ease, visibility 0s linear 0.24s;
}
.kw-drawer.is-open {
    transform: translateX(0);
    opacity: 1;
    visibility: visible;
    pointer-events: auto;
    transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.2s ease, visibility 0s;
}
.kw-drawer-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 14px;
    border-bottom: 1px solid rgba(239, 230, 216, 0.12);
}
.kw-drawer-title {
    font-size: 13px;
    font-weight: 600;
    color: #F7F2EA;
}
.kw-drawer-close {
    appearance: none;
    border: none;
    background: rgba(255, 255, 255, 0.08);
    color: #EAE3D7;
    width: 26px;
    height: 26px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 15px;
    line-height: 1;
}
.kw-drawer-body {
    padding: 12px 14px 16px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
}
.kw-section-label {
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #B4AA9B;
    margin-bottom: 6px;
}
.kw-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.kw-badge--confirmed {
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(52, 211, 153, 0.6);
    color: #6EE7B7;
}
.kw-badge--estimated {
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(251, 191, 36, 0.55);
    color: #FCD34D;
}
.kw-dim-card {
    padding: 9px 10px;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(239, 230, 216, 0.10);
    margin-bottom: 6px;
}
.kw-dim-card--confirmed {
    background: rgba(16, 65, 42, 0.34);
    border-color: rgba(52, 211, 153, 0.35);
}
.kw-dim-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}
.kw-dim-name {
    font-size: 12px;
    font-weight: 600;
    color: #F5F0E7;
}
.kw-dim-val {
    font-size: 12px;
    font-weight: 600;
    color: #EFE6D8;
    font-variant-numeric: tabular-nums;
}
.kw-dim-note {
    font-size: 11px;
    color: #BFB6A8;
    margin-top: 4px;
    line-height: 1.4;
}
.kw-finish-card {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 8px 10px;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(239, 230, 216, 0.10);
    margin-bottom: 6px;
}
.kw-swatch {
    width: 24px;
    height: 24px;
    border-radius: 6px;
    border: 1px solid rgba(255, 255, 255, 0.25);
    flex-shrink: 0;
    margin-top: 1px;
}
.kw-disclaimer {
    font-size: 11px;
    line-height: 1.45;
    color: #FDE68A;
    background: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(251, 191, 36, 0.28);
    border-radius: 8px;
    padding: 8px 10px;
}

/* Loading & Error States */
.kw-status {
    position: absolute;
    inset: 0;
    z-index: 20;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
    background: rgba(16, 15, 13, 0.84);
    backdrop-filter: blur(8px);
}
.kw-status.is-hidden {
    display: none;
    pointer-events: none;
}
.kw-status-card {
    width: min(320px, 100%);
    padding: 20px 10px;
    text-align: center;
}
.kw-status-title {
    font-size: 13px;
    font-weight: 500;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #F4EFE6;
    margin-bottom: 8px;
}
.kw-status-desc {
    font-size: 11.5px;
    line-height: 1.5;
    color: #9E9588;
    margin-bottom: 16px;
}
.kw-progress-track {
    width: 100%;
    height: 2px;
    border-radius: 999px;
    background: rgba(239, 230, 216, 0.14);
    overflow: hidden;
}
.kw-progress-bar {
    height: 100%;
    width: 8%;
    border-radius: 999px;
    background: #EFE6D8;
    transition: width 0.2s ease;
}
.kw-status-actions {
    display: none;
    margin-top: 14px;
    justify-content: center;
    gap: 8px;
}
.kw-status.is-error .kw-progress-track {
    display: none;
}
.kw-status.is-error .kw-status-actions {
    display: flex;
}

/* Mobile Touch D-Pad removed in favor of direct touch look & tap-floor stepping */
.kw-touchpad {
    display: none !important;
}

@media (max-width: 820px) {
    .kw-topbar {
        top: max(12px, env(safe-area-inset-top));
        left: 12px;
        right: 12px;
        align-items: center;
    }
    .kw-brand {
        padding: 0;
        background: transparent;
        border: none;
        backdrop-filter: none;
        -webkit-backdrop-filter: none;
        text-shadow: 0 1px 8px rgba(0, 0, 0, 0.65);
    }
    .kw-brand-title {
        font-size: 9.5px;
        font-weight: 600;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        white-space: nowrap;
        max-width: 145px;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .kw-brand-sub {
        display: none;
    }
    .kw-actions {
        flex-wrap: nowrap;
        gap: 4px;
        flex-shrink: 0;
    }
    .kw-seg {
        padding: 2px;
        border-radius: 999px;
        background: rgba(16, 15, 13, 0.54);
        border: 1px solid rgba(255, 255, 255, 0.12);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }
    .kw-btn {
        font-size: 11px;
        padding: 6px 10px;
        border-radius: 999px;
        background: rgba(16, 15, 13, 0.54);
        border: 1px solid rgba(255, 255, 255, 0.12);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }
    .kw-seg .kw-btn {
        padding: 5px 10px;
        border-radius: 999px;
    }
    [data-action="toggle-pins"] {
        display: none;
    }
    .kw-hint-pill {
        display: none;
    }
    .kw-bottombar {
        left: 12px;
        right: 12px;
        bottom: max(14px, env(safe-area-inset-bottom));
        justify-content: center;
    }
    .kw-presets {
        flex-wrap: nowrap;
        overflow-x: auto;
        scrollbar-width: none;
        -webkit-overflow-scrolling: touch;
        scroll-snap-type: x proximity;
        gap: 4px;
        padding: 4px;
        border-radius: 999px;
        background: rgba(16, 15, 13, 0.58);
        border: 1px solid rgba(255, 255, 255, 0.12);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .kw-presets::-webkit-scrollbar {
        display: none;
    }
    .kw-preset-btn {
        padding: 6px 10px;
        font-size: 11px;
        letter-spacing: 0.01em;
        border-radius: 999px;
        background: transparent;
        scroll-snap-align: center;
    }
}
`;

function clamp(v, min, max) {
    return Math.min(max, Math.max(min, v));
}

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function computeYawPitchFromLook(position, target) {
    const dx = target[0] - position[0];
    const dy = target[1] - position[1];
    const dz = target[2] - position[2];
    const horiz = Math.max(1e-5, Math.hypot(dx, dz));
    const yaw = Math.atan2(-dx, -dz);
    const pitch = clamp(Math.atan2(dy, horiz), -1.15, 1.15);
    return { yaw, pitch };
}

function createDaylightBackdropTexture() {
    if (typeof document === 'undefined') return null;
    const canvas = document.createElement('canvas');
    canvas.width = 2048;
    canvas.height = 1024;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    // Clean high-resolution equirectangular daylight sky + subtle distant horizon
    const skyGrad = ctx.createLinearGradient(0, 0, 0, canvas.height);
    skyGrad.addColorStop(0.0, '#6B9ED4');
    skyGrad.addColorStop(0.28, '#9AC3E8');
    skyGrad.addColorStop(0.46, '#D3E4F2');
    skyGrad.addColorStop(0.505, '#E7EDF2');
    skyGrad.addColorStop(0.53, '#DFDCD4');
    skyGrad.addColorStop(0.68, '#C8C2B8');
    skyGrad.addColorStop(1.0, '#8A837A');
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Subtle soft distant sunlit architectural skyline along the horizon band (y ~ 515)
    ctx.fillStyle = 'rgba(222, 224, 225, 0.65)';
    for (const [bx, bw, bh] of [
        [820, 65, 42],
        [910, 82, 58],
        [1005, 58, 46],
        [1080, 92, 64],
        [1190, 68, 40],
    ]) {
        ctx.fillRect(bx, 520 - bh, bw, bh);
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.mapping = THREE.EquirectangularReflectionMapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
}

class KitchenWalkthroughController {
    constructor(shadowRoot, hostElement, options = {}) {
        this.shadow = shadowRoot;
        this.host = hostElement;
        this.options = {
            src: options.src || './assets/kitchen_walkthrough.glb',
            exposure: Number.isFinite(options.exposure) ? options.exposure : 1.0,
            lightmapIntensity: Number.isFinite(options.lightmapIntensity) ? options.lightmapIntensity : 1.15,
            showPins: options.showPins !== undefined ? Boolean(options.showPins) : false,
            initialPreset: options.initialPreset || 'entrance',
            mode: options.mode === 'orbit' ? 'orbit' : 'walkthrough',
        };

        this.mode = this.options.mode;
        this.activePresetId = this.options.initialPreset;
        this.pinsVisible = this.options.showPins;
        this.specsOpen = false;
        this.disposed = false;
        this.webglReady = false;
        this.modelLoaded = false;

        this.keysPressed = new Set();
        this.touchMoveVec = { x: 0, z: 0 };

        const initPreset = KITCHEN_PRESETS.find((p) => p.id === this.activePresetId) || KITCHEN_PRESETS[0];
        const initAngles = computeYawPitchFromLook(initPreset.position, initPreset.target);

        this.walkState = {
            pos: new THREE.Vector3(...initPreset.position),
            goalPos: new THREE.Vector3(...initPreset.position),
            yaw: initAngles.yaw,
            goalYaw: initAngles.yaw,
            pitch: initAngles.pitch,
            goalPitch: initAngles.pitch,
            fov: initPreset.fov,
            goalFov: initPreset.fov,
        };

        this.transition = null;
        this.floorMeshes = [];
        this.waypointMeshes = [];
        this.pinRecords = [];
        this.pointerState = {
            active: false,
            moved: false,
            downX: 0,
            downY: 0,
            lastX: 0,
            lastY: 0,
        };

        this._buildDOM();
        this._initThree();
        this._bindEvents();
        this._applyPresetImmediate(initPreset);
        this.setMode(this.mode, { silent: true });
        this.setPinsVisible(this.pinsVisible);
        this.loadModel(this.options.src);
        this._startLoop();
    }

    _buildDOM() {
        const styleEl = document.createElement('style');
        styleEl.textContent = COMPONENT_STYLES;

        const root = document.createElement('div');
        root.className = 'kw-root';
        root.innerHTML = `
            <div class="kw-canvas-wrap" data-role="canvas-wrap"></div>
            <div class="kw-pins-layer" data-role="pins-layer"></div>

            <div class="kw-topbar">
                <div class="kw-brand">
                    <div class="kw-brand-title">Warm Ivory Galley Kitchen</div>
                    <div class="kw-brand-sub">Cycles Baked Real-Time Walkthrough</div>
                </div>
                <div class="kw-actions">
                    <div class="kw-seg" role="group" aria-label="Navigation Mode">
                        <button type="button" class="kw-btn is-active" data-mode="walkthrough">Walkthrough</button>
                        <button type="button" class="kw-btn" data-mode="orbit">Orbit</button>
                    </div>
                    <button type="button" class="kw-btn" data-action="reset-view">Reset</button>
                </div>
            </div>

            <div class="kw-touchpad is-visible" data-role="touchpad" aria-label="Walkthrough Movement">
                <span></span><button type="button" data-move="0,-1" aria-label="Forward">&#9650;</button><span></span>
                <button type="button" data-move="-1,0" aria-label="Left">&#9664;</button>
                <button type="button" data-action="reset-view" aria-label="Reset">&#8226;</button>
                <button type="button" data-move="1,0" aria-label="Right">&#9654;</button>
                <span></span><button type="button" data-move="0,1" aria-label="Back">&#9660;</button><span></span>
            </div>

            <div class="kw-bottombar">
                <div class="kw-presets" role="group" aria-label="Guided Camera Presets">
                    ${KITCHEN_PRESETS.map((p) => `
                        <button type="button" class="kw-preset-btn${p.id === this.activePresetId ? ' is-active' : ''}" data-preset="${escapeHtml(p.id)}" title="${escapeHtml(p.description)}">${escapeHtml(p.shortLabel)}</button>
                    `).join('')}
                </div>
                <div class="kw-hint-pill" data-role="hint-pill">Drag to look &bull; WASD / Arrows to walk &bull; Click floor to step</div>
            </div>

            <div class="kw-status" data-role="status">
                <div class="kw-status-card">
                    <div class="kw-status-title" data-role="status-title">Loading Kitchen Walkthrough&hellip;</div>
                    <div class="kw-status-desc" data-role="status-desc">Preparing Cycles-baked 3D scene and PBR reflections.</div>
                    <div class="kw-progress-track">
                        <div class="kw-progress-bar" data-role="progress-bar"></div>
                    </div>
                    <div class="kw-status-actions">
                        <button type="button" class="kw-btn" data-action="retry-load">Retry Load</button>
                        <button type="button" class="kw-btn" data-action="dismiss-status">View Specs</button>
                    </div>
                </div>
            </div>
        `;

        this.shadow.append(styleEl, root);
        this.els = {
            root,
            canvasWrap: root.querySelector('[data-role="canvas-wrap"]'),
            pinsLayer: root.querySelector('[data-role="pins-layer"]'),
            drawer: root.querySelector('[data-role="specs-drawer"]'),
            hintPill: root.querySelector('[data-role="hint-pill"]'),
            touchpad: root.querySelector('[data-role="touchpad"]'),
            status: root.querySelector('[data-role="status"]'),
            statusTitle: root.querySelector('[data-role="status-title"]'),
            statusDesc: root.querySelector('[data-role="status-desc"]'),
            progressBar: root.querySelector('[data-role="progress-bar"]'),
            modeBtns: [...root.querySelectorAll('[data-mode]')],
            presetBtns: [...root.querySelectorAll('[data-preset]')],
            pinsBtn: root.querySelector('[data-action="toggle-pins"]'),
            specsBtn: root.querySelector('[data-action="toggle-specs"]'),
        };

        this._build3DPinsDOM();
    }

    _build3DPinsDOM() {
        const allPinned = [
            ...KITCHEN_DIMENSIONS.confirmed,
            ...KITCHEN_DIMENSIONS.estimated.filter((d) => Array.isArray(d.anchor)),
        ];
        this.pinRecords = allPinned.map((item) => {
            const el = document.createElement('button');
            el.type = 'button';
            const isConfirmed = item.confidence === 'CONFIRMED';
            el.className = `kw-pin ${isConfirmed ? 'kw-pin--confirmed' : 'kw-pin--estimated'}`;
            el.innerHTML = `<span class="kw-pin-dot"></span><span>${escapeHtml(item.pinLabel || item.label)}</span>`;
            el.title = `${item.confidence}: ${item.value} — ${item.note}`;
            el.addEventListener('click', () => this.setSpecsOpen(true));
            this.els.pinsLayer.appendChild(el);
            return {
                el,
                anchor: new THREE.Vector3(...item.anchor),
            };
        });
    }

    _initThree() {
        this.scene = new THREE.Scene();
        this.backdropTexture = createDaylightBackdropTexture();
        this.scene.background = this.backdropTexture || new THREE.Color('#D5E3EF');

        const width = Math.max(1, this.els.canvasWrap.clientWidth || 960);
        const height = Math.max(1, this.els.canvasWrap.clientHeight || 600);

        this.camera = new THREE.PerspectiveCamera(52, width / height, 0.05, 60);
        this.camera.rotation.order = 'YXZ';

        try {
            this.renderer = new THREE.WebGLRenderer({
                antialias: true,
                powerPreference: 'high-performance',
            });
            this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
            this.renderer.setSize(width, height, false);
            configureRendererForAgX(this.renderer, { exposure: this.options.exposure });
            this.els.canvasWrap.appendChild(this.renderer.domElement);

            this.pmremTarget = createKitchenEnvironment(this.renderer);
            this.scene.environment = this.pmremTarget.texture;
            this.webglReady = true;
        } catch (err) {
            this.webglReady = false;
            this._showErrorState(
                'WebGL Context Unavailable',
                `Could not initialize WebGL 3D rendering (${err?.message || 'GPU context error'}). You can still inspect confirmed/estimated dimensions and finishes.`
            );
            return;
        }

        // Subtle fallback ambient light only before/without lightmapped meshes;
        // real scene lighting comes from Cycles lightmaps + RoomEnvironment IBL.
        this.fallbackLight = new THREE.HemisphereLight(0xfff6ea, 0x3b352d, 0.35);
        this.scene.add(this.fallbackLight);

        this.orbitControls = new OrbitControls(this.camera, this.renderer.domElement);
        this.orbitControls.enableDamping = true;
        this.orbitControls.dampingFactor = 0.07;
        this.orbitControls.target.set(...WALKTHROUGH_BOUNDS.orbitTarget);
        this.orbitControls.minDistance = 0.55;
        this.orbitControls.maxDistance = 5.8;
        this.orbitControls.maxPolarAngle = Math.PI * 0.495;
        this.orbitControls.minPolarAngle = 0.15;
        this.orbitControls.enabled = false;

        this._createWalkthroughMarkers();
        this._createExteriorView();
        this._createRealTimeLights();
        this._createPlanarReflections();
        this.raycaster = new THREE.Raycaster();
        this.modelGroup = new THREE.Group();
        this.modelGroup.name = 'KitchenModelRoot';
        this.scene.add(this.modelGroup);
    }

    _createPlanarReflections() {
        const reflGroup = new THREE.Group();
        reflGroup.name = 'RealTimePlanarReflectors';

        // 1. Polished White Marble Floor (Y = 0.002)
        reflGroup.add(createPlanarReflector({
            width: 0.90,
            height: 2.80,
            position: [1.05, 0.002, -1.40],
            reflectivity: 0.34,
            fresnelBias: 0.14,
            tint: 0xfaf8f5,
            textureSize: 512,
        }));

        // 2. Left Black Granite Countertop (front & rear of sink cutout at Z = [-1.72, -2.28])
        reflGroup.add(createPlanarReflector({
            width: 0.58,
            height: 1.72,
            position: [0.31, 0.8515, -0.86],
            reflectivity: 0.62,
            fresnelBias: 0.24,
            tint: 0xffffff,
            textureSize: 512,
        }));
        reflGroup.add(createPlanarReflector({
            width: 0.58,
            height: 0.52,
            position: [0.31, 0.8515, -2.54],
            reflectivity: 0.62,
            fresnelBias: 0.24,
            tint: 0xffffff,
            textureSize: 512,
        }));

        // 3. Right Black Granite Countertop (cooking bay Y_blender=[1.35, 2.80])
        reflGroup.add(createPlanarReflector({
            width: 0.58,
            height: 1.45,
            position: [1.79, 0.8515, -2.075],
            reflectivity: 0.58,
            fresnelBias: 0.22,
            tint: 0xffffff,
            textureSize: 512,
        }));

        this.scene.add(reflGroup);
    }

    _createRealTimeLights() {
        const lightsGroup = new THREE.Group();
        lightsGroup.name = 'RealTimeSpecAndShadowLights';

        // Warm 3000K recessed ceiling downlight specular + soft fill points
        for (const zPos of [-0.55, -1.40, -2.25]) {
            const pt = new THREE.PointLight(0xffdfb8, 1.15, 5.5, 1.6);
            pt.position.set(1.05, 2.52, zPos);
            lightsGroup.add(pt);
        }

        // Warm 3000K under-shelf & Faber hood accent lights (for real-time specular on counters/hob/faucet)
        const leftShelfLight = new THREE.PointLight(0xffd29a, 1.35, 3.2, 1.8);
        leftShelfLight.position.set(0.32, 1.36, -1.40);
        lightsGroup.add(leftShelfLight);

        const hoodLight = new THREE.PointLight(0xffdfb8, 1.45, 2.8, 1.8);
        hoodLight.position.set(1.78, 1.42, -1.80);
        lightsGroup.add(hoodLight);

        // Crisp natural daylight streaming through rear window with soft shadows
        const winLight = new THREE.DirectionalLight(0xf2f7ff, 1.45);
        winLight.position.set(1.25, 2.15, -4.20);
        winLight.target.position.set(1.05, 0.70, -0.90);
        winLight.castShadow = true;
        winLight.shadow.mapSize.set(2048, 2048);
        winLight.shadow.camera.near = 0.5;
        winLight.shadow.camera.far = 9.0;
        winLight.shadow.camera.left = -1.6;
        winLight.shadow.camera.right = 1.6;
        winLight.shadow.camera.top = 2.0;
        winLight.shadow.camera.bottom = -1.2;
        winLight.shadow.bias = -0.0005;
        lightsGroup.add(winLight);
        lightsGroup.add(winLight.target);

        this.scene.add(lightsGroup);
    }

    _createExteriorView() {
        const extGroup = new THREE.Group();
        extGroup.name = 'ExteriorViewBackdrop';

        // Soft blue daylight sky backdrop behind rear window
        const skyGeo = new THREE.PlaneGeometry(24, 14);
        const skyMat = new THREE.MeshBasicMaterial({ color: 0xa6c4e2 });
        const sky = new THREE.Mesh(skyGeo, skyMat);
        sky.position.set(1.2, 4.0, -18.0);
        extGroup.add(sky);

        // Distant sunlit city building silhouettes
        const bldgMat = new THREE.MeshBasicMaterial({ color: 0xc9cdd2 });
        const bldgSpecs = [
            [-2.2, 1.4, -14.5, 2.6, 5.2],
            [0.6, 1.8, -15.5, 2.8, 6.0],
            [3.2, 1.2, -14.0, 2.4, 4.8],
        ];
        for (const [bx, by, bz, bw, bh] of bldgSpecs) {
            const b = new THREE.Mesh(new THREE.BoxGeometry(bw, bh, 1.0), bldgMat);
            b.position.set(bx, by, bz);
            extGroup.add(b);
        }

        // Lush green tree canopy below window horizon
        const leafMatA = new THREE.MeshBasicMaterial({ color: 0x5c8046 });
        const leafMatB = new THREE.MeshBasicMaterial({ color: 0x486b36 });
        const treeSpecs = [
            [-0.4, 0.55, -8.5, 1.35, leafMatA],
            [1.1, 0.65, -9.2, 1.55, leafMatB],
            [2.4, 0.50, -8.2, 1.25, leafMatA],
            [0.3, 0.25, -7.2, 1.05, leafMatB],
            [1.8, 0.30, -7.4, 1.15, leafMatA],
        ];
        for (const [tx, ty, tz, tr, mat] of treeSpecs) {
            const t = new THREE.Mesh(new THREE.IcosahedronGeometry(tr, 2), mat);
            t.position.set(tx, ty, tz);
            t.scale.set(1.2, 0.85, 0.8);
            extGroup.add(t);
        }

        this.scene.add(extGroup);
    }

    _createWalkthroughMarkers() {
        this.markersGroup = new THREE.Group();
        this.markersGroup.name = 'WalkthroughWaypoints';

        const ringGeo = new THREE.RingGeometry(0.075, 0.105, 32);
        ringGeo.rotateX(-Math.PI / 2);
        const coreGeo = new THREE.CircleGeometry(0.045, 24);
        coreGeo.rotateX(-Math.PI / 2);

        for (const wp of FLOOR_WAYPOINTS) {
            const marker = new THREE.Group();
            marker.position.set(wp.x, 0.008, wp.z);
            marker.userData.waypoint = wp;

            const ringMat = new THREE.MeshBasicMaterial({
                color: 0xefe6d8,
                transparent: true,
                opacity: 0.58,
                depthWrite: false,
            });
            const coreMat = new THREE.MeshBasicMaterial({
                color: 0xd9b789,
                transparent: true,
                opacity: 0.38,
                depthWrite: false,
            });

            const ring = new THREE.Mesh(ringGeo, ringMat);
            const core = new THREE.Mesh(coreGeo, coreMat);
            ring.userData.waypoint = wp;
            core.userData.waypoint = wp;
            marker.add(ring, core);
            this.markersGroup.add(marker);
            this.waypointMeshes.push(ring, core);
        }

        // Subtle cursor hover ring on walkable floor
        const hoverGeo = new THREE.RingGeometry(0.08, 0.11, 32);
        hoverGeo.rotateX(-Math.PI / 2);
        const hoverMat = new THREE.MeshBasicMaterial({
            color: 0x34d399,
            transparent: true,
            opacity: 0.75,
            depthWrite: false,
        });
        this.floorHoverRing = new THREE.Mesh(hoverGeo, hoverMat);
        this.floorHoverRing.position.set(1.05, 0.01, -1.4);
        this.floorHoverRing.visible = false;
        this.markersGroup.add(this.floorHoverRing);

        this.scene.add(this.markersGroup);

        // Invisible fallback floor plane inside walkable corridor for click-to-step
        const hitGeo = new THREE.PlaneGeometry(
            WALKTHROUGH_BOUNDS.maxX - WALKTHROUGH_BOUNDS.minX,
            WALKTHROUGH_BOUNDS.maxZ - WALKTHROUGH_BOUNDS.minZ
        );
        hitGeo.rotateX(-Math.PI / 2);
        const hitMat = new THREE.MeshBasicMaterial({ visible: false });
        this.walkFloorFallback = new THREE.Mesh(hitGeo, hitMat);
        this.walkFloorFallback.position.set(
            (WALKTHROUGH_BOUNDS.minX + WALKTHROUGH_BOUNDS.maxX) * 0.5,
            0.004,
            (WALKTHROUGH_BOUNDS.minZ + WALKTHROUGH_BOUNDS.maxZ) * 0.5
        );
        this.scene.add(this.walkFloorFallback);
    }

    _bindEvents() {
        const root = this.els.root;

        // UI buttons
        root.addEventListener('click', (e) => {
            const modeBtn = e.target.closest('[data-mode]');
            if (modeBtn) {
                this.setMode(modeBtn.dataset.mode);
                return;
            }
            const presetBtn = e.target.closest('[data-preset]');
            if (presetBtn) {
                this.goToPreset(presetBtn.dataset.preset);
                return;
            }
            const actionBtn = e.target.closest('[data-action]');
            if (actionBtn) {
                const action = actionBtn.dataset.action;
                if (action === 'toggle-pins') this.setPinsVisible(!this.pinsVisible);
                else if (action === 'toggle-specs') this.setSpecsOpen(!this.specsOpen);
                else if (action === 'close-specs') this.setSpecsOpen(false);
                else if (action === 'reset-view') this.goToPreset(this.activePresetId || 'entrance');
                else if (action === 'retry-load') this.loadModel(this.options.src);
                else if (action === 'dismiss-status') {
                    this.els.status.classList.add('is-hidden');
                    this.setSpecsOpen(true);
                }
            }
        });

        // Mobile touch pad buttons
        this.els.touchpad.addEventListener('pointerdown', (e) => {
            const btn = e.target.closest('[data-move]');
            if (!btn) return;
            const [x, z] = btn.dataset.move.split(',').map(Number);
            this.touchMoveVec = { x, z };
        });
        const clearTouchMove = () => {
            this.touchMoveVec = { x: 0, z: 0 };
        };
        this.els.touchpad.addEventListener('pointerup', clearTouchMove);
        this.els.touchpad.addEventListener('pointercancel', clearTouchMove);
        this.els.touchpad.addEventListener('pointerleave', clearTouchMove);

        // Pointer drag look + floor click teleport
        const wrap = this.els.canvasWrap;
        wrap.addEventListener('pointerdown', (e) => {
            if (this.mode !== 'walkthrough') return;
            this.pointerState.active = true;
            this.pointerState.moved = false;
            this.pointerState.downX = e.clientX;
            this.pointerState.downY = e.clientY;
            this.pointerState.lastX = e.clientX;
            this.pointerState.lastY = e.clientY;
            wrap.classList.add('is-dragging');
            try {
                wrap.setPointerCapture(e.pointerId);
            } catch (_) {
                // ignore synthetic pointer events
            }
        });

        wrap.addEventListener('pointermove', (e) => {
            if (this.mode === 'walkthrough' && this.pointerState.active) {
                const dx = e.clientX - this.pointerState.lastX;
                const dy = e.clientY - this.pointerState.lastY;
                if (Math.hypot(e.clientX - this.pointerState.downX, e.clientY - this.pointerState.downY) > 5) {
                    this.pointerState.moved = true;
                }
                this.pointerState.lastX = e.clientX;
                this.pointerState.lastY = e.clientY;

                this.transition = null;
                this.walkState.goalYaw -= dx * 0.0034;
                this.walkState.goalPitch = clamp(this.walkState.goalPitch - dy * 0.0028, -1.10, 1.10);
                return;
            }

            if (this.mode === 'walkthrough' && this.webglReady) {
                this._updateFloorHover(e.clientX, e.clientY);
            }
        });

        const endPointer = (e) => {
            if (!this.pointerState.active) return;
            this.pointerState.active = false;
            wrap.classList.remove('is-dragging');
            if (this.mode === 'walkthrough' && !this.pointerState.moved) {
                this._handleFloorClick(e.clientX, e.clientY);
            }
        };
        wrap.addEventListener('pointerup', endPointer);
        wrap.addEventListener('pointercancel', endPointer);

        // Keyboard WASD / Arrow / 1-5 shortcuts
        this._onKeyDown = (e) => {
            const path = e.composedPath ? e.composedPath() : [];
            const activeEl = document.activeElement;
            const inInput = activeEl && /^(INPUT|TEXTAREA|SELECT)$/i.test(activeEl.tagName);
            if (inInput) return;
            // Respond to keys when mouse is inside or host/document is focused
            const code = e.code;
            if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ShiftLeft', 'ShiftRight'].includes(code)) {
                if (this.mode === 'walkthrough') {
                    this.keysPressed.add(code);
                    this.transition = null;
                }
                if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(code) && path.includes(this.host)) {
                    e.preventDefault();
                }
            }
            if (code >= 'Digit1' && code <= 'Digit5') {
                const idx = Number(code.replace('Digit', '')) - 1;
                if (KITCHEN_PRESETS[idx]) {
                    this.goToPreset(KITCHEN_PRESETS[idx].id);
                }
            }
        };
        this._onKeyUp = (e) => {
            this.keysPressed.delete(e.code);
        };
        window.addEventListener('keydown', this._onKeyDown);
        window.addEventListener('keyup', this._onKeyUp);

        // ResizeObserver for responsive embedding
        this.resizeObserver = new ResizeObserver(() => this._handleResize());
        this.resizeObserver.observe(this.els.root);
    }

    _handleResize() {
        if (!this.webglReady || this.disposed) return;
        const w = Math.max(1, this.els.canvasWrap.clientWidth);
        const h = Math.max(1, this.els.canvasWrap.clientHeight);
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h, false);
    }

    _raycastWalkFloor(clientX, clientY) {
        if (!this.webglReady) return null;
        const rect = this.els.canvasWrap.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return null;
        const ndc = new THREE.Vector2(
            ((clientX - rect.left) / rect.width) * 2 - 1,
            -((clientY - rect.top) / rect.height) * 2 + 1
        );
        this.raycaster.setFromCamera(ndc, this.camera);

        // Check waypoint discs first
        const wpHits = this.raycaster.intersectObjects(this.waypointMeshes, false);
        if (wpHits.length > 0 && wpHits[0].object.userData.waypoint) {
            const wp = wpHits[0].object.userData.waypoint;
            return { x: wp.x, z: wp.z };
        }

        // Raycast onto Floor_* meshes from loaded GLB, else walkable floor fallback
        const targets = this.floorMeshes.length > 0 ? this.floorMeshes : [this.walkFloorFallback];
        const hits = this.raycaster.intersectObjects(targets, false);
        if (hits.length > 0) {
            const pt = hits[0].point;
            return {
                x: clamp(pt.x, WALKTHROUGH_BOUNDS.minX, WALKTHROUGH_BOUNDS.maxX),
                z: clamp(pt.z, WALKTHROUGH_BOUNDS.minZ, WALKTHROUGH_BOUNDS.maxZ),
            };
        }
        return null;
    }

    _updateFloorHover(clientX, clientY) {
        if (!this.floorHoverRing) return;
        const pt = this._raycastWalkFloor(clientX, clientY);
        if (pt) {
            this.floorHoverRing.position.set(pt.x, 0.011, pt.z);
            this.floorHoverRing.visible = true;
        } else {
            this.floorHoverRing.visible = false;
        }
    }

    _handleFloorClick(clientX, clientY) {
        const pt = this._raycastWalkFloor(clientX, clientY);
        if (!pt) return;
        this.transition = null;
        this.walkState.goalPos.set(pt.x, WALKTHROUGH_BOUNDS.eyeHeight, pt.z);
    }

    loadModel(src) {
        if (!this.webglReady) return;
        this.options.src = src;
        this.modelLoaded = false;
        this.host.dataset.state = 'loading';
        delete this.host.dataset.ready;

        this.els.status.classList.remove('is-hidden', 'is-error');
        this.els.statusTitle.textContent = 'Loading Kitchen Walkthrough…';
        this.els.statusDesc.textContent = `Fetching ${src}`;
        this.els.progressBar.style.width = '10%';

        // Clear previously loaded model cleanly
        while (this.modelGroup.children.length > 0) {
            const child = this.modelGroup.children.pop();
            this.modelGroup.remove(child);
        }
        this.floorMeshes = [];

        const loader = new GLTFLoader();
        loader.load(
            src,
            (gltf) => {
                if (this.disposed) return;
                const sceneRoot = gltf.scene || gltf.scenes?.[0];
                if (!sceneRoot) {
                    this.host.dataset.state = 'error';
                    this._showErrorState('Empty glTF Scene', 'The GLB file loaded, but contains no renderable scene.');
                    return;
                }

                const stats = applyCyclesLightmapAndPBR(sceneRoot, {
                    lightmapIntensity: this.options.lightmapIntensity,
                });

                sceneRoot.traverse((obj) => {
                    if (obj.isMesh) {
                        obj.castShadow = !/glass|led|lightstrip/i.test(obj.name);
                        obj.receiveShadow = !/glass|led|lightstrip/i.test(obj.name);
                        if (/^floor/i.test(obj.name)) {
                            this.floorMeshes.push(obj);
                        }
                    }
                });

                // Disable fallback fill light once Cycles lightmaps are bound
                if (stats.lightmappedMaterials > 0 && this.fallbackLight) {
                    this.fallbackLight.intensity = 0.0;
                }

                this.modelGroup.add(sceneRoot);

                // Capture real 360-degree interior environment map for true reflections on granite, marble & steel
                try {
                    const cubeRT = new THREE.WebGLCubeRenderTarget(256, {
                        type: THREE.HalfFloatType,
                        generateMipmaps: true,
                        minFilter: THREE.LinearMipmapLinearFilter,
                    });
                    const cubeCam = new THREE.CubeCamera(0.08, 30, cubeRT);
                    cubeCam.position.set(1.05, 1.25, -1.40);
                    cubeCam.update(this.renderer, this.scene);
                    const pmrem = new THREE.PMREMGenerator(this.renderer);
                    pmrem.compileCubemapShader();
                    const realEnv = pmrem.fromCubemap(cubeRT.texture);
                    if (this.pmremTarget) this.pmremTarget.dispose();
                    this.pmremTarget = realEnv;
                    this.scene.environment = realEnv.texture;
                    cubeRT.dispose();
                    pmrem.dispose();
                } catch (envErr) {
                    console.warn('CubeCamera PMREM fallback:', envErr);
                }
                this.modelLoaded = true;
                this.host.dataset.state = 'ready';
                this.host.dataset.ready = 'true';
                this.els.progressBar.style.width = '100%';
                this.els.status.classList.add('is-hidden');

                this.host.dispatchEvent(new CustomEvent('kitchen-loaded', {
                    detail: { src, stats },
                    bubbles: true,
                    composed: true,
                }));
            },
            (xhr) => {
                if (this.disposed) return;
                if (xhr && xhr.lengthComputable && xhr.total > 0) {
                    const pct = clamp(Math.round((xhr.loaded / xhr.total) * 100), 8, 98);
                    this.els.progressBar.style.width = `${pct}%`;
                    const mbLoaded = (xhr.loaded / (1024 * 1024)).toFixed(1);
                    const mbTotal = (xhr.total / (1024 * 1024)).toFixed(1);
                    this.els.statusDesc.textContent = `Streaming Cycles-baked scene (${mbLoaded} / ${mbTotal} MB)`;
                }
            },
            (err) => {
                if (this.disposed) return;
                this.host.dataset.state = 'error';
                delete this.host.dataset.ready;
                const msg = err?.message || 'Unable to load 3D asset.';
                this._showErrorState(
                    '3D Model Asset Unavailable',
                    `Could not load "${src}" (${msg}). Ensure kitchen_walkthrough.glb is exported and served over HTTP.`
                );
                this.host.dispatchEvent(new CustomEvent('kitchen-error', {
                    detail: { src, error: msg },
                    bubbles: true,
                    composed: true,
                }));
            }
        );
    }

    getCameraState() {
        if (!this.camera) return null;
        const target = this.mode === 'orbit' && this.orbitControls
            ? this.orbitControls.target.toArray()
            : (() => {
                const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
                return [
                    this.camera.position.x + fwd.x,
                    this.camera.position.y + fwd.y,
                    this.camera.position.z + fwd.z,
                ];
            })();
        return {
            mode: this.mode,
            activePresetId: this.activePresetId,
            position: this.camera.position.toArray(),
            target,
            fov: this.camera.fov,
        };
    }

    _showErrorState(title, description) {
        this.els.status.classList.remove('is-hidden');
        this.els.status.classList.add('is-error');
        this.els.statusTitle.textContent = title;
        this.els.statusDesc.textContent = description;
    }

    _applyPresetImmediate(preset) {
        if (!this.camera) return;
        const angles = computeYawPitchFromLook(preset.position, preset.target);
        this.walkState.pos.set(...preset.position);
        this.walkState.goalPos.set(...preset.position);
        this.walkState.yaw = angles.yaw;
        this.walkState.goalYaw = angles.yaw;
        this.walkState.pitch = angles.pitch;
        this.walkState.goalPitch = angles.pitch;
        this.walkState.fov = preset.fov;
        this.walkState.goalFov = preset.fov;
        const targetFov = this._effectiveFov(preset.fov);
        this.walkState.fov = targetFov;
        this.walkState.goalFov = targetFov;
        this.camera.position.copy(this.walkState.pos);
        this.camera.rotation.set(this.walkState.pitch, this.walkState.yaw, 0, 'YXZ');
        this.camera.fov = targetFov;
        this.camera.updateProjectionMatrix();
    }

    _effectiveFov(baseFov) {
        const aspect = this.camera?.aspect || 1;
        return aspect < 1.0 ? Math.min(82, baseFov / Math.pow(aspect, 0.42)) : baseFov;
    }

    goToPreset(presetId) {
        const preset = KITCHEN_PRESETS.find((p) => p.id === presetId);
        if (!preset) return;
        this.activePresetId = preset.id;

        for (const btn of this.els.presetBtns) {
            btn.classList.toggle('is-active', btn.dataset.preset === preset.id);
        }

        const angles = computeYawPitchFromLook(preset.position, preset.target);
        if (this.mode === 'orbit') {
            this.transition = {
                type: 'orbit',
                startPos: this.camera.position.clone(),
                endPos: new THREE.Vector3(...preset.position),
                startTarget: this.orbitControls.target.clone(),
                endTarget: new THREE.Vector3(...preset.target),
                startFov: this.camera.fov,
                endFov: this._effectiveFov(preset.fov),
                elapsed: 0,
                duration: 0.75,
            };
        } else {
            this.walkState.goalPos.set(...preset.position);
            // Shortest angular path for yaw
            let dyaw = angles.yaw - this.walkState.yaw;
            while (dyaw > Math.PI) dyaw -= Math.PI * 2;
            while (dyaw < -Math.PI) dyaw += Math.PI * 2;
            this.walkState.goalYaw = this.walkState.yaw + dyaw;
            this.walkState.goalPitch = angles.pitch;
            this.walkState.goalFov = preset.fov;
        }
    }

    setMode(nextMode, opts = {}) {
        const normalized = nextMode === 'orbit' ? 'orbit' : 'walkthrough';
        this.mode = normalized;

        for (const btn of this.els.modeBtns) {
            btn.classList.toggle('is-active', btn.dataset.mode === normalized);
        }
        this.els.canvasWrap.classList.toggle('is-orbit', normalized === 'orbit');
        this.els.touchpad.classList.toggle('is-visible', normalized === 'walkthrough');
        if (this.markersGroup) {
            this.markersGroup.visible = normalized === 'walkthrough';
        }
        if (this.els.hintPill) {
            this.els.hintPill.textContent = normalized === 'walkthrough'
                ? 'Drag to look • WASD / Arrows to walk • Click floor to step'
                : 'Drag to orbit • Scroll to zoom • Right-drag to pan';
        }

        if (!this.webglReady) return;
        this.transition = null;

        if (normalized === 'orbit') {
            this.orbitControls.enabled = true;
            if (!opts.silent) {
                this.transition = {
                    type: 'orbit',
                    startPos: this.camera.position.clone(),
                    endPos: new THREE.Vector3(1.05, 2.12, -0.16),
                    startTarget: this.orbitControls.target.clone(),
                    endTarget: new THREE.Vector3(...WALKTHROUGH_BOUNDS.orbitTarget),
                    startFov: this.camera.fov,
                    endFov: 58,
                    elapsed: 0,
                    duration: 0.75,
                };
            } else {
                this.camera.position.set(1.05, 2.12, -0.16);
                this.camera.fov = 58;
                this.camera.updateProjectionMatrix();
                this.orbitControls.target.set(...WALKTHROUGH_BOUNDS.orbitTarget);
                this.orbitControls.update();
            }
        } else {
            this.orbitControls.enabled = false;
            const clampedX = clamp(this.camera.position.x, WALKTHROUGH_BOUNDS.minX, WALKTHROUGH_BOUNDS.maxX);
            const clampedZ = clamp(this.camera.position.z, WALKTHROUGH_BOUNDS.minZ, WALKTHROUGH_BOUNDS.maxZ);
            if (!opts.silent) {
                this.walkState.pos.copy(this.camera.position);
                this.walkState.goalPos.set(clampedX, WALKTHROUGH_BOUNDS.eyeHeight, clampedZ);
                const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
                const targetPt = [
                    this.camera.position.x + forward.x,
                    this.camera.position.y + forward.y,
                    this.camera.position.z + forward.z,
                ];
                const angles = computeYawPitchFromLook(
                    [this.camera.position.x, this.camera.position.y, this.camera.position.z],
                    targetPt
                );
                this.walkState.yaw = angles.yaw;
                this.walkState.goalYaw = angles.yaw;
                this.walkState.pitch = angles.pitch;
                this.walkState.goalPitch = clamp(angles.pitch, -0.18, 0.25);
                this.walkState.fov = this.camera.fov;
                this.walkState.goalFov = 52;
            }
        }
    }

    setPinsVisible(visible) {
        this.pinsVisible = false;
        if (this.els.pinsLayer) this.els.pinsLayer.classList.add('is-hidden');
        if (this.els.pinsBtn) {
            this.els.pinsBtn.classList.remove('is-active');
            this.els.pinsBtn.setAttribute('aria-pressed', 'false');
        }
    }

    setSpecsOpen(open) {
        this.specsOpen = Boolean(open);
        if (this.els.drawer) this.els.drawer.classList.toggle('is-open', this.specsOpen);
        if (this.els.specsBtn) {
            this.els.specsBtn.classList.toggle('is-active', this.specsOpen);
            this.els.specsBtn.setAttribute('aria-pressed', String(this.specsOpen));
        }
    }

    _updateWalkthrough(dt) {
        // Compute keyboard + touch movement input along camera horizontal forward/right
        let moveForward = 0;
        let moveRight = 0;
        if (this.keysPressed.has('KeyW') || this.keysPressed.has('ArrowUp')) moveForward += 1;
        if (this.keysPressed.has('KeyS') || this.keysPressed.has('ArrowDown')) moveForward -= 1;
        if (this.keysPressed.has('KeyD') || this.keysPressed.has('ArrowRight')) moveRight += 1;
        if (this.keysPressed.has('KeyA') || this.keysPressed.has('ArrowLeft')) moveRight -= 1;

        moveForward -= this.touchMoveVec.z;
        moveRight += this.touchMoveVec.x;

        if (moveForward !== 0 || moveRight !== 0) {
            const len = Math.hypot(moveForward, moveRight);
            moveForward /= len;
            moveRight /= len;

            const speed = (this.keysPressed.has('ShiftLeft') || this.keysPressed.has('ShiftRight')) ? 1.85 : 1.15;
            const sinY = Math.sin(this.walkState.goalYaw);
            const cosY = Math.cos(this.walkState.goalYaw);

            // Forward in Three.js (-Z rotated by yaw) = (-sinY, 0, -cosY)
            // Right = (cosY, 0, -sinY)
            const vx = (-sinY * moveForward + cosY * moveRight) * speed * dt;
            const vz = (-cosY * moveForward - sinY * moveRight) * speed * dt;

            this.walkState.goalPos.x = clamp(this.walkState.goalPos.x + vx, WALKTHROUGH_BOUNDS.minX, WALKTHROUGH_BOUNDS.maxX);
            this.walkState.goalPos.z = clamp(this.walkState.goalPos.z + vz, WALKTHROUGH_BOUNDS.minZ, WALKTHROUGH_BOUNDS.maxZ);
            this.walkState.goalPos.y = WALKTHROUGH_BOUNDS.eyeHeight;
        }

        const alpha = 1 - Math.exp(-9.0 * dt);
        this.walkState.pos.lerp(this.walkState.goalPos, alpha);
        this.walkState.yaw += (this.walkState.goalYaw - this.walkState.yaw) * alpha;
        this.walkState.pitch += (this.walkState.goalPitch - this.walkState.pitch) * alpha;
        this.walkState.fov += (this.walkState.goalFov - this.walkState.fov) * alpha;

        this.camera.position.copy(this.walkState.pos);
        this.camera.rotation.set(this.walkState.pitch, this.walkState.yaw, 0, 'YXZ');
        if (Math.abs(this.camera.fov - this.walkState.fov) > 0.01) {
            this.camera.fov = this.walkState.fov;
            this.camera.updateProjectionMatrix();
        }
    }

    _updateOrbit(dt) {
        if (this.transition && this.transition.type === 'orbit') {
            this.transition.elapsed += dt;
            const rawT = clamp(this.transition.elapsed / this.transition.duration, 0, 1);
            const t = rawT < 0.5 ? 2 * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 2) / 2;
            this.camera.position.lerpVectors(this.transition.startPos, this.transition.endPos, t);
            this.orbitControls.target.lerpVectors(this.transition.startTarget, this.transition.endTarget, t);
            this.camera.fov = THREE.MathUtils.lerp(this.transition.startFov, this.transition.endFov, t);
            this.camera.updateProjectionMatrix();
            if (rawT >= 1) this.transition = null;
        }
        this.orbitControls.update();
    }

    _updateProjectedPins() {
        if (!this.pinsVisible || !this.webglReady) return;
        const w = this.els.canvasWrap.clientWidth;
        const h = this.els.canvasWrap.clientHeight;
        if (w <= 0 || h <= 0) return;

        const proj = new THREE.Vector3();
        const camFwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
        const toPin = new THREE.Vector3();

        for (const rec of this.pinRecords) {
            toPin.subVectors(rec.anchor, this.camera.position);
            if (toPin.dot(camFwd) <= 0.15) {
                rec.el.style.opacity = '0';
                rec.el.style.pointerEvents = 'none';
                continue;
            }
            proj.copy(rec.anchor).project(this.camera);
            const sx = (proj.x * 0.5 + 0.5) * w;
            const sy = (-proj.y * 0.5 + 0.5) * h;
            if (sx < 40 || sx > w - 40 || sy < 48 || sy > h - 48 || proj.z > 1) {
                rec.el.style.opacity = '0';
                rec.el.style.pointerEvents = 'none';
                continue;
            }
            rec.el.style.left = `${sx.toFixed(1)}px`;
            rec.el.style.top = `${sy.toFixed(1)}px`;
            rec.el.style.opacity = '1';
            rec.el.style.pointerEvents = 'auto';
        }
    }

    _startLoop() {
        let lastTime = performance.now();
        const tick = (now) => {
            if (this.disposed) return;
            this.rafId = requestAnimationFrame(tick);
            const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
            lastTime = now;

            if (!this.webglReady) return;

            if (this.mode === 'walkthrough') {
                this._updateWalkthrough(dt);
            } else {
                this._updateOrbit(dt);
            }

            this._updateProjectedPins();
            this.renderer.render(this.scene, this.camera);
        };
        this.rafId = requestAnimationFrame(tick);
    }

    dispose() {
        if (this.disposed) return;
        this.disposed = true;
        if (this.rafId) cancelAnimationFrame(this.rafId);
        if (this.resizeObserver) this.resizeObserver.disconnect();
        window.removeEventListener('keydown', this._onKeyDown);
        window.removeEventListener('keyup', this._onKeyUp);
        if (this.orbitControls) this.orbitControls.dispose();
        if (this.pmremTarget) this.pmremTarget.dispose();
        if (this.backdropTexture) this.backdropTexture.dispose();
        if (this.scene) {
            this.scene.traverse((obj) => {
                if (obj.geometry) obj.geometry.dispose();
                if (obj.material) {
                    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
                    for (const m of mats) {
                        if (m && typeof m.dispose === 'function') m.dispose();
                    }
                }
            });
        }
        if (this.renderer) {
            this.renderer.dispose();
            this.renderer.domElement?.remove();
        }
    }
}

const BaseHTMLElement = typeof HTMLElement !== 'undefined' ? HTMLElement : class {};

export class KitchenWalkthroughElement extends BaseHTMLElement {
    static get observedAttributes() {
        return ['src', 'height', 'mode', 'show-pins', 'exposure', 'lightmap-intensity'];
    }

    constructor() {
        super();
        this._shadow = this.attachShadow({ mode: 'open' });
        this._controller = null;
    }

    connectedCallback() {
        if (this.hasAttribute('height')) {
            this.style.setProperty('--kw-height', this.getAttribute('height'));
        }
        if (!this._controller) {
            this._controller = new KitchenWalkthroughController(this._shadow, this, {
                src: this.getAttribute('src') || './assets/kitchen_walkthrough.glb',
                mode: this.getAttribute('mode') || 'walkthrough',
                showPins: this.hasAttribute('show-pins') && this.getAttribute('show-pins') !== 'false',
                exposure: this.hasAttribute('exposure') ? parseFloat(this.getAttribute('exposure')) : 1.0,
                lightmapIntensity: this.hasAttribute('lightmap-intensity') ? parseFloat(this.getAttribute('lightmap-intensity')) : 1.15,
            });
        }
    }

    disconnectedCallback() {
        if (this._controller) {
            this._controller.dispose();
            this._controller = null;
        }
    }

    attributeChangedCallback(name, oldValue, newValue) {
        if (oldValue === newValue) return;
        if (name === 'height' && newValue) {
            this.style.setProperty('--kw-height', newValue);
        }
        if (!this._controller) return;
        if (name === 'src' && newValue) this._controller.loadModel(newValue);
        else if (name === 'mode' && newValue) this._controller.setMode(newValue);
        else if (name === 'show-pins') this._controller.setPinsVisible(newValue !== null && newValue !== 'false');
        else if (name === 'exposure' && newValue !== null) {
            const val = parseFloat(newValue);
            if (Number.isFinite(val) && this._controller.renderer) {
                this._controller.options.exposure = val;
                this._controller.renderer.toneMappingExposure = val;
            }
        } else if (name === 'lightmap-intensity' && newValue !== null) {
            const val = parseFloat(newValue);
            if (Number.isFinite(val) && this._controller.modelGroup) {
                this._controller.options.lightmapIntensity = val;
                this._controller.modelGroup.traverse((obj) => {
                    if (!obj.isMesh) return;
                    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
                    for (const m of mats) {
                        if (m && m.lightMap) {
                            m.lightMapIntensity = val;
                            m.needsUpdate = true;
                        }
                    }
                });
            }
        }
    }

    get controller() {
        return this._controller;
    }

    getCameraState() {
        return this._controller?.getCameraState() ?? null;
    }

    setMode(mode) {
        this._controller?.setMode(mode);
    }

    goToPreset(presetId) {
        this._controller?.goToPreset(presetId);
    }

    setPinsVisible(visible) {
        this._controller?.setPinsVisible(visible);
    }

    setSpecsOpen(open) {
        this._controller?.setSpecsOpen(open);
    }
}

if (typeof customElements !== 'undefined' && !customElements.get('kitchen-walkthrough')) {
    customElements.define('kitchen-walkthrough', KitchenWalkthroughElement);
}

/**
 * Programmatic ES module mount helper for builder websites & frameworks.
 */
export function mountKitchenWalkthrough(container, options = {}) {
    const target = typeof container === 'string' ? document.querySelector(container) : container;
    if (!target) {
        throw new Error('mountKitchenWalkthrough: target container element not found.');
    }

    const el = document.createElement('kitchen-walkthrough');
    if (options.src) el.setAttribute('src', options.src);
    if (options.height) el.setAttribute('height', options.height);
    if (options.mode) el.setAttribute('mode', options.mode);
    if (options.showPins) el.setAttribute('show-pins', 'true');
    if (options.exposure !== undefined) el.setAttribute('exposure', String(options.exposure));
    if (options.lightmapIntensity !== undefined) {
        el.setAttribute('lightmap-intensity', String(options.lightmapIntensity));
    }

    target.innerHTML = '';
    target.appendChild(el);

    return {
        element: el,
        setMode: (m) => el.setMode(m),
        goToPreset: (id) => el.goToPreset(id),
        setPinsVisible: (v) => el.setPinsVisible(v),
        setSpecsOpen: (v) => el.setSpecsOpen(v),
        loadModel: (src) => el.setAttribute('src', src),
        dispose: () => el.remove(),
    };
}
