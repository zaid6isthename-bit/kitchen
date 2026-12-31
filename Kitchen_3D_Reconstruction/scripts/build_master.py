"""
build_master.py - Master pipeline runner for Kitchen_3D_Reconstruction.

Executes stages 01 through 08 sequentially inside Blender 5.3.1 headless mode
against the single authoritative Kitchen_Final_Photorealistic.blend master scene.

Usage:
    python build_master.py
    python build_master.py --from 1 --to 8
    python build_master.py --from 4 --to 7 --preview
    python build_master.py --from 1 --to 8 --with-qa
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPTS_DIR)
DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
DEFAULT_MASTER_BLEND = os.path.join(PROJECT_ROOT, "Kitchen_Final_Photorealistic.blend")

PIPELINE_STEPS: dict[int, tuple[str, str]] = {
    1: ("01_audit_and_arch.py", "M1: Architecture & Shell Verification"),
    2: ("02_cabinetry.py", "M2: Cabinetry & Countertop Precision"),
    3: ("03_appliances.py", "M3: Manufacturer-Grade Appliances"),
    4: ("04_materials.py", "M4: Physically Realistic PBR Materials"),
    5: ("05_lighting.py", "M5: Lighting & Exposure Design"),
    6: ("06_props.py", "M6: Environment, Foliage & Props"),
    7: ("07_render_cycles.py", "M7: Cycles Camera & Render Suite"),
    8: ("08_bake_and_export_glb.py", "M8: Lightmap Baking & GLB Export"),
}

QA_SCRIPT = "qa_inspect.py"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Kitchen 3D Reconstruction Blender 5.3.1 build pipeline sequentially."
    )
    parser.add_argument(
        "--from",
        dest="step_from",
        type=int,
        default=1,
        choices=range(1, 9),
        help="Starting pipeline step (1..8, default: 1).",
    )
    parser.add_argument(
        "--to",
        dest="step_to",
        type=int,
        default=8,
        choices=range(1, 9),
        help="Ending pipeline step (1..8, default: 8).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Pass '--preview' after '--' to 07_render_cycles.py for faster verification renders.",
    )
    parser.add_argument(
        "--with-qa",
        action="store_true",
        help="Run scripts/qa_inspect.py after the selected pipeline steps complete.",
    )
    parser.add_argument(
        "--blender",
        default=DEFAULT_BLENDER,
        help=f"Path to Blender 5.3 executable (default: {DEFAULT_BLENDER}).",
    )
    parser.add_argument(
        "--blend",
        default=DEFAULT_MASTER_BLEND,
        help=f"Authoritative master .blend path (must be Kitchen_Final_Photorealistic.blend).",
    )
    args = parser.parse_args(argv)
    if args.step_from > args.step_to:
        parser.error(f"--from ({args.step_from}) cannot be greater than --to ({args.step_to}).")
    return args


def run_blender_script(
    blender_exe: str,
    blend_path: str,
    script_path: str,
    label: str,
    script_args: list[str] | None = None,
) -> float:
    cmd = [
        blender_exe,
        "--background",
        blend_path,
        "--python",
        script_path,
        "--python-exit-code",
        "1",
    ]
    if script_args:
        cmd.append("--")
        cmd.extend(script_args)

    print(f"\n=== [{label}] ===")
    print("CMD:", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Pipeline step failed [{label}] ({os.path.basename(script_path)}) "
            f"with exit code {proc.returncode} after {elapsed:.1f}s."
        )
    print(f"--- [{label}] PASSED in {elapsed:.1f}s ---")
    return elapsed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    blender_exe = os.path.abspath(args.blender)
    blend_path = os.path.abspath(args.blend)
    master_abs = os.path.abspath(DEFAULT_MASTER_BLEND)

    if not os.path.isfile(blender_exe):
        print(f"ERROR: Blender executable not found: {blender_exe}", file=sys.stderr)
        return 2

    if os.path.normcase(blend_path) != os.path.normcase(master_abs):
        print(
            f"ERROR: Refusing non-authoritative .blend '{blend_path}'. "
            f"Master scene must be '{master_abs}'.",
            file=sys.stderr,
        )
        return 2

    if not os.path.isfile(blend_path):
        print(f"ERROR: Authoritative master .blend not found: {blend_path}", file=sys.stderr)
        return 2

    selected_steps = list(range(args.step_from, args.step_to + 1))
    missing_scripts = [
        os.path.join(SCRIPTS_DIR, PIPELINE_STEPS[s][0])
        for s in selected_steps
        if not os.path.isfile(os.path.join(SCRIPTS_DIR, PIPELINE_STEPS[s][0]))
    ]
    if args.with_qa and not os.path.isfile(os.path.join(SCRIPTS_DIR, QA_SCRIPT)):
        missing_scripts.append(os.path.join(SCRIPTS_DIR, QA_SCRIPT))

    if missing_scripts:
        print("ERROR: Missing required pipeline script(s):", file=sys.stderr)
        for ms in missing_scripts:
            print(f"  - {ms}", file=sys.stderr)
        return 2

    total_t0 = time.monotonic()
    timings: list[tuple[str, float]] = []

    try:
        for step_idx in selected_steps:
            script_name, label = PIPELINE_STEPS[step_idx]
            script_path = os.path.join(SCRIPTS_DIR, script_name)
            extra = ["--preview"] if (step_idx == 7 and args.preview) else None
            dt = run_blender_script(blender_exe, blend_path, script_path, label, extra)
            timings.append((label, dt))

        if args.with_qa:
            qa_path = os.path.join(SCRIPTS_DIR, QA_SCRIPT)
            dt = run_blender_script(
                blender_exe, blend_path, qa_path, "M10: Gate 1 Automated QA"
            )
            timings.append(("M10: Gate 1 Automated QA", dt))
    except RuntimeError as exc:
        print(f"\nBUILD FAILED: {exc}", file=sys.stderr)
        return 1

    total_dt = time.monotonic() - total_t0
    print("\n=== BUILD SUMMARY ===")
    for label, dt in timings:
        print(f"  PASS | {dt:6.1f}s | {label}")
    print(f"Total elapsed: {total_dt:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
