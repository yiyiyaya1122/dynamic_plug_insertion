"""Start the dual-arm MuJoCo electrical safety and overhead insertion scene."""

from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
from queue import SimpleQueue
import shutil
import time

from recording.store import write_json
from tasks.dual_arm_safety.runner import SafetyLineTask
from tasks.dual_arm_safety.scene import DEFAULT_CONFIG, ROOT, load_config
from simulation.mujoco.line_player import FPS, HEIGHT, WIDTH, Video, prepare_display


CAMERA_VIEWS = (
    ((1.80, .0, .56), 9.30, -20, -47),  # Entire loop
    ((.46, -.57, .87), 1.20, -62, -30),  # R1 pickup and loading
    ((.34, .04, .68), 2.28, -63, -48),   # Test shuttles
    ((.46, .57, .99), 1.62, 41, -32),
    ((.80, -.57, .94), .97, 90, -75),   # R2 probe and overhead insertion
)


def configure_camera(camera, view="cell"):
    if view == "cell":
        target, distance, azimuth, elevation = ((.53, -.05, .72), 3.05, -47, -35)
    else:
        index = {"loop": 0, "r1": 1, "pickup": 4}.get(view, view)
        target, distance, azimuth, elevation = CAMERA_VIEWS[index]
    camera.lookat[:] = target
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation


@contextmanager
def presentation(task, args, output):
    if args.viewer:
        import mujoco.viewer

        plant = task.plant
        views = SimpleQueue()

        def select_view(key):
            if ord("1") <= key < ord("1") + len(CAMERA_VIEWS):
                views.put(key - ord("1"))

        print("Views: 1 overview, 2 R1, 3 shuttles, 4 R2, 5 pickup", flush=True)
        with mujoco.viewer.launch_passive(plant.model, plant.data, key_callback=select_view) as viewer:
            configure_camera(viewer.cam, args.camera)
            start = time.monotonic()

            def sync():
                with viewer.lock():
                    while not views.empty():
                        configure_camera(viewer.cam, views.get_nowait())
                viewer.sync()

            def callback(run):
                if not viewer.is_running():
                    raise KeyboardInterrupt
                sync()
                time.sleep(max(0., start + run.time - time.monotonic()))

            yield callback
            while viewer.is_running():
                sync()
                time.sleep(.04)
    elif args.video:
        from PIL import Image, ImageDraw, ImageFont
        import mujoco
        import numpy as np

        plant = task.plant
        renderer = mujoco.Renderer(plant.model, width=WIDTH, height=HEIGHT, max_geom=9000)
        camera = mujoco.MjvCamera()
        configure_camera(camera, args.camera)
        writer = Video(output / "dual-arm-safety.mp4") if shutil.which("ffmpeg") else None
        frames = output / "video_frames"
        if writer is None:
            frames.mkdir()
            print(f"ffmpeg unavailable, saving {FPS} fps to {frames}", flush=True)
        next_frame = 0.
        frame_number = 0
        label_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
        detail_font = ImageFont.truetype("DejaVuSans.ttf", 13)

        def callback(run):
            nonlocal next_frame, frame_number
            if run.time + 1e-8 < next_frame:
                return
            renderer.update_scene(plant.data, camera=camera)
            image = Image.fromarray(renderer.render())
            annotation = ImageDraw.Draw(image)
            annotation.rectangle((0, 0, WIDTH, 58), fill="#192b3d")
            annotation.text((17, 7), "Dual-arm electrical safety station", font=label_font, fill="white")
            phase = f"{run.current_cycle + 1}/{run.cycles}   {run.stage.replace('_', ' ').capitalize()}   {run.time:.1f} s"
            annotation.text((18, 33), phase, font=detail_font, fill="#d2e0eb")
            names = {"flexiv_rizon4": "Rizon 4", "dobot_pulsa7": "PULSA 7"}
            model_label = "   /   ".join(f"{key.upper()} {names[arm.robot_id]}" for key, arm in plant.arms.items())
            annotation.text((WIDTH-272, 20), model_label, font=detail_font, fill="white")
            if writer is None:
                image.save(frames / f"{frame_number:05d}.jpg", quality=88)
            else:
                writer.write(np.asarray(image))
            frame_number += 1
            next_frame += 1 / FPS

        try:
            yield callback
        finally:
            renderer.close()
            if writer is not None:
                writer.close()
    else:
        yield None


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--camera", choices=["cell", "loop", "r1", "pickup"], default="cell")
    parser.add_argument("--cycles", type=int, choices=[1, 2], default=2)
    parser.add_argument("--test-result", choices=["pass", "fail"], default="pass",
                        help="Set the simulated electrical verdict after verified probe contact")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit", action="store_true", help="Check signed clearance and joint position on every physics step")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--viewer", action="store_true", help="Open the native MuJoCo viewer")
    display.add_argument("--video", action="store_true", help="Save an annotated MP4")
    args = parser.parse_args(argv)
    if args.viewer:
        prepare_display()
    elif args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output or ROOT / "results/dual_arm_safety" / timestamp
    output.mkdir(parents=True, exist_ok=False)
    config = load_config(args.config)
    task = SafetyLineTask(config, args.cycles, test_result=args.test_result, audit=args.audit)
    audit_passed = True
    with presentation(task, args, output) as callback:
        task.on_frame = callback
        report = task.run()
        write_json(output / "config.json", config)
        write_json(output / "summary.json", report)
        write_json(output / "events.json", task.events)
        write_json(output / "trajectory.json", task.rows)
        if task.audit is not None:
            import numpy as np

            audit = task.audit.report()
            write_json(output / "clearance_audit.json", audit)
            np.savez_compressed(output / "joint_audit.npz", time_s=task.audit.times, q_rad=task.audit.frames)
            audit_passed = (audit["joint_limits_ok"] and audit["collision_free_at_samples"]
                            and not audit["attachment_clearance"]["overlaps"])
            print(f"Clearance audit: {'passed' if audit_passed else 'failed'}, {audit['physics_samples']} samples",
                  flush=True)
        print(f"{report['status']}: {report['completed_cycles']}/{report['requested_cycles']} cycles, {report['elapsed_s']:.2f} s")
        print(f"Transfer peak error {report['peak_transfer_error_m'] * 1000:.2f} mm, probe peak {report['peak_probe_force_n']:.3f} N")
        if report["reason"]:
            print(report["reason"])
        print(output, flush=True)
    return 0 if report["status"] == "success" and audit_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
