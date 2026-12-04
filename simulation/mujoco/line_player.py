"""Play the washer line, tracking replays, and a live insertion in MuJoCo.

The MuJoCo window is the default when a display is available. ``--video`` writes
an H.264 file instead. Tracking uses the recorded replays. Insertion steps the
existing moving-hole trial.
"""

import os

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from simulation.mujoco.line_scene import (
    LINE_SPEED,
    ROBOTS,
    SOCKETS,
    build_show_model,
    place_line,
    track_configuration,
)
from tasks.dynamic_insertion.config import load_scenario
from tasks.dynamic_insertion.runner import run_trial

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 960
HEIGHT = 540
FPS = 12


def _frames(path):
    data = json.loads(Path(path).read_text())
    return data["frames"]["p_ff"]


def _sample(frames, time_s):
    index = int(np.clip(round(time_s / 0.04), 0, len(frames) - 1))
    return frames[index]


def _tool_pose(model, data, robot_id, mujoco):
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ROBOTS[robot_id]["flange"])
    rotation = data.xmat[body].reshape(3, 3).copy()
    position = data.xpos[body] + rotation @ np.array([0.0, 0.0, 0.12])
    xyzw = Rotation.from_matrix(rotation).as_quat()
    return position, np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])


def _camera(mujoco, lookat, distance):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = lookat
    camera.distance = distance
    camera.azimuth = 25
    camera.elevation = -18
    return camera


class Video:
    def __init__(self, path):
        self.path = path
        self.process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
                "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(path),
            ],
            stdin=subprocess.PIPE,
        )
        self.frames = 0

    def write(self, image, repeat=1):
        payload = np.ascontiguousarray(image).tobytes()
        for _ in range(repeat):
            self.process.stdin.write(payload)
            self.frames += 1

    def close(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed while writing {self.path}")


def shots():
    sequence = [
        dict(name="line_flow", robot="flexiv_rizon4", socket="cn3", replay=ROBOTS["flexiv_rizon4"]["replay"],
             seconds=2.0, replay_start=0.0, replay_span=0.04, follow=False, lookat=[1.4, 0.0, 0.35], distance=5.2),
    ]
    for socket in SOCKETS:
        path = ROBOTS["flexiv_rizon4"]["replay"] if socket == "cn3" else ROOT / f"robot_web/target-{socket}.json"
        sequence.append(dict(
            name=f"track_rizon_{socket}", robot="flexiv_rizon4", socket=socket, replay=path,
            seconds=2.0, replay_start=1.0, replay_span=3.0, follow=True, lookat=[0.65, -0.1, 0.12], distance=2.1,
        ))
    for robot_id in ("dobot_pulsa7", "aubo_is7(FT)"):
        sequence.append(dict(
            name=f"track_{robot_id}", robot=robot_id, socket="cn3", replay=ROBOTS[robot_id]["replay"],
            seconds=2.0, replay_start=1.0, replay_span=3.0, follow=True, lookat=[0.65, -0.1, 0.12], distance=2.1,
        ))
    return sequence


def display_available():
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return True
    socket_dir = Path("/tmp/.X11-unix")
    return socket_dir.is_dir() and any(socket_dir.glob("X*"))


def prepare_display():
    """Point GLFW at an X server before MuJoCo is imported."""
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return
    names = sorted(
        path.name[1:] for path in Path("/tmp/.X11-unix").glob("X*") if path.name[1:].isdigit()
    )
    if not names:
        raise RuntimeError("没有可用的显示器。用 --video 写 mp4。")
    os.environ["DISPLAY"] = ":" + names[-1]
    os.environ.pop("MUJOCO_GL", None)


def _apply_frame(model, data, addresses, shot, step, steps, mujoco):
    frames = _frames(shot["replay"])
    if "q" not in shot:
        shot["q"] = ROBOTS[shot["robot"]]["seed"].copy()
    time_s = shot["replay_start"] + (0 if steps <= 1 else step / (steps - 1)) * shot["replay_span"]
    sample = _sample(frames, time_s)
    rotation = np.asarray(sample["links"][-1], dtype=float)[:3, :3]
    try:
        track_configuration(shot["robot"], shot["q"], sample["tcp"], rotation)
    except ValueError:
        pass
    data.qpos[addresses] = shot["q"]
    mujoco.mj_forward(model, data)
    plug_position, plug_quat = _tool_pose(model, data, shot["robot"], mujoco)
    phase = sample["carrier_y"] if shot["follow"] else -0.10 + LINE_SPEED * (step / max(FPS, 1))
    swing = float(sample["angle"]) if shot["follow"] else 0.05 * np.sin(2 * np.pi * 0.8 * step / max(FPS, 1))
    place_line(model, data, phase, swing, shot["socket"], plug_position, plug_quat, mujoco)
    mujoco.mj_forward(model, data)


def _play_show(video, sequence, preview):
    import mujoco

    for shot in sequence:
        model, data, addresses = build_show_model(shot["robot"])
        renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        camera = _camera(mujoco, shot["lookat"], shot["distance"])
        steps = int(round(shot["seconds"] * FPS))
        for step in range(steps):
            _apply_frame(model, data, addresses, shot, step, steps, mujoco)
            renderer.update_scene(data, camera)
            image = renderer.render()
            video.write(image)
            if shot["name"] == "track_rizon_cn3" and step == steps // 2:
                preview["image"] = image.copy()
                preview["name"] = shot["name"]
        renderer.close()
        print(shot["name"], flush=True)


def _play_insertion(video, preview, output):
    import mujoco

    config = load_scenario(ROOT / "scenarios/dynamic_insertion/moving_insert.yaml")
    config["show_line"] = True
    holder = {}

    def on_frame(plant, time_s):
        if "renderer" not in holder:
            holder["renderer"] = mujoco.Renderer(plant.model, HEIGHT, WIDTH)
            holder["camera"] = _camera(mujoco, plant.data.site_xpos[plant.index.mouth], 0.55)
            holder["camera"].azimuth = 70
            holder["camera"].elevation = -16
        place_line(
            plant.model, plant.data,
            config["start_y_m"] + float(plant.data.qpos[plant.index.slide_qpos]),
            0.0, "cn3", None, None, mujoco, hide_station_panel=True,
        )
        mujoco.mj_forward(plant.model, plant.data)
        holder["camera"].lookat[:] = plant.data.site_xpos[plant.index.mouth]
        holder["renderer"].update_scene(plant.data, holder["camera"])
        image = holder["renderer"].render()
        video.write(image, repeat=max(int(round(0.1 * FPS)), 1))
        if preview.get("insert") is None and time_s > 2.0:
            preview["insert"] = image.copy()

    run_trial(config, output / "insertion", on_frame=on_frame, frame_period_s=0.1)
    if "renderer" in holder:
        holder["renderer"].close()


def _set_viewer_camera(viewer, lookat, distance):
    viewer.cam.lookat[:] = lookat
    viewer.cam.distance = distance
    viewer.cam.azimuth = 25
    viewer.cam.elevation = -18


def _interactive_window(robot_id, socket, overview):
    import time
    from queue import Empty, SimpleQueue

    import mujoco
    import mujoco.viewer

    robot = ROBOTS[robot_id]
    replay = robot["replay"] if socket == "cn3" else ROOT / f"robot_web/target-{socket}.json"
    shot = dict(
        robot=robot_id, socket=socket, replay=replay,
        replay_start=1.0, replay_span=3.0, follow=True,
    )
    model, data, addresses = build_show_model(robot_id)
    keys = SimpleQueue()
    steps = 3 * FPS + 1
    step = 0
    paused = False
    last_frame = -1
    next_frame = time.perf_counter()
    camera_dirty = True
    camera_closeup = False
    print(
        f"MuJoCo 常驻预览 · {robot_id} · {socket}。"
        "P 暂停/继续，R 重播，V 切换总览/近景。",
        "C 查看 D405 安装位置。" if robot_id == "flexiv_rizon4" else "",
        "关闭窗口退出。",
        flush=True,
    )
    with mujoco.viewer.launch_passive(model, data, key_callback=keys.put) as viewer:
        while viewer.is_running():
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if key == ord("P") and step < steps:
                    paused = not paused
                    next_frame = time.perf_counter()
                elif key == ord("R"):
                    shot.pop("q", None)
                    step = 0
                    last_frame = -1
                    paused = False
                    next_frame = time.perf_counter()
                elif key == ord("V"):
                    if not camera_closeup:
                        overview = not overview
                    camera_closeup = False
                    camera_dirty = True
                elif key == ord("C") and robot_id == "flexiv_rizon4":
                    camera_closeup = not camera_closeup
                    camera_dirty = True

            redraw = last_frame < 0 or (
                not paused and step < steps and time.perf_counter() >= next_frame
            )
            if redraw or camera_dirty:
                with viewer.lock():
                    if redraw:
                        _apply_frame(model, data, addresses, shot, step, steps, mujoco)
                        last_frame = step
                        step += 1
                        next_frame = time.perf_counter() + 1 / FPS
                        if step == steps:
                            print("播放完成，保留最后一帧。按 R 重播。", flush=True)
                    if camera_dirty:
                        if camera_closeup:
                            _set_viewer_camera(viewer, data.geom("d405_housing").xpos, 0.5)
                            viewer.cam.azimuth = 210
                        elif overview:
                            _set_viewer_camera(viewer, [1.4, 0.0, 0.35], 5.2)
                        else:
                            _set_viewer_camera(viewer, [0.65, -0.1, 0.12], 2.1)
                        camera_dirty = False
            viewer.sync()
            time.sleep(0.01)


def _play_show_window(sequence):
    import time
    import mujoco
    import mujoco.viewer

    index = 0
    while index < len(sequence):
        robot = sequence[index]["robot"]
        group = []
        while index < len(sequence) and sequence[index]["robot"] == robot:
            group.append(sequence[index])
            index += 1
        print(group[0]["name"], flush=True)
        model, data, addresses = build_show_model(robot)
        with mujoco.viewer.launch_passive(model, data) as viewer:
            for shot in group:
                _set_viewer_camera(viewer, shot["lookat"], shot["distance"])
                steps = int(round(shot["seconds"] * FPS))
                start = time.perf_counter()
                for step in range(steps):
                    if not viewer.is_running():
                        return False
                    _apply_frame(model, data, addresses, shot, step, steps, mujoco)
                    viewer.sync()
                    delay = start + (step + 1) / FPS - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                print(shot["name"], flush=True)
                if not viewer.is_running():
                    return False
    return True


def _play_insertion_window(output):
    import time
    import mujoco
    import mujoco.viewer

    config = load_scenario(ROOT / "scenarios/dynamic_insertion/moving_insert.yaml")
    config["show_line"] = True
    holder = {"viewer": None, "next": None}

    def on_frame(plant, time_s):
        place_line(
            plant.model, plant.data,
            config["start_y_m"] + float(plant.data.qpos[plant.index.slide_qpos]),
            0.0, "cn3", None, None, mujoco, hide_station_panel=True,
        )
        mujoco.mj_forward(plant.model, plant.data)
        if holder["viewer"] is None:
            holder["viewer"] = mujoco.viewer.launch_passive(plant.model, plant.data)
            holder["viewer"].cam.lookat[:] = plant.data.site_xpos[plant.index.mouth]
            holder["viewer"].cam.distance = 0.9
            holder["viewer"].cam.azimuth = 70
            holder["viewer"].cam.elevation = -16
            holder["next"] = time.perf_counter()
        viewer = holder["viewer"]
        if not viewer.is_running():
            raise KeyboardInterrupt
        viewer.sync()
        holder["next"] += 0.02
        delay = holder["next"] - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        del time_s

    print("insertion", flush=True)
    try:
        run_trial(config, output / "insertion", on_frame=on_frame, frame_period_s=0.02)
    except KeyboardInterrupt:
        return False
    finally:
        if holder["viewer"] is not None:
            holder["viewer"].close()
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-insertion", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--viewer", action="store_true", help="Open the MuJoCo window")
    mode.add_argument("--video", action="store_true", help="Write an mp4 instead of opening a window")
    mode.add_argument("--interactive", action="store_true", help="Keep a single robot preview open")
    parser.add_argument("--robot", choices=ROBOTS, help="Robot for --interactive")
    parser.add_argument("--socket", choices=SOCKETS, help="Socket type for --interactive")
    parser.add_argument("--overview", action="store_true", help="Start --interactive in the line overview")
    args = parser.parse_args(argv)
    if args.interactive:
        robot = args.robot or "flexiv_rizon4"
        socket = args.socket or "cn3"
        if robot != "flexiv_rizon4" and socket != "cn3":
            parser.error("Dobot and AUBO previews currently have a cn3 replay only")
        if args.output or args.skip_insertion:
            parser.error("--interactive previews one robot; --output and --skip-insertion apply to the demo")
        prepare_display()
        _interactive_window(robot, socket, args.overview)
        return
    if args.robot or args.socket or args.overview:
        parser.error("--robot, --socket and --overview require --interactive")
    use_viewer = args.viewer or (not args.video and display_available())
    if use_viewer:
        prepare_display()
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")
    sequence = shots()
    if use_viewer:
        print("MuJoCo 窗口播放。关闭窗口即停止。", flush=True)
        output = args.output or Path("results/line_show") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        if _play_show_window(sequence) and not args.skip_insertion:
            output.mkdir(parents=True, exist_ok=False)
            _play_insertion_window(output)
            print(output / "insertion")
        return
    output = args.output or Path("results/line_show") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True, exist_ok=False)
    video = Video(output / "line.mp4")
    preview = {"image": None, "insert": None, "name": ""}
    _play_show(video, sequence, preview)
    if not args.skip_insertion:
        _play_insertion(video, preview, output)
        print("insertion", flush=True)
    video.close()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if preview["image"] is not None:
        plt.imsave(output / "tracking.png", preview["image"])
    if preview["insert"] is not None:
        plt.imsave(output / "insertion.png", preview["insert"])
    (output / "chapters.json").write_text(json.dumps(
        {"video": "line.mp4", "fps": FPS, "shots": [shot["name"] for shot in sequence] + (["insertion"] if not args.skip_insertion else [])},
        indent=2,
    ))
    print(output / "line.mp4")


if __name__ == "__main__":
    main()
