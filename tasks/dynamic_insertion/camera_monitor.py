"""Native MuJoCo viewer and a separate RGB-D window on the same live task."""
import time
from threading import Event

import numpy as np


class CameraMonitor:
    def __init__(self, camera, model, data, focus):
        import tkinter as tk

        import mujoco.viewer
        from PIL import Image, ImageDraw, ImageTk
        from simulation.mujoco.line_player import prepare_display

        prepare_display()
        self.window = tk.Tk()
        self.window.title(f"{camera.camera_id} · MuJoCo RGB-D")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.image = Image
        self.draw = ImageDraw
        self.photo = ImageTk.PhotoImage
        self.depth_min = camera.depth_min_m
        self.depth_max = camera.depth_max_m
        self.rgb_panel = self._panel(tk, "D405 RGB", 0)
        self.depth_panel = self._panel(
            tk, f"Depth · {self.depth_min:g} m (blue) → {self.depth_max:g} m (yellow)", 1,
        )
        self.status = tk.Label(self.window, pady=6)
        self.status.grid(row=2, column=0, columnspan=2)
        self.start = None
        self.task_state = "synchronize"
        self.line_speed_m_s = 0.0
        self.reachability = None
        self.reachability_visible = False
        self.reachability_toggle = Event()
        self.has_housing = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "d405_housing") >= 0
        self.data = data
        self.focus = focus
        self.view_request = Event()
        self.camera_closeup = False
        try:
            self.viewer = mujoco.viewer.launch_passive(model, data, key_callback=self._viewer_key)
            self._set_view()
        except BaseException:
            self.close()
            raise

    def _viewer_key(self, key):
        if key == ord("C") and self.has_housing:
            self.view_request.set()
        if key == ord("K") and self.reachability is not None:
            self.reachability_toggle.set()

    def set_reachability(self, report):
        self.reachability = report
        self.reachability_visible = True
        self._draw_reachability()

    def _draw_reachability(self):
        from tasks.dynamic_insertion.rwa_overlay import draw_points

        with self.viewer.lock():
            scene = self.viewer.user_scn
            if scene is not None:
                draw_points(scene, self.reachability if self.reachability_visible else None)

    def _set_view(self):
        with self.viewer.lock():
            camera = self.viewer.cam
            camera.elevation = -18
            if self.camera_closeup:
                camera.lookat[:] = self.data.geom("d405_housing").xpos
                camera.distance = 0.54
                camera.azimuth = 210
            else:
                camera.lookat[:] = self.focus
                camera.distance = 1.6
                camera.azimuth = 70

    def _sync_viewer(self):
        if self.viewer.is_running():
            if self.reachability_toggle.is_set():
                self.reachability_toggle.clear()
                self.reachability_visible = not self.reachability_visible
                self._draw_reachability()
            if self.view_request.is_set():
                self.view_request.clear()
                self.camera_closeup = not self.camera_closeup
                self._set_view()
            self.viewer.sync()

    def _panel(self, tk, title, column):
        tk.Label(self.window, text=title, pady=6).grid(row=0, column=column)
        panel = tk.Label(self.window, padx=4)
        panel.grid(row=1, column=column)
        return panel

    def close(self):
        if self.window is not None:
            window, self.window = self.window, None
            window.destroy()

    def _display(self, panel, image):
        if image.width < 400:
            image = image.resize((image.width * 2, image.height * 2), self.image.Resampling.NEAREST)
        panel.image = self.photo(image, master=self.window)
        panel.configure(image=panel.image)

    def update(self, stamp, rgb, depth, holes, reason):
        if self.window is None and not self.viewer.is_running():
            return
        if self.start is None:
            self.start = time.monotonic() - stamp
        delay = self.start + stamp - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._sync_viewer()
        if self.window is None:
            return

        rgb_view = self.image.fromarray(rgb)
        if holes is not None:
            draw = self.draw.Draw(rgb_view)
            for x, y in holes:
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline="#00ffbb", width=1)
        valid = np.isfinite(depth) & (depth > 0)
        distance = np.clip((np.where(valid, depth, self.depth_min) - self.depth_min) /
                           (self.depth_max - self.depth_min), 0, 1)
        channels = np.stack((255 * distance, 36 + 195 * distance, 180 * (1 - distance)), axis=-1)
        channels[~valid] = 0
        self._display(self.rgb_panel, rgb_view)
        self._display(self.depth_panel, self.image.fromarray(channels.astype(np.uint8)))
        label = f"t = {stamp:.3f} s  ·  {self.task_state}  ·  line {self.line_speed_m_s*60:.2f} m/min  ·  {reason}"
        if self.reachability is not None:
            label += f"  ·  K: RWA {self.reachability['poses_found']}/{self.reachability['pose_count']}"
        self.status.configure(text=label)
        self.window.update()

    def finish(self):
        if self.window is not None:
            self.window.title(self.window.title() + " · Finished")
        while self.window is not None or self.viewer.is_running():
            self._sync_viewer()
            if self.window is not None:
                self.window.update()
            time.sleep(0.03)
