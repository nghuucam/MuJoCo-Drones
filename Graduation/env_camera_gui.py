"""Module Camera FPV, điều khiển góc nhìn 3D Viewer và cửa sổ Tkinter POV cho DronePPOCurriculumEnv."""

import numpy as np
import mujoco
import config


class CameraGUIMixin:
    """Quản lý chụp ảnh Camera FPV (64x64 RGB), camera tracking trên MuJoCo Viewer và cửa sổ POV."""

    def _get_fpv_image(self):
        """Trích xuất ảnh quan sát FPV (64x64 RGB) từ camera gắn trên mũi drone."""
        rgb_img = self._get_drone_camera_image(drone_idx=0, camera_name="drone0_cam")
        return rgb_img

    def _get_drone_camera_image(self, drone_idx=0, camera_name="drone0_cam"):
        """Render ảnh camera offscreen thông qua MuJoCo Renderer (tái sử dụng bộ đệm renderer)."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id == -1:
            return np.zeros((config.IMG_HEIGHT, config.IMG_WIDTH, 3), dtype=np.uint8)

        if not hasattr(self, "_cam_renderer") or self._cam_renderer is None:
            self._cam_renderer = mujoco.Renderer(self.model, height=config.IMG_HEIGHT, width=config.IMG_WIDTH)

        self._cam_renderer.update_scene(self.data, camera=cam_id)
        rgb = self._cam_renderer.render()
        return rgb

    def _apply_camera_settings(self):
        """Áp dụng góc nhìn camera (ưu tiên góc người dùng đã chỉnh, hoặc mặc định từ config)."""
        if self._viewer is None or not hasattr(self._viewer, "cam"):
            return

        cam = self._viewer.cam
        is_tracking = getattr(config, "GUI_CAMERA_TRACKING", True)

        if is_tracking:
            cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drone0")
            if body_id >= 0:
                cam.trackbodyid = body_id
        else:
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            if self.has_user_camera:
                cam.lookat[:] = self.saved_cam_lookat
            else:
                cam.lookat[:] = [float(self.pos[0, 0]), float(self.pos[0, 1]), float(self.pos[0, 2])]

        cam.distance = float(self.saved_cam_distance)
        cam.elevation = float(self.saved_cam_elevation)
        cam.azimuth = float(self.saved_cam_azimuth)

    def _capture_camera_settings(self):
        """Ghi nhớ lại các góc nhìn, khoảng cách người dùng vừa lướt chuột căn chỉnh."""
        if self._viewer is not None and hasattr(self._viewer, "cam") and self._viewer.is_running():
            cam = self._viewer.cam
            self.saved_cam_azimuth = float(cam.azimuth)
            self.saved_cam_elevation = float(cam.elevation)
            self.saved_cam_distance = float(cam.distance)
            self.saved_cam_lookat = np.array(cam.lookat, dtype=float).copy()
            self.has_user_camera = True

    def render(self, camera_mode=None, track_drone_id=0):
        """Render giao diện 3D với 2 cửa sổ song song:
        1. Cửa sổ MuJoCo 3D Viewer: Góc nhìn thứ 3 toàn cảnh (Overview / Tracking).
        2. Cửa sổ Tkinter FPV Window: Góc nhìn thứ nhất (POV trực tiếp từ mũi Drone).
        """
        if self.gui_mode or self.render_mode == "human":
            if self._viewer is None:
                show_r = getattr(config, "GUI_SHOW_RIGHT_UI", False)
                show_l = getattr(config, "GUI_SHOW_LEFT_UI", False)
                self._viewer = mujoco.viewer.launch_passive(
                    self.model, self.data, show_left_ui=show_l, show_right_ui=show_r
                )
                self._apply_camera_settings()

            self._viewer.sync()
            self._capture_camera_settings()

            if getattr(config, "GUI_SHOW_POV_WINDOW", True):
                self._render_fpv_window()

        elif self.render_mode == "rgb_array":
            return super().render(camera_mode=camera_mode, track_drone_id=track_drone_id)

    def _render_fpv_window(self):
        """Hiển thị góc nhìn POV (Camera FPV mũi Drone) trên cửa sổ riêng biệt bằng Tkinter."""
        try:
            import tkinter as tk
            from PIL import Image, ImageTk

            fpv_img = self._get_fpv_image()
            win_size = getattr(config, "GUI_POV_WINDOW_SIZE", 256)

            if self._fpv_window is None:
                self._fpv_window = tk.Tk()
                self._fpv_window.title("Drone POV (Góc nhìn FPV mũi Drone)")
                self._fpv_window.geometry(f"{win_size}x{win_size}+50+50")
                self._fpv_window.resizable(False, False)

                self._fpv_label = tk.Label(self._fpv_window, bg="black")
                self._fpv_label.pack(fill="both", expand=True)

                def on_close():
                    if self._fpv_window is not None:
                        try:
                            self._fpv_window.destroy()
                        except Exception:
                            pass
                        self._fpv_window = None

                self._fpv_window.protocol("WM_DELETE_WINDOW", on_close)

            if self._fpv_window is not None and self._fpv_label is not None:
                img_pil = Image.fromarray(fpv_img).resize((win_size, win_size), Image.Resampling.NEAREST)
                self._fpv_img_tk = ImageTk.PhotoImage(img_pil)
                self._fpv_label.config(image=self._fpv_img_tk)

                self._fpv_window.update_idletasks()
                self._fpv_window.update()

        except Exception:
            self._fpv_window = None

    def close(self):
        """Đóng môi trường và giải phóng an toàn cả 2 cửa sổ."""
        if hasattr(self, "_fpv_window") and self._fpv_window is not None:
            try:
                self._fpv_window.destroy()
            except Exception:
                pass
            self._fpv_window = None

        if hasattr(self, "_viewer") and self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None

        if hasattr(self, "_cam_renderer") and self._cam_renderer is not None:
            try:
                self._cam_renderer.close()
            except Exception:
                pass
            self._cam_renderer = None

        super().close()
