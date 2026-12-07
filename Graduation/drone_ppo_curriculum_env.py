import os
import sys
import math
import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
root_dir = os.path.abspath(os.path.join(current_dir, "..", ".."))
for p in [current_dir, parent_dir, root_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from multi_drone_mujoco.envs.base_aviary import BaseAviary
from multi_drone_mujoco.control.dsl_pid_control import DSLPIDControl
from multi_drone_mujoco.utils.enums import DroneModel, Physics, ActionType, ObservationType
import config

from env_obstacle_geometry import ObstacleGeometryMixin
from env_map_builder import MapBuilderMixin
from env_camera_gui import CameraGUIMixin
from env_apf_teacher import APFTeacherMixin


class DronePPOCurriculumEnv(
    APFTeacherMixin,
    ObstacleGeometryMixin,
    MapBuilderMixin,
    CameraGUIMixin,
    BaseAviary,
):
    """Môi trường Gymnasium cho Drone RL tích hợp Curriculum Learning 3 cấp độ & Cột trụ Gai xương rồng.

    Kiến trúc tách thành 5 module độc lập:
    1. drone_ppo_curriculum_env.py : Vòng lặp RL cốt lõi (reset, step, reward, collision/win/overmap, obs).
    2. env_apf_teacher.py          : 3D Vortex Bounded APF Teacher (chỉ chấm điểm Reward Shaping, không vào obs).
    3. env_obstacle_geometry.py    : Tính khoảng cách cột/gai vector hóa phục vụ kiểm tra va chạm.
    4. env_map_builder.py          : Phân bố vị trí cột ngẫu nhiên & Sinh cấu trúc XML MuJoCo 3D theo Level.
    5. env_camera_gui.py           : Chụp ảnh Camera FPV 64x64, điều khiển 3D Viewer & cửa sổ POV Tkinter.
    """

    def __init__(self, gui: bool = False, show_marker: bool = True, initial_level: int = config.MAX_CURRICULUM_LEVEL):
        self.gui_mode = gui
        self.show_marker = show_marker
        self.current_level = int(np.clip(initial_level, config.MIN_CURRICULUM_LEVEL, config.MAX_CURRICULUM_LEVEL))

        self.goal = np.array([[0.0, -9.5, 1.5]])
        self.obstacle_data = []

        xml_str = self._generate_cactus_xml(
            start_pos=[0.0, 11.0, 1.0],
            goal_pos=self.goal[0],
            level=self.current_level,
        )

        super().__init__(
            drone_model=DroneModel.CF2X,
            num_drones=1,
            physics=Physics.MJC,
            sim_freq=240,
            ctrl_freq=48,
            gui=gui,
            record=False,
            obstacles=False,
            obs_type=ObservationType.KIN,
            act_type=ActionType.RPM,
            vision_attributes=True,
            initial_xyzs=np.array([[0.0, 11.0, 1.0]]),
            initial_rpys=np.array([[0.0, 0.0, -math.pi / 2]])
        )

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        self.observation_space = spaces.Dict({
            "rgb": spaces.Box(
                low=0, high=255, shape=(config.IMG_HEIGHT, config.IMG_WIDTH, 3), dtype=np.uint8
            ),
            "state": spaces.Box(
                low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32
            )
        })

        self.control = DSLPIDControl(env=self)

        self.step_count = 0
        self.no_progress_steps = 0
        self.previous_dist = 0.0
        self.best_dist_to_goal = 999.0
        self.stagnant_anchor_dist = 999.0
        self.target_pos = np.array([0.0, 11.0, 1.0])
        self.target_rpy = np.array([0.0, 0.0, -math.pi / 2])
        self.collision = False
        self.win = False
        self.over_map = False
        self.stagnant = False
        self.cleared_obstacles = set()

        self.x_min_limit = -7.0
        self.x_max_limit = 7.0
        self.y_min_limit = -12.5
        self.y_max_limit = 12.5

        self.accumulated_substep_reward = 0.0
        self.total_accumulated_reward = 0.0
        self.last_apf_reward = 0.0
        self.set_win_rate(0.0)

        self.saved_cam_azimuth = getattr(config, "GUI_CAMERA_AZIMUTH", -90.0)
        self.saved_cam_elevation = getattr(config, "GUI_CAMERA_ELEVATION", -20.0)
        self.saved_cam_distance = getattr(config, "GUI_CAMERA_DISTANCE", 3.5)
        self.saved_cam_lookat = np.array([0.0, 11.0, 1.0], dtype=float)
        self.has_user_camera = False

        self._fpv_window = None
        self._fpv_label = None
        self._fpv_img_tk = None

    def set_level(self, level: int):
        """Cập nhật cấp độ Curriculum (Level 1 đến 3)."""
        self.current_level = int(np.clip(level, config.MIN_CURRICULUM_LEVEL, config.MAX_CURRICULUM_LEVEL))

    def reset(self, seed=None, options=None):
        """Khởi tạo lại môi trường cho episode mới dựa trên level hiện tại."""
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        start_idx = random.randint(0, len(config.start_space) - 1)
        start_xy = config.start_space[start_idx]
        start_pos = np.array([start_xy[0], start_xy[1], 1.0])

        y_min, y_max = config.GOAL_Y_RANGE
        goal_x = float(np.random.uniform(-2.0, 2.0))
        goal_y = float(np.random.uniform(y_min, y_max))
        goal_z = float(np.random.uniform(config.GOAL_Z_MIN, config.GOAL_Z_MAX))
        self.goal = np.array([[goal_x, goal_y, goal_z]])

        xml_str = self._generate_cactus_xml(
            start_pos=start_pos,
            goal_pos=self.goal[0],
            level=self.current_level,
        )

        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)

        if hasattr(self, "_cam_renderer") and self._cam_renderer is not None:
            try:
                self._cam_renderer.close()
            except Exception:
                pass
            self._cam_renderer = None

        self.INIT_XYZS = np.array([start_pos])
        self.INIT_RPYS = np.array([[0.0, 0.0, -math.pi / 2]])

        obs, info = super().reset(seed=seed)

        if self.gui_mode and hasattr(self, "_viewer") and self._viewer is not None:
            if self._viewer.is_running():
                try:
                    self._capture_camera_settings()
                    sim = self._viewer._get_sim()
                    if sim is not None:
                        sim.load(self.model, self.data, "")
                        sim.ui1_enable = getattr(config, "GUI_SHOW_RIGHT_UI", False)
                        sim.ui0_enable = getattr(config, "GUI_SHOW_LEFT_UI", False)
                        self._apply_camera_settings()
                        self._viewer.sync()
                except Exception:
                    self._viewer = None
            else:
                self._viewer = None

        self.control.reset()

        self.step_count = 0
        self.no_progress_steps = 0
        self.target_pos = start_pos.copy()
        self.target_rpy = np.array([0.0, 0.0, -math.pi / 2])
        self.previous_dist = np.linalg.norm(start_pos - self.goal[0])
        self.best_dist_to_goal = float(self.previous_dist)
        self.stagnant_anchor_dist = float(self.previous_dist)
        self.collision = False
        self.win = False
        self.over_map = False
        self.stagnant = False
        self.cleared_obstacles = set()
        self.accumulated_substep_reward = 0.0
        self.total_accumulated_reward = 0.0
        self.last_apf_reward = 0.0

        self.y_min_limit = float(self.goal[0][1] - config.OVERMAP_PAST_GOAL_DISTANCE)
        self.y_max_limit = float(start_pos[1] + config.OVERMAP_BEHIND_START_DISTANCE)

        obs_xs = [obs[0] for obs in self.obstacle_data]
        min_obs_x = min(obs_xs) if obs_xs else -5.0
        max_obs_x = max(obs_xs) if obs_xs else 5.0
        self.x_min_limit = float(min(min_obs_x - config.OVERMAP_X_MARGIN, start_pos[0] - 0.5, self.goal[0][0] - 0.5))
        self.x_max_limit = float(max(max_obs_x + config.OVERMAP_X_MARGIN, start_pos[0] + 0.5, self.goal[0][0] + 0.5))

        obs = self._get_obs()
        info["curriculum_level"] = int(self.current_level)
        info["is_success"] = False
        info["success"] = False

        return obs, info

    def step(self, action):
        """Thực hiện 1 bước hành động cấp cao (xuất góc cầu alpha, beta và khoảng cách d theo hệ Aviation Body Frame)."""
        norm_a = float(np.clip(action[0], -1.0, 1.0))
        norm_b = float(np.clip(action[1], -1.0, 1.0))
        norm_d = float(np.clip(action[2], -1.0, 1.0))

        max_alpha = float(getattr(config, "MAX_ALPHA_DEG", 35.0))
        max_beta = float(getattr(config, "MAX_BETA_DEG", 30.0))
        alpha_deg = float(norm_a * max_alpha)
        beta_deg = float(norm_b * max_beta)
        d = float(0.2 + (norm_d + 1.0) * 0.65)

        alpha_rad = math.radians(alpha_deg)
        beta_rad = math.radians(beta_deg)

        r_xy = d * math.cos(beta_rad)
        d_forward = r_xy * math.cos(alpha_rad)
        d_left = r_xy * math.sin(alpha_rad)
        dz = d * math.sin(beta_rad)

        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drone0")
        rot_mat = np.array(self.data.xmat[body_id]).reshape(3, 3)
        v_forward = rot_mat[:, 0]
        v_left = rot_mat[:, 1]

        delta_world_xy = d_forward * v_forward[:2] + d_left * v_left[:2]
        delta_world_x = float(delta_world_xy[0])
        delta_world_y = float(delta_world_xy[1])
        delta_world_z = float(dz)

        raw_target_x = self.pos[0, 0] + delta_world_x
        raw_target_y = self.pos[0, 1] + delta_world_y
        raw_target_z = self.pos[0, 2] + delta_world_z

        target_x = np.clip(raw_target_x, -config.MAP_LIMIT_X, config.MAP_LIMIT_X)
        target_y = np.clip(raw_target_y, -config.MAP_LIMIT_Y, config.MAP_LIMIT_Y)
        target_z = np.clip(raw_target_z, config.MIN_Z, config.MAX_Z)

        self.target_pos = np.array([target_x, target_y, target_z])

        if d >= 0.15 and np.hypot(delta_world_x, delta_world_y) > 1e-3:
            target_yaw = math.atan2(delta_world_y, delta_world_x)
        else:
            target_yaw = self.rpy[0, 2]
        self.target_rpy = np.array([0.0, 0.0, target_yaw])

        # Chấm điểm bám thầy 3D Vortex Bounded APF tại trạng thái hiện tại s_t (trước khi bay)
        self.last_apf_reward = self._compute_apf_reward(norm_a, norm_b)
        substep_accum_reward = self.last_apf_reward
        for sub in range(config.SUBSTEPS_PER_ACTION):
            cur_p = self.pos[0]
            cur_q = self.quat[0]
            cur_v = self.vel[0]
            cur_w = self.ang_v[0]

            rpm, _, _ = self.control.computeControl(
                control_timestep=self.CTRL_TIMESTEP,
                cur_pos=cur_p,
                cur_quat=cur_q,
                cur_vel=cur_v,
                cur_ang_vel=cur_w,
                target_pos=self.target_pos,
                target_rpy=self.target_rpy
            )

            super().step(rpm.flatten())
            if self.gui_mode:
                if hasattr(self, "_viewer") and self._viewer is not None and not self._viewer.is_running():
                    self.gui_mode = False
                elif sub % 2 == 0:
                    self.render()

            sub_r = self._computeSubstepReward()
            substep_accum_reward += sub_r

            if self.collision or self.win or self.over_map:
                break

            dist_to_wp = np.linalg.norm(self.pos[0] - self.target_pos)
            speed = np.linalg.norm(self.vel[0])
            if sub > 20 and dist_to_wp < 0.08 and speed < 0.15:
                break

        self.step_count += 1

        # Kiểm tra dậm chân / bay vòng tròn: quá MAX_STAGNANT_STEPS bước liên tiếp không giảm được best_dist_to_goal
        min_prog = float(getattr(config, "STAGNANT_MIN_PROGRESS", 0.05))
        max_stag = int(getattr(config, "MAX_STAGNANT_STEPS", 15))
        if self.stagnant_anchor_dist - self.best_dist_to_goal >= min_prog:
            self.no_progress_steps = 0
            self.stagnant_anchor_dist = self.best_dist_to_goal
        else:
            self.no_progress_steps += 1

        if max_stag > 0 and self.no_progress_steps > max_stag and not self.win:
            self.stagnant = True

        obs = self._get_obs()
        terminated = self._computeTerminated()
        truncated = self._computeTruncated()

        if self.stagnant and not (self.collision or self.over_map or self.win):
            substep_accum_reward -= 20.0
        elif truncated and not (self.win or self.collision or self.over_map or self.stagnant):
            substep_accum_reward -= 20.0

        self.accumulated_substep_reward = substep_accum_reward
        self.total_accumulated_reward += substep_accum_reward

        info = self._computeInfo()

        return obs, float(substep_accum_reward), terminated, truncated, info

    def _computeSubstepReward(self):
        """Hàm tính điểm thưởng chuẩn hóa tinh gọn:
        1. R_progress: Thưởng tiến độ kỷ lục hướng đích (+0.5 * (d_best - d_cur)).
        2. R_idle: Phạt lười di chuyển có điều kiện (-0.005 mỗi substep nếu đường trống > 1.5m và tốc độ < 0.1m/s).
        3. R_altitude_boundary: Phạt tì đè biên sàn / trần (-0.01 mỗi substep nếu z <= MIN_Z+0.05 hoặc z >= MAX_Z-0.05).
        4. R_terminal: Thưởng chạm đích (+20.0 + 0.02 * remaining_steps, với MAX_STEPS = 50) / Phạt va chạm, văng map, hết bước, dậm chân (-20.0).
        """
        cur_p = self.pos[0]
        cur_dist_goal = float(np.linalg.norm(cur_p - self.goal[0]))

        r = 0.0

        if cur_dist_goal < self.best_dist_to_goal:
            progress = self.best_dist_to_goal - cur_dist_goal
            self.best_dist_to_goal = cur_dist_goal
            r += 0.5 * progress

        self.previous_dist = cur_dist_goal

        min_obstacle_dist = self._get_min_obstacle_distance()
        cur_v = self.vel[0]
        speed = float(np.linalg.norm(cur_v))

        if min_obstacle_dist > 1.5 and speed < 0.1:
            r -= 0.005

        if cur_p[2] <= config.MIN_Z + 0.05 or cur_p[2] >= config.MAX_Z - 0.05:
            r -= 0.01

        self.collision = self.check_collision(min_d=min_obstacle_dist)
        self.win = self.check_win()
        self.over_map = self.check_overmap()

        if self.collision:
            r -= 20.0
        if self.over_map and not self.win:
            r -= 20.0
        if self.win:
            remaining_steps = max(0, config.MAX_STEPS - (self.step_count + 1))
            r += 20.0 + 0.02 * remaining_steps

        return r

    def check_collision(self, min_d=None):
        """Kiểm tra va chạm vật lý trực tiếp từ MuJoCo hoặc khoảng cách vi phạm margin 0.05m.

        min_d: khoảng cách vật cản nhỏ nhất đã tính sẵn ở cùng vị trí (tránh tính lại)."""
        if self.data.ncon > 0:
            for c in range(self.data.ncon):
                contact = self.data.contact[c]
                g1 = self.model.geom(contact.geom1).name
                g2 = self.model.geom(contact.geom2).name
                if "arrow" in g1 or "arrow" in g2:
                    continue
                if "drone0" in g1 or "drone0" in g2:
                    if "obstacle" in g1 or "obstacle" in g2 or "floor" in g1 or "floor" in g2:
                        return True

        if min_d is None:
            min_d = self._get_min_obstacle_distance()
        if min_d <= config.COLLISION_MARGIN:
            return True

        return False

    def check_win(self):
        """Kiểm tra drone đã bay vào vùng đích an toàn hay chưa."""
        dist = np.linalg.norm(self.pos[0] - self.goal[0])
        return bool(dist < getattr(config, "GOAL_THRESHOLD", 2.0))

    def check_overmap(self):
        """Kiểm tra drone có bay chệch khỏi bản đồ động (bóp theo đích và vị trí cột) không."""
        if self.win:
            return False

        px, py, pz = self.pos[0]

        if px < self.x_min_limit or px > self.x_max_limit:
            return True

        if py < self.y_min_limit or py > self.y_max_limit:
            return True

        if pz < 0.25 or pz > config.MAX_Z + 0.5:
            return True

        return False

    def _computeTerminated(self):
        return self.collision or self.win or self.over_map or self.stagnant

    def _computeTruncated(self):
        return self.step_count >= config.MAX_STEPS and not self._computeTerminated()

    def _computeInfo(self):
        is_succ = bool(self.win and not self.collision)
        over_step = bool(self.step_count >= config.MAX_STEPS and not self.win)
        return {
            "is_success": is_succ,
            "success": is_succ,
            "step_count": int(self.step_count),
            "no_progress_steps": int(self.no_progress_steps),
            "collision": bool(self.collision),
            "win": bool(self.win),
            "over_map": bool(self.over_map),
            "stagnant": bool(self.stagnant),
            "over_step": over_step,
            "curriculum_level": int(self.current_level),
            "cleared_obstacles": int(len(self.cleared_obstacles)),
            "accumulated_reward": float(self.accumulated_substep_reward),
            "apf_reward": float(self.last_apf_reward),
            "apf_beta_eff": float(getattr(self, "apf_beta_eff", 0.0)),
            "total_reward": float(self.total_accumulated_reward),
            "start_pos": self.INIT_XYZS[0].tolist(),
            "goal_pos": self.goal[0].tolist(),
            "drone_pos": self.pos[0].tolist()
        }

    def _get_obs(self):
        """Tạo không gian quan sát đa phương thức: ảnh FPV RGB + [khoảng cách tới đích, góc lệch yaw, góc lệch pitch]."""
        fpv_img = self._get_fpv_image()
        cur_p = self.pos[0]
        cur_rpy = self.rpy[0]
        g_p = self.goal[0]
        rel_vec = g_p - cur_p

        dist = float(np.linalg.norm(rel_vec))
        max_dist = float(getattr(config, "MAX_GOAL_DIST", 25.0))
        dist_norm = float(np.clip(dist / max_dist, 0.0, 1.0))

        goal_yaw = math.atan2(float(rel_vec[1]), float(rel_vec[0]))
        rel_yaw = (goal_yaw - float(cur_rpy[2]) + math.pi) % (2.0 * math.pi) - math.pi
        rel_yaw_norm = float(rel_yaw / math.pi)

        horiz_dist = math.hypot(float(rel_vec[0]), float(rel_vec[1]))
        rel_pitch = math.atan2(float(rel_vec[2]), max(horiz_dist, 1e-6))
        rel_pitch_norm = float(rel_pitch / (0.5 * math.pi))

        state_vec = np.array([
            dist_norm,
            rel_yaw_norm,
            rel_pitch_norm,
        ], dtype=np.float32)

        noise_ratio = float(getattr(config, "OBS_STATE_REL_NOISE", 0.05))
        if noise_ratio > 0.0:
            rel_delta = np.random.uniform(-noise_ratio, noise_ratio, size=state_vec.shape).astype(np.float32)
            state_vec = state_vec * (1.0 + rel_delta)

        state_vec[0] = float(np.clip(state_vec[0], 0.0, 1.0))
        state_vec[1:3] = np.clip(state_vec[1:3], -1.0, 1.0)

        return {
            "rgb": fpv_img,
            "state": state_vec
        }
