"""Module sinh vị trí vật cản ngẫu nhiên & tạo cấu trúc XML MuJoCo cho cột trụ xương rồng."""

import math
import random
import numpy as np
from multi_drone_mujoco.envs.base_aviary import CF2_MESH_DIR
import config


class MapBuilderMixin:
    """Chứa thuật toán phân bố cột cản ngẫu nhiên và sinh mô hình XML MuJoCo 3D."""

    def _sample_obstacle_positions(self, num_obstacles: int, start_pos, goal_pos):
        """Sinh tọa độ (x, y) ngẫu nhiên cho các cột trụ giữa điểm xuất phát và đích,
        đảm bảo khoảng cách an toàn quanh start/goal và giữa các cột với nhau."""
        if num_obstacles <= 0:
            return []

        if not getattr(config, "RANDOMIZE_OBSTACLE_POSITIONS", True):
            return [tuple(p) for p in config.OBSTACLE_POSITIONS[:num_obstacles]]

        x_min, x_max = getattr(config, "OBSTACLE_X_RANGE", (-4.5, 4.5))
        min_spacing = float(getattr(config, "OBSTACLE_MIN_SPACING", 2.8))
        clearance_sg = float(getattr(config, "OBSTACLE_CLEARANCE_START_GOAL", 2.5))

        y_low = float(goal_pos[1]) + clearance_sg
        y_high = float(start_pos[1]) - clearance_sg
        if y_low >= y_high:
            return [tuple(p) for p in config.OBSTACLE_POSITIONS[:num_obstacles]]

        placed = []
        sx, sy = float(start_pos[0]), float(start_pos[1])
        gx, gy = float(goal_pos[0]), float(goal_pos[1])

        for i in range(num_obstacles):
            chosen = None
            for spacing_scale, max_tries in ((1.0, 150), (0.85, 60)):
                req_spacing = min_spacing * spacing_scale
                for _ in range(max_tries):
                    cx = float(np.random.uniform(x_min, x_max))
                    cy = float(np.random.uniform(y_low, y_high))
                    if math.hypot(cx - sx, cy - sy) < clearance_sg:
                        continue
                    if math.hypot(cx - gx, cy - gy) < clearance_sg:
                        continue
                    if any(math.hypot(cx - px, cy - py) < req_spacing for px, py in placed):
                        continue
                    chosen = (round(cx, 2), round(cy, 2))
                    break
                if chosen is not None:
                    break

            if chosen is None:
                fallback = config.OBSTACLE_POSITIONS[i % len(config.OBSTACLE_POSITIONS)]
                chosen = (float(fallback[0]), float(fallback[1]))

            placed.append(chosen)

        return placed

    def _generate_cactus_xml(self, start_pos, goal_pos, level: int = 3):
        """Sinh chuỗi XML mô phỏng MuJoCo theo cấp độ Curriculum (1: trống, 2: cột nhẵn, 3: cột có gai)."""
        level_cfg = getattr(config, "CURRICULUM_LEVELS", {}).get(
            int(level),
            {"num_obstacles": int(getattr(config, "NUM_OBSTACLES", 13)), "has_spikes": True},
        )
        num_obstacles = int(level_cfg["num_obstacles"])
        has_spikes = bool(level_cfg["has_spikes"])
        self.obstacle_data = []

        obstacle_positions = self._sample_obstacle_positions(num_obstacles, start_pos, goal_pos)
        obstacle_bodies_xml = ""

        for i in range(num_obstacles):
            ox, oy = obstacle_positions[i]
            h_total = float(getattr(config, "FIXED_OBSTACLE_HEIGHT", 3.0))
            h_half = h_total / 2.0

            num_spikes = (
                random.randint(config.SPIKES_PER_PILLAR_MIN, config.SPIKES_PER_PILLAR_MAX)
                if has_spikes
                else 0
            )
            spikes_list = []
            spikes_xml = ""

            for sp_idx in range(num_spikes):
                sp_z = float(np.random.uniform(0.3, h_total - 0.2))
                theta = float(np.random.uniform(0, 2 * math.pi))
                sp_rad = float(np.random.uniform(config.SPIKE_RADIUS_MIN, config.SPIKE_RADIUS_MAX))
                sp_len = float(np.random.uniform(config.SPIKE_LENGTH_MIN, config.SPIKE_LENGTH_MAX))

                dir_x = math.cos(theta)
                dir_y = math.sin(theta)
                dir_z = float(np.random.uniform(-0.1, 0.2))

                tip_rel_x = (config.CYLINDER_RADIUS + sp_len) * dir_x
                tip_rel_y = (config.CYLINDER_RADIUS + sp_len) * dir_y

                spikes_list.append((tip_rel_x, tip_rel_y, sp_z, sp_len, sp_rad))

                spike_pos_z = sp_z - h_half
                spike_center_x = (config.CYLINDER_RADIUS + sp_len / 2.0) * dir_x
                spike_center_y = (config.CYLINDER_RADIUS + sp_len / 2.0) * dir_y

                spikes_xml += f"""
        <geom name="obstacle_{i}_spike_{sp_idx}" type="cylinder" 
              pos="{spike_center_x:.3f} {spike_center_y:.3f} {spike_pos_z:.3f}" 
              zaxis="{dir_x:.3f} {dir_y:.3f} {dir_z:.3f}" 
              size="{sp_rad:.3f} {sp_len / 2.0:.3f}" 
              rgba="0.85 0.45 0.1 1" contype="1" conaffinity="1"/>"""

            self.obstacle_data.append((ox, oy, h_total, spikes_list))

            obstacle_bodies_xml += f"""
    <body name="obstacle_{i}" pos="{ox} {oy} {h_half}">
      <geom name="geom_obstacle_{i}" type="cylinder" size="{config.CYLINDER_RADIUS} {h_half}" rgba="0.1 0.6 0.25 1" contype="1" conaffinity="1"/>{spikes_xml}
    </body>"""

        # Cache mảng NumPy cố định cho cả episode để vector hóa phép tính khoảng cách & APF 3D
        self._obs_xy = np.array([[o[0], o[1]] for o in self.obstacle_data], dtype=np.float64).reshape(-1, 2)
        self._obs_h = np.array([o[2] for o in self.obstacle_data], dtype=np.float64)
        spike_bases = []
        spike_tips = []
        spike_rads = []
        for o in self.obstacle_data:
            for (sp_x, sp_y, sp_z, sp_len, sp_rad) in o[3]:
                tip_norm = math.hypot(sp_x, sp_y) + 1e-8
                base_x = o[0] + config.CYLINDER_RADIUS * (sp_x / tip_norm)
                base_y = o[1] + config.CYLINDER_RADIUS * (sp_y / tip_norm)
                spike_bases.append([base_x, base_y, sp_z])
                spike_tips.append([o[0] + sp_x, o[1] + sp_y, sp_z])
                spike_rads.append(sp_rad)
        self._spike_bases = np.array(spike_bases, dtype=np.float64).reshape(-1, 3)
        self._spike_tips = np.array(spike_tips, dtype=np.float64).reshape(-1, 3)
        self._spike_rads = np.array(spike_rads, dtype=np.float64)

        goal_x, goal_y, goal_z = goal_pos[0], goal_pos[1], goal_pos[2]
        goal_radius = getattr(config, "GOAL_THRESHOLD", 2.0)
        goal_body_xml = f"""
    <body name="goal_sphere" pos="{goal_x} {goal_y} {goal_z}">
      <geom type="sphere" pos="0 0 0" size="{goal_radius}" rgba="1 0.2 0.2 1" contype="0" conaffinity="0"/>
    </body>"""

        y_min_limit = float(goal_pos[1] - config.OVERMAP_PAST_GOAL_DISTANCE)
        y_max_limit = float(start_pos[1] + config.OVERMAP_BEHIND_START_DISTANCE)

        obs_xs = [obs[0] for obs in self.obstacle_data]
        min_obs_x = min(obs_xs) if obs_xs else -5.0
        max_obs_x = max(obs_xs) if obs_xs else 5.0
        x_min_limit = float(min(min_obs_x - config.OVERMAP_X_MARGIN, start_pos[0] - 0.5, goal_pos[0] - 0.5))
        x_max_limit = float(max(max_obs_x + config.OVERMAP_X_MARGIN, start_pos[0] + 0.5, goal_pos[0] + 0.5))

        self.x_min_limit = x_min_limit
        self.x_max_limit = x_max_limit
        self.y_min_limit = y_min_limit
        self.y_max_limit = y_max_limit

        len_x = abs(x_max_limit - x_min_limit)
        len_y = abs(y_max_limit - y_min_limit)
        mid_x = (x_min_limit + x_max_limit) / 2.0
        mid_y = (y_min_limit + y_max_limit) / 2.0
        line_w = 0.035
        line_h = 0.005

        boundary_lines_xml = f"""
    <!-- 4 Đường viền trắng chạy trên mặt đất giới hạn phạm vi bay của Drone -->
    <geom name="boundary_line_left" type="box" pos="{x_min_limit:.3f} {mid_y:.3f} 0.006" size="{line_w} {len_y / 2.0:.3f} {line_h}" rgba="1 1 1 0.95" contype="0" conaffinity="0"/>
    <geom name="boundary_line_right" type="box" pos="{x_max_limit:.3f} {mid_y:.3f} 0.006" size="{line_w} {len_y / 2.0:.3f} {line_h}" rgba="1 1 1 0.95" contype="0" conaffinity="0"/>
    <geom name="boundary_line_back" type="box" pos="{mid_x:.3f} {y_max_limit:.3f} 0.006" size="{len_x / 2.0:.3f} {line_w} {line_h}" rgba="1 1 1 0.95" contype="0" conaffinity="0"/>
    <geom name="boundary_line_front" type="box" pos="{mid_x:.3f} {y_min_limit:.3f} 0.006" size="{len_x / 2.0:.3f} {line_w} {line_h}" rgba="1 1 1 0.95" contype="0" conaffinity="0"/>"""

        drone_x, drone_y, drone_z = start_pos[0], start_pos[1], start_pos[2]
        show_m = getattr(self, "show_marker", False) and self.gui_mode
        marker_xml = ""
        if show_m:
            marker_xml = """
      <geom name="drone0_arrow_stem" type="cylinder" pos="0 0 1.8" size="0.12 0.7" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <geom name="drone0_arrow_pointer" type="sphere" pos="0 0 0.8" size="0.4" rgba="1 1 1 1" contype="0" conaffinity="0"/>"""

        if self.gui_mode:
            meshdir = str(CF2_MESH_DIR).replace("\\", "/")
            visual_meshes = "\n".join(
                f'    <mesh file="{meshdir}/cf2_{i}.obj" name="cf2_vis_{i}"/>'
                for i in range(7)
            )
            cf2_materials = """    <material name="polished_plastic" rgba="0.631 0.659 0.678 1"/>
    <material name="polished_gold" rgba="0.969 0.878 0.6 1"/>
    <material name="medium_gloss_plastic" rgba="0.109 0.184 0.0 1"/>
    <material name="propeller_plastic" rgba="0.792 0.820 0.933 1"/>
    <material name="white" rgba="1 1 1 1"/>
    <material name="body_frame_plastic" rgba="0.102 0.102 0.102 1"/>
    <material name="burnished_chrome" rgba="0.898 0.898 0.898 1"/>"""
            drone_vis_geoms = """
      <geom mesh="cf2_vis_0" material="propeller_plastic" class="visual"/>
      <geom mesh="cf2_vis_1" material="medium_gloss_plastic" class="visual"/>
      <geom mesh="cf2_vis_2" material="polished_gold" class="visual"/>
      <geom mesh="cf2_vis_3" material="polished_plastic" class="visual"/>
      <geom mesh="cf2_vis_4" material="burnished_chrome" class="visual"/>
      <geom mesh="cf2_vis_5" material="body_frame_plastic" class="visual"/>
      <geom mesh="cf2_vis_6" material="white" class="visual"/>"""
        else:
            visual_meshes = ""
            cf2_materials = ""
            drone_vis_geoms = ""

        drone_xml = f"""
    <body name="drone0" pos="{drone_x} {drone_y} {drone_z}" quat="0.707 0 0 -0.707">
      <freejoint name="drone0_joint"/>
      <inertial pos="0 0 0" mass="0.027" diaginertia="1.4e-5 1.4e-5 2.1e-5"/>
      <geom name="drone0_collision" type="cylinder" size="0.06 0.025" rgba="0 0 0 0" contype="1" conaffinity="1"/>{drone_vis_geoms}{marker_xml}
      <site name="drone0_center" pos="0 0 0" group="5"/>
      <site name="drone0_prop0" pos="0.028 0.028 0" group="5"/>
      <site name="drone0_prop1" pos="-0.028 0.028 0" group="5"/>
      <site name="drone0_prop2" pos="-0.028 -0.028 0" group="5"/>
      <site name="drone0_prop3" pos="0.028 -0.028 0" group="5"/>
      <camera name="drone0_cam" pos="0.03 0 0.01" xyaxes="0 -1 0 0 0 1" fovy="{getattr(config, 'CAMERA_FOVY', 75.0)}"/>
    </body>"""

        sensors_xml = """
    <gyro name="drone0_gyro" site="drone0_center"/>
    <accelerometer name="drone0_acc" site="drone0_center"/>
    <framequat name="drone0_quat" objtype="site" objname="drone0_center"/>
    <framepos name="drone0_pos" objtype="site" objname="drone0_center"/>
    <framelinvel name="drone0_vel" objtype="site" objname="drone0_center"/>
    <frameangvel name="drone0_angvel" objtype="site" objname="drone0_center"/>"""

        full_xml = f"""<mujoco model="drone_ppo_curriculum">
  <option integrator="RK4" density="1.225" viscosity="1.8e-5" timestep="0.00416666"/>
  <compiler inertiafromgeom="false" autolimits="true"/>

  <default>
    <default class="cf2">
      <default class="visual">
        <geom group="2" type="mesh" contype="0" conaffinity="0"/>
      </default>
    </default>
  </default>

  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.4 0.4 0.4" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-20" elevation="-20"/>
    <quality shadowsize="0"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
{cf2_materials}
{visual_meshes}
  </asset>

  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" directional="true" castshadow="false"/>
    <geom name="floor" size="20 30 0.05" type="plane" material="groundplane" contype="1" conaffinity="1"/>
{drone_xml}
{obstacle_bodies_xml}
{goal_body_xml}
{boundary_lines_xml}
  </worldbody>

  <sensor>
{sensors_xml}
  </sensor>
</mujoco>"""
        return full_xml
