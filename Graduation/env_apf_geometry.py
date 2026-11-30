"""Module hình học khoảng cách vật cản & Trường thế nhân tạo (APF) cho DronePPOCurriculumEnv."""

import math
import numpy as np
import config


class APFGeometryMixin:
    """Chứa các phép tính khoảng cách cột/gai (vector hóa NumPy) và gợi ý hướng an toàn APF."""

    def _get_distance_to_obstacle(self, obs_idx: int) -> float:
        """Tính khoảng cách ngắn nhất từ drone đến bề mặt cột trụ và các gai của cột trụ thứ obs_idx."""
        drone_p = self.pos[0]
        ox, oy, h_total, spikes = self.obstacle_data[obs_idx]
        d_center = math.hypot(drone_p[0] - ox, drone_p[1] - oy)
        d_surf = max(0.0, d_center - config.CYLINDER_RADIUS)
        if drone_p[2] > h_total:
            dz = drone_p[2] - h_total
            obs_d = math.hypot(d_surf, dz)
        else:
            obs_d = d_surf

        for (sp_x, sp_y, sp_z, sp_len, sp_rad) in spikes:
            tip_x = ox + sp_x
            tip_y = oy + sp_y
            tip_z = sp_z
            dist_tip = np.linalg.norm(drone_p - np.array([tip_x, tip_y, tip_z]))
            dist_spike_surf = max(0.0, dist_tip - sp_rad)
            if dist_spike_surf < obs_d:
                obs_d = dist_spike_surf

        return float(obs_d)

    def _get_min_obstacle_distance_legacy(self) -> float:
        """Bản vòng lặp gốc (giữ lại để đối chiếu trong test_env_equivalence.py)."""
        if not self.obstacle_data:
            return 999.0
        return float(min(self._get_distance_to_obstacle(i) for i in range(len(self.obstacle_data))))

    def _get_min_obstacle_distance(self) -> float:
        """Tính khoảng cách ngắn nhất từ drone đến tất cả cột trụ VÀ bề mặt các gai (vector hóa NumPy)."""
        if not self.obstacle_data:
            return 999.0
        p = self.pos[0]
        d_center = np.hypot(p[0] - self._obs_xy[:, 0], p[1] - self._obs_xy[:, 1])
        d_surf = np.maximum(0.0, d_center - config.CYLINDER_RADIUS)
        col_d = np.where(p[2] > self._obs_h, np.hypot(d_surf, p[2] - self._obs_h), d_surf)
        best = float(col_d.min())
        if self._spike_rads.shape[0] > 0:
            diff = self._spike_tips - p
            dist_tips = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            best = min(best, float(np.maximum(0.0, dist_tips - self._spike_rads).min()))
        return best

    def _compute_apf_hint(self):
        """
        Tính toán gợi ý hành động an toàn dựa trên Trường thế nhân tạo (APF - Artificial Potential Field):
        1. Hướng mục tiêu (Attractive): Kéo Drone thẳng về vị trí Đích trên mặt phẳng ngang XY.
        2. Né hành lang va chạm (Anticipatory Corridor Deflection): Phát hiện cột cản trên đường đi và bẻ lái né trước.
        3. Phản xạ lực đẩy khẩn cấp sát bề mặt (Emergency Surface Repulsion): Đẩy lùi dạt ra xa nếu cự ly tới cột hoặc gai < ngưỡng.
        4. Chuyển đổi sang hệ quy chiếu thân Drone (Body Frame) đồng bộ hoàn hảo với không gian hành động [-1.0, 1.0]:
           - alpha_safe_hint: Gợi ý góc lái [-1.0, 1.0]
           - beta_safe_hint: Gợi ý góc ngẩng/chúc [-1.0, 1.0]
        """
        cur_p = self.pos[0]
        cur_rpy = self.rpy[0]
        goal_p = self.goal[0]

        v_goal = (goal_p - cur_p)[:2]
        d_goal = float(np.linalg.norm(v_goal))
        if d_goal < 1e-4:
            return 0.0, 0.0
        u_goal = v_goal / d_goal

        lookahead_range = float(getattr(config, "APF_LOOKAHEAD_RANGE", 1.0))
        repulsion_range = float(getattr(config, "APF_REPULSION_RANGE", 0.35))
        repulsion_gain = float(getattr(config, "APF_REPULSION_GAIN", 0.6))

        r_corridor = config.CYLINDER_RADIUS + 0.35
        max_deflect_angle = 0.0
        best_deflect_dir = 0.0

        for ox, oy, h_total, spikes in self.obstacle_data:
            v_obs = np.array([ox, oy]) - cur_p[:2]
            proj = float(np.dot(v_obs, u_goal))

            if lookahead_range > 0.15 and 0.15 < proj < min(d_goal, lookahead_range):
                lat_vec = v_obs - proj * u_goal
                lat_dist = float(np.linalg.norm(lat_vec))

                if lat_dist < r_corridor:
                    needed_clearance = r_corridor - lat_dist
                    deflect_angle = math.atan2(needed_clearance, proj)

                    cross = u_goal[0] * v_obs[1] - u_goal[1] * v_obs[0]
                    if abs(cross) < 1e-3:
                        steer_side = -1.0 if cur_p[0] > 0 else 1.0
                    else:
                        steer_side = -1.0 if cross > 0 else 1.0

                    if deflect_angle > max_deflect_angle:
                        max_deflect_angle = deflect_angle
                        best_deflect_dir = steer_side

        base_yaw = math.atan2(u_goal[1], u_goal[0])
        desired_yaw = base_yaw + best_deflect_dir * max_deflect_angle

        f_rep_xy = np.zeros(2, dtype=np.float32)
        for ox, oy, h_total, spikes in self.obstacle_data:
            dx = cur_p[0] - ox
            dy = cur_p[1] - oy
            d_center = math.hypot(dx, dy)
            d_surf = max(0.0, d_center - config.CYLINDER_RADIUS)
            norm_rep = np.array([dx / (d_center + 1e-6), dy / (d_center + 1e-6)])

            for (sp_x, sp_y, sp_z, sp_len, sp_rad) in spikes:
                tip_pos = np.array([ox + sp_x, oy + sp_y, sp_z])
                v_tip = cur_p - tip_pos
                dist_tip = float(np.linalg.norm(v_tip))
                d_sp = max(0.0, dist_tip - sp_rad)
                if d_sp < d_surf:
                    d_surf = d_sp
                    norm_rep = v_tip[:2] / (dist_tip + 1e-6)

            if repulsion_range > 0.0 and d_surf < repulsion_range:
                rep_mag = (repulsion_range - d_surf) / repulsion_range
                f_rep_xy += rep_mag * norm_rep

        if np.linalg.norm(f_rep_xy) > 1e-3:
            v_des = np.array([math.cos(desired_yaw), math.sin(desired_yaw)]) + repulsion_gain * f_rep_xy
            desired_yaw = math.atan2(v_des[1], v_des[0])

        cur_yaw = float(cur_rpy[2])
        delta_yaw = (desired_yaw - cur_yaw + math.pi) % (2 * math.pi) - math.pi
        max_alpha_rad = math.radians(float(getattr(config, "MAX_ALPHA_DEG", 35.0)))
        alpha_safe_hint = float(np.clip(delta_yaw / max_alpha_rad, -1.0, 1.0))

        dz = goal_p[2] - cur_p[2]
        desired_pitch = math.atan2(dz, d_goal)
        max_beta_rad = math.radians(float(getattr(config, "MAX_BETA_DEG", 30.0)))
        beta_safe_hint = float(np.clip(desired_pitch / max_beta_rad, -1.0, 1.0))

        return alpha_safe_hint, beta_safe_hint
