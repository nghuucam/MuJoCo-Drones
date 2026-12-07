"""Module 3D Vortex Bounded APF Teacher cho DronePPOCurriculumEnv.

Vai trò:
- Chỉ dùng làm "người thầy ẩn" để chấm điểm qua Reward Shaping (tuyệt đối KHÔNG đưa vào obs).
- Hoạt động trên cả 3 Level Curriculum (Level 1: hút về đích + giữ biên Z; Level 2: thêm lực đẩy + xoáy cột;
  Level 3: thêm lực đẩy 3D đoạn thân & đầu gai).
- Hệ số phạt mềm tự động giảm dần theo tỷ lệ thắng hiện tại (Performance-Adaptive Guidance):
    beta_eff = APF_BETA_SCALE * (100 - win_rate_pct)   (mặc định 0.005 * (100 - WR%) trong [0, 0.50])
    r_apf    = -beta_eff * (1 - exp(-APF_REWARD_SHARPNESS * [(a0 - alpha_apf)^2 + (a1 - beta_apf)^2]))
"""

import math
import numpy as np
import config


class APFTeacherMixin:
    """Tính vector gợi ý 3D Vortex Bounded APF và phần thưởng bám thầy r_apf."""

    def set_win_rate(self, win_rate_pct: float) -> None:
        """Cập nhật tỷ lệ thắng hiện tại (0..100%) để điều chỉnh hệ số phạt mềm beta_eff."""
        wr = float(np.clip(win_rate_pct, 0.0, 100.0))
        self.current_win_rate_pct = wr
        if getattr(config, "APF_TEACHER_ENABLED", True):
            beta_scale = float(getattr(config, "APF_BETA_SCALE", 0.005))
            self.apf_beta_eff = float(beta_scale * (100.0 - wr))
        else:
            self.apf_beta_eff = 0.0

    def _compute_vortex_apf_action(self):
        """Tính góc lái mẫu (alpha_apf, beta_apf) trong [-1, 1] theo 3D Vortex Bounded APF."""
        cur_p = self.pos[0]
        cur_rpy = self.rpy[0]
        goal_p = self.goal[0]

        # 1. Lực hút về Đích 3D chuẩn hóa (độ dài = 1.0)
        v_goal = goal_p - cur_p
        d_goal = float(np.linalg.norm(v_goal))
        if d_goal < 1e-4:
            return 0.0, 0.0
        f_att = v_goal / d_goal
        f_total = f_att.astype(np.float64).copy()

        # 2. Lực đẩy hướng tâm + lực xoáy tiếp tuyến cho Cột trụ (chống kẹt local minima)
        obs_xy = getattr(self, "_obs_xy", None)
        if obs_xy is not None and obs_xy.shape[0] > 0:
            cyl_range = float(getattr(config, "APF_CYL_INFLUENCE_RANGE", 1.3))
            cyl_rad_gain = float(getattr(config, "APF_CYL_RADIAL_GAIN", 1.2))
            cyl_vor_gain = float(getattr(config, "APF_CYL_VORTEX_GAIN", 0.8))

            d_xy = cur_p[:2] - obs_xy  # (N, 2), hướng từ tâm cột ra drone
            d_center = np.hypot(d_xy[:, 0], d_xy[:, 1])  # (N,)
            d_surf = np.maximum(0.0, d_center - config.CYLINDER_RADIUS)
            mask = d_surf < cyl_range

            if np.any(mask):
                d_xy_m = d_xy[mask]
                d_c_m = d_center[mask]
                d_s_m = d_surf[mask]

                mag = ((cyl_range - d_s_m) / cyl_range) ** 2  # (K,) in (0, 1]
                n_rep = d_xy_m / (d_c_m[:, None] + 1e-6)      # (K, 2) hướng tâm đẩy ra
                t_rep = np.stack([-n_rep[:, 1], n_rep[:, 0]], axis=1)  # (K, 2) tiếp tuyến ngược kim đồng hồ

                # Chọn chiều xoáy s in {-1, +1} sao cho vector tiếp tuyến luôn thuận chiều về phía đích
                sym_sign = -1.0 if cur_p[0] > 0.0 else 1.0
                dot_tan = t_rep[:, 0] * f_att[0] + t_rep[:, 1] * f_att[1]
                s_dir = np.where(np.abs(dot_tan) < 1e-3, sym_sign, np.where(dot_tan >= 0.0, 1.0, -1.0))

                f_cyl_xy = np.sum(
                    mag[:, None] * (cyl_rad_gain * n_rep + cyl_vor_gain * s_dir[:, None] * t_rep),
                    axis=0,
                )
                f_total[0] += float(f_cyl_xy[0])
                f_total[1] += float(f_cyl_xy[1])

        # 3. Lực đẩy 3D cho toàn bộ đoạn thân & đầu Gai xương rồng (trọng số Z nhẹ 0.4)
        spike_bases = getattr(self, "_spike_bases", None)
        spike_tips = getattr(self, "_spike_tips", None)
        spike_rads = getattr(self, "_spike_rads", None)
        if spike_tips is not None and spike_rads is not None and spike_rads.shape[0] > 0:
            sp_range = float(getattr(config, "APF_SPIKE_INFLUENCE_RANGE", 0.6))
            sp_gain = float(getattr(config, "APF_SPIKE_GAIN", 1.2))
            sp_z_weight = float(getattr(config, "APF_SPIKE_Z_WEIGHT", 0.4))

            if spike_bases is not None and spike_bases.shape == spike_tips.shape:
                seg = spike_tips - spike_bases  # (M, 3)
                seg_len_sq = np.einsum("ij,ij->i", seg, seg) + 1e-8
                t_proj = np.clip(np.einsum("ij,ij->i", cur_p - spike_bases, seg) / seg_len_sq, 0.0, 1.0)
                closest = spike_bases + t_proj[:, None] * seg
            else:
                closest = spike_tips

            v_sp = cur_p - closest  # (M, 3), hướng từ điểm gần nhất trên gai ra drone
            dist_sp = np.sqrt(np.einsum("ij,ij->i", v_sp, v_sp))
            d_surf_sp = np.maximum(0.0, dist_sp - spike_rads)
            sp_mask = d_surf_sp < sp_range

            if np.any(sp_mask):
                v_m = v_sp[sp_mask]
                dist_m = dist_sp[sp_mask]
                d_s_m = d_surf_sp[sp_mask]
                mag_sp = ((sp_range - d_s_m) / sp_range) ** 2
                n_sp = v_m / (dist_m[:, None] + 1e-6)
                n_sp[:, 2] *= sp_z_weight
                f_sp = sp_gain * np.sum(mag_sp[:, None] * n_sp, axis=0)
                f_total += f_sp

        # 4. Lực đệm tránh biên sàn / trần (MIN_Z, MAX_Z)
        z_margin = float(getattr(config, "APF_Z_BOUND_MARGIN", 0.20))
        z_gain = float(getattr(config, "APF_Z_BOUND_GAIN", 0.6))
        if cur_p[2] < config.MIN_Z + z_margin:
            f_total[2] += z_gain * ((config.MIN_Z + z_margin - cur_p[2]) / z_margin)
        elif cur_p[2] > config.MAX_Z - z_margin:
            f_total[2] -= z_gain * ((cur_p[2] - (config.MAX_Z - z_margin)) / z_margin)

        # 5. Quy đổi F_total sang hệ quy chiếu thân Drone (alpha_apf, beta_apf) in [-1, 1]
        horiz_norm = math.hypot(float(f_total[0]), float(f_total[1]))
        if horiz_norm < 1e-6:
            return 0.0, 0.0

        desired_yaw = math.atan2(float(f_total[1]), float(f_total[0]))
        cur_yaw = float(cur_rpy[2])
        delta_yaw = (desired_yaw - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
        max_alpha_rad = math.radians(float(getattr(config, "MAX_ALPHA_DEG", 35.0)))
        alpha_apf = float(np.clip(delta_yaw / max_alpha_rad, -1.0, 1.0))

        desired_pitch = math.atan2(float(f_total[2]), horiz_norm)
        max_beta_rad = math.radians(float(getattr(config, "MAX_BETA_DEG", 30.0)))
        beta_apf = float(np.clip(desired_pitch / max_beta_rad, -1.0, 1.0))

        return alpha_apf, beta_apf

    def _compute_apf_reward(self, norm_a: float, norm_b: float) -> float:
        """Tính phần thưởng phạt mềm có chặn trong [-beta_eff, 0] theo độ lệch với thầy APF."""
        if not getattr(config, "APF_TEACHER_ENABLED", True):
            return 0.0
        beta_eff = float(getattr(self, "apf_beta_eff", 0.0))
        if beta_eff <= 1e-9:
            return 0.0

        alpha_apf, beta_apf = self._compute_vortex_apf_action()
        err_sq = (norm_a - alpha_apf) ** 2 + (norm_b - beta_apf) ** 2
        sharpness = float(getattr(config, "APF_REWARD_SHARPNESS", 2.0))
        r_apf = -beta_eff * (1.0 - math.exp(-sharpness * err_sq))
        return float(r_apf)
