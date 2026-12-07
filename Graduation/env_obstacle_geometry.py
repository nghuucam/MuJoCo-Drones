"""Module hình học tính khoảng cách ngắn nhất tới cột trụ và gai cho DronePPOCurriculumEnv."""

import math
import numpy as np
import config


class ObstacleGeometryMixin:
    """Chứa các phép tính khoảng cách Euclid tới bề mặt cột trụ và các gai (vector hóa NumPy)."""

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
