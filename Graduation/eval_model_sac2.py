import os
import sys
import time
import json
import argparse
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import config
from drone_ppo_curriculum_env import DronePPOCurriculumEnv
from stable_baselines3 import SAC

MODELS_DIR = os.path.join(current_dir, "models")
LOGS_DIR = os.path.join(current_dir, "logs")


def get_default_model_path():
    final_path = os.path.join(MODELS_DIR, "sac", f"drone_sac_level{len(config.GOAL_Y_RANGES) - 1}_final.zip")
    if os.path.exists(final_path):
        return final_path
    if os.path.exists(MODELS_DIR):
        zips = [
            os.path.relpath(os.path.join(root, f), MODELS_DIR)
            for root, _, files in os.walk(MODELS_DIR)
            for f in files
            if f.startswith("drone_sac") and f.endswith(".zip")
        ]
        if zips:
            zips.sort(key=lambda f: os.path.getmtime(os.path.join(MODELS_DIR, f)), reverse=True)
            return os.path.join(MODELS_DIR, zips[0])
    return final_path


def parse_bool_arg(val):
    if isinstance(val, bool):
        return val
    v = str(val).strip().lower()
    if v in ("true", "1", "yes", "y", "t"):
        return True
    if v in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError(f"Giá trị boolean không hợp lệ: '{val}' (hãy truyền True hoặc False)")


def mask_observation(obs, apf_mode: str = "zero", camera_normal: bool = True):
    """Vô hiệu hóa thông tin APF hint (state[16:18]) và/hoặc làm nhiễu ảnh Camera FPV (rgb) trước khi đưa vào model."""
    masked_state = obs["state"].copy()
    if apf_mode == "zero":
        masked_state[16] = 0.0
        masked_state[17] = 0.0
    elif apf_mode == "random":
        masked_state[16] = float(np.random.uniform(-1.0, 1.0))
        masked_state[17] = float(np.random.uniform(-1.0, 1.0))

    if camera_normal:
        masked_rgb = obs["rgb"]
    else:
        # Tạo nhiễu hạt ngẫu nhiên toàn khung hình [0, 255] giống như che/hỏng camera
        masked_rgb = np.random.randint(0, 256, size=obs["rgb"].shape, dtype=np.uint8)

    return {
        "rgb": masked_rgb,
        "state": masked_state,
    }


def mask_apf_hint(obs, mode: str = "zero"):
    """Giữ hàm tương thích ngược: chỉ loại bỏ APF hint."""
    return mask_observation(obs, apf_mode=mode, camera_normal=True)


def evaluate():
    parser = argparse.ArgumentParser(
        description="Đánh giá Model SAC đã huấn luyện với Ablation Test: chặn APF hint và/hoặc làm nhiễu Camera FPV"
    )
    parser.add_argument("--model-path",   type=str, default=None, help="Đường dẫn file model (.zip). Mặc định: tự tìm model SAC mới nhất")
    parser.add_argument("--level",        type=int, default=5,    help="Cấp độ cần test (0 đến 5, Mặc định: 5)")
    parser.add_argument("--episodes",     type=int, default=5,    help="Số lượng episode test (Mặc định: 5)")
    parser.add_argument("--apf-mode",     type=str, default="zero", choices=["zero", "random", "none"],
                        help="Chế độ APF hint: 'zero' (gán = 0.0, Mặc định), 'random' (nhiễu [-1, 1]), hoặc 'none' (giữ nguyên APF bình thường)")
    parser.add_argument("--no-camera",    type=parse_bool_arg, nargs="?", const=False, default=True,
                        help="Chế độ Camera FPV: True = camera bình thường (Mặc định), False = camera bị nhiễu giống như che camera")
    parser.add_argument("--no-gui",       action="store_true",    help="Tắt giao diện 3D (Chỉ in kết quả log)")
    parser.add_argument("--show-marker",  action="store_true",    help="Bật lại con trỏ chấm trắng khổng lồ trên đầu Drone")
    parser.add_argument("--quiet",        action="store_true",    help="Ẩn bảng in tọa độ chi tiết từng bước")
    parser.add_argument("--failed-log",   type=str, default=os.path.join(LOGS_DIR, "failed_trajectories_sac_no_apf.json"),
                        help="Đường dẫn lưu file JSON các quỹ đạo thất bại")
    args = parser.parse_args()

    max_level = len(config.GOAL_Y_RANGES) - 1
    if not 0 <= args.level <= max_level:
        parser.error(f"--level phải nằm trong khoảng 0 đến {max_level} (nhận được: {args.level})")

    model_path = args.model_path if (args.model_path and os.path.exists(args.model_path)) else get_default_model_path()

    camera_normal = bool(args.no_camera)
    cam_status_str = "BÌNH THƯỜNG (True)" if camera_normal else "BỊ NHIỄU / CHE CAMERA (False)"
    apf_status_str = "GIỮ NGUYÊN (NONE)" if args.apf_mode == "none" else f"{args.apf_mode.upper()} (state[16:18] bị vô hiệu hóa)"
    mode_tag = f"APF: {args.apf_mode.upper()} | CAM: {'ON' if camera_normal else 'NOISE'}"

    print("=" * 80)
    print(f"🛸 ĐÁNH GIÁ MÔ HÌNH DRONE SAC — ABLATION TEST ({mode_tag})")
    print("=" * 80)
    print(f"📦 Đang nạp Model từ: {model_path}")

    if not os.path.exists(model_path):
        print(f"❌ KHÔNG TÌM THẤY FILE MODEL TẠI: {model_path}")
        return

    gui = not args.no_gui
    print(f"🎮 Giao diện 3D GUI : {'BẬT' if gui else 'TẮT'}")
    print(f"🎯 Cấp độ thử nghiệm: Level {args.level}")
    print(f"🚫 Chế độ APF Hint  : {apf_status_str}")
    print(f"📷 Chế độ Camera FPV: {cam_status_str}")
    print(f"💾 File log quỹ đạo thua: {args.failed_log}")
    print("-" * 80)

    env = DronePPOCurriculumEnv(gui=gui, show_marker=args.show_marker)
    env.set_level(args.level)

    model = SAC.load(model_path, env=env, buffer_size=1)
    print("✅ Đã nạp thành công mô hình SAC!")

    success_count = 0
    results = []
    failed_episodes_data = []

    for ep in range(args.episodes):
        print(f"\n▶️ --- EPISODE TEST {ep + 1}/{args.episodes} (Level {args.level} | {mode_tag}) ---")
        obs, info = env.reset()

        goal_p    = env.goal[0].copy()
        start_p   = env.pos[0].copy()
        init_dist = float(np.linalg.norm(start_p - goal_p))
        print(f"   🎯 Tọa độ Đích      : X={goal_p[0]:+6.2f}, Y={goal_p[1]:+6.2f}, Z={goal_p[2]:5.2f}m")
        print(f"   🛫 Vị trí Xuất phát : X={start_p[0]:+6.2f}, Y={start_p[1]:+6.2f}, Z={start_p[2]:5.2f}m  (Cách đích: {init_dist:.2f}m)")

        if not args.quiet:
            print(f"   {'Bước':<6} | {'Tọa độ Drone [X, Y, Z]':<26} | {'Cách đích':<10} | {'Độ cao ΔZ':<10} | {'Reward':<8}")
            print(f"   {'-'*6} + {'-'*26} + {'-'*10} + {'-'*10} + {'-'*8}")

        ep_traj_buffer = [{
            "step": 0,
            "x": float(start_p[0]),
            "y": float(start_p[1]),
            "z": float(start_p[2]),
            "dist_to_goal": float(init_dist),
            "reward": 0.0
        }]

        ep_reward  = 0.0
        step_count = 0

        for step in range(config.MAX_STEPS):
            obs_masked = mask_observation(obs, apf_mode=args.apf_mode, camera_normal=camera_normal)
            action, _states = model.predict(obs_masked, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            cur_p     = env.pos[0]
            dist_goal = float(np.linalg.norm(cur_p - goal_p))
            delta_z   = float(abs(cur_p[2] - goal_p[2]))

            ep_reward  += reward
            step_count += 1

            ep_traj_buffer.append({
                "step": int(step_count),
                "x": float(cur_p[0]),
                "y": float(cur_p[1]),
                "z": float(cur_p[2]),
                "dist_to_goal": float(dist_goal),
                "reward": float(reward)
            })

            if not args.quiet:
                coord_str = f"[{cur_p[0]:+6.2f}, {cur_p[1]:+6.2f}, {cur_p[2]:5.2f}m]"
                print(f"   #{step_count:03d}   | {coord_str:<26} | {dist_goal:7.2f}m   | {delta_z:7.2f}m   | {reward:+7.2f}")

            if hasattr(env, "_fpv_window") and env._fpv_window is not None:
                try:
                    env._fpv_window.title(
                        f"FPV ({mode_tag}) | Drone: [{cur_p[0]:+.2f}, {cur_p[1]:+.2f}, {cur_p[2]:.2f}] | Đích: {dist_goal:.2f}m"
                    )
                except Exception:
                    pass

            if gui:
                time.sleep(0.08)

            if terminated or truncated:
                break

        is_win      = bool(info.get("win",       False))
        is_col      = bool(info.get("collision",  False))
        is_overmap  = bool(info.get("over_map",   False))
        is_overstep = bool(info.get("over_step",  False))

        cur_p      = env.pos[0]
        final_dist = float(np.linalg.norm(cur_p - goal_p))

        if is_win:
            success_count += 1
            result_type = "win"
            status_str  = "🎉 THÀNH CÔNG (Tới Đích!)"
            ep_traj_buffer.clear()
        elif is_col:
            result_type = "collision"
            status_str  = "💥 VA CHẠM (Đâm Cột / Gai / Sàn)"
        elif is_overmap:
            result_type = "over_map"
            status_str  = "🚩 VĂNG MAP (Bay ra ngoài biên bản đồ)"
        elif is_overstep or truncated:
            result_type = "over_step"
            status_str  = f"⏱️ HẾT BƯỚC (Đạt tối đa {config.MAX_STEPS} bước - Truncated)"
        else:
            result_type = "other"
            status_str  = "🛑 KẾT THÚC (Không xác định)"

        results.append((ep_reward, result_type, final_dist, step_count))

        if not is_win and len(ep_traj_buffer) > 0:
            obs_list = []
            for obs_item in env.obstacle_data:
                ox, oy, h_total, spikes = obs_item
                spikes_list = [
                    {"x": float(sp[0]), "y": float(sp[1]), "z": float(sp[2]), "length": float(sp[3]), "radius": float(sp[4])}
                    for sp in spikes
                ]
                obs_list.append({
                    "x": float(ox),
                    "y": float(oy),
                    "height": float(h_total),
                    "spikes": spikes_list
                })

            failed_episodes_data.append({
                "episode_index": int(ep + 1),
                "level": int(args.level),
                "apf_mode": args.apf_mode,
                "no_camera": bool(camera_normal),
                "result_type": result_type,
                "reason": status_str,
                "total_reward": float(ep_reward),
                "total_steps": int(step_count),
                "final_distance": float(final_dist),
                "start_pos": [float(start_p[0]), float(start_p[1]), float(start_p[2])],
                "goal_pos": [float(goal_p[0]), float(goal_p[1]), float(goal_p[2])],
                "cylinder_radius": float(config.CYLINDER_RADIUS),
                "obstacles": obs_list,
                "trajectory": ep_traj_buffer
            })

        print(f"   - Kết quả           : {status_str}")
        print(f"   - Vị trí Drone cuối : X={cur_p[0]:.2f}, Y={cur_p[1]:.2f}, Z={cur_p[2]:.2f}")
        print(f"   - Vị trí Đích       : X={goal_p[0]:.2f}, Y={goal_p[1]:.2f}, Z={goal_p[2]:.2f}")
        print(f"   - Khoảng cách đích  : {final_dist:.2f}m  (Yêu cầu thắng: < {config.GOAL_THRESHOLD}m)")
        print(f"   - Tổng số bước      : {step_count} steps | Phần thưởng: {ep_reward:.2f}")

    if failed_episodes_data:
        os.makedirs(os.path.dirname(args.failed_log), exist_ok=True)
        with open(args.failed_log, "w", encoding="utf-8") as f:
            json.dump(failed_episodes_data, f, ensure_ascii=False, indent=2)
        print(f"\n📁 ĐÃ LƯU {len(failed_episodes_data)} QUỸ ĐẠO MÀN THUA VÀO: {args.failed_log}")

    n         = args.episodes
    wins      = [(r, d, s) for r, t, d, s in results if t == "win"]
    cols      = [(r, d, s) for r, t, d, s in results if t == "collision"]
    overmaps  = [(r, d, s) for r, t, d, s in results if t == "over_map"]
    oversteps = [(r, d, s) for r, t, d, s in results if t == "over_step"]
    others    = [(r, d, s) for r, t, d, s in results if t == "other"]
    all_rews  = [r for r, _, _, _ in results]

    def _row(label, data):
        cnt   = len(data)
        pct   = cnt / n * 100
        avg_r = float(np.mean([x[0] for x in data])) if data else 0.0
        avg_d = float(np.mean([x[1] for x in data])) if data else 0.0
        avg_s = float(np.mean([x[2] for x in data])) if data else 0.0
        return (
            f"   {label:<36} {cnt:>5}  {pct:>6.1f}%  "
            f"{avg_r:>+10.2f}  {avg_d:>11.2f}m  {avg_s:>8.1f}"
        )

    print("\n" + "=" * 80)
    print(f"📊 TỔNG HỢP KẾT QUẢ ĐÁNH GIÁ SAC ({mode_tag})")
    print("=" * 80)
    print(f"   • Tổng số Episode test   : {n}")
    print(f"   • Phần thưởng trung bình : {np.mean(all_rews):.2f}")
    print()
    print(
        f"   {'Loại kết quả':<36} {'SL':>5}  {'Tỉ lệ':>7}  "
        f"{'TB Reward':>10}  {'TB Cách đích':>13}  {'TB Bước':>8}"
    )
    print(f"   {'-'*36} {'-'*5}  {'-'*7}  {'-'*10}  {'-'*13}  {'-'*8}")
    print(_row("🎉 Thành công (tới đích)", wins))
    print(_row("💥 Va chạm (đâm cột/gai/sàn)", cols))
    print(_row("🚩 Văng map (bay ra ngoài biên)", overmaps))
    print(_row("⏱️  Hết bước (timeout)", oversteps))
    if others:
        print(_row("🛑 Khác (không xác định)", others))
    print("=" * 80)

    if cols:
        avg_col_dist = float(np.mean([d for _, d, _ in cols]))
        print(f"\n   💡 Va chạm : Trung bình xảy ra khi còn cách đích {avg_col_dist:.2f}m.")
    if oversteps:
        avg_os_dist = float(np.mean([d for _, d, _ in oversteps]))
        avg_os_step = float(np.mean([s for _, _, s in oversteps]))
        print(f"\n   💡 Hết bước: Trung bình còn cách đích {avg_os_dist:.2f}m sau {avg_os_step:.0f} bước.")
    if overmaps:
        print(f"\n   💡 Văng map: Drone mất định hướng và bay vượt ra ngoài biên bản đồ.")

    if failed_episodes_data:
        print(f"\n📊 ĐỂ VẼ CÁC MÀN CHƠI THUA, HÃY CHẠY LỆNH:")
        print(f"   python plot_failed_trajectories.py --input {args.failed_log}")
    print("=" * 80)

    env.close()


if __name__ == "__main__":
    evaluate()
