"""
Thu thập dữ liệu chuyên gia (Replay Buffer Seeding) từ model SAC đã huấn luyện
để nạp khởi tạo ấm (Warm-start) cho thuật toán TD3 trên môi trường mới.

Cơ chế pha trộn 3 nguồn hành động (tránh hiện tượng Critic TD3 ảo tưởng ở vùng ngoài dữ liệu mẫu):
  1. Pure Expert SAC (mặc định 60%): Đường bay tối ưu, tỷ lệ chạm đích cao (+20 điểm).
  2. Noisy Expert SAC (mặc định 25%): Đường bay chuyên gia + nhiễu Gaussian để lấy các pha cứu nguy sát gai & va chạm (-20 điểm).
  3. Random Exploration (mặc định 15%): Hành động ngẫu nhiên để phủ vùng hành động xấu (văng biên, đâm cột sớm).

File đầu ra nén (.npz) chỉ nặng ~150-300 MB (thay vì 6-11 GB của file .pkl thô) và tương thích với mọi --buffer-size, --num-cpu của TD3.

Cách chạy:
  python collect_expert_buffer.py --sac-model models/SAC_No-Curriculum/ten_file_sac.zip --steps 40000 --num-cpu 6 --level 5
"""

import os
import sys
import time
import argparse
import multiprocessing as mp
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
workspace_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
for path in [current_dir, parent_dir, workspace_root]:
    if path not in sys.path:
        sys.path.insert(0, path)

import config
from drone_ppo_curriculum_env import DronePPOCurriculumEnv
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

MODELS_DIR = os.path.join(current_dir, "models")
BUFFERS_DIR = os.path.join(current_dir, "buffers")


def get_default_sac_path() -> str:
    final_path = os.path.join(MODELS_DIR, "sac", f"drone_sac_level{len(config.GOAL_Y_RANGES) - 1}_final.zip")
    if os.path.exists(final_path):
        return final_path
    if os.path.exists(MODELS_DIR):
        zips = [
            os.path.relpath(os.path.join(root, f), MODELS_DIR)
            for root, _, files in os.walk(MODELS_DIR)
            for f in files if f.startswith("drone_sac") and f.endswith(".zip")
        ]
        if zips:
            zips.sort(key=lambda f: os.path.getmtime(os.path.join(MODELS_DIR, f)), reverse=True)
            return os.path.join(MODELS_DIR, zips[0])
    return final_path


def make_env(rank: int, seed: int = 100, level: int = 5):
    def _init():
        env = DronePPOCurriculumEnv(gui=False)
        env.set_level(level)
        env.reset(seed=seed + rank)
        return env
    return _init


def parse_args():
    max_lvl = len(config.GOAL_Y_RANGES) - 1
    parser = argparse.ArgumentParser(description="Thu thập Replay Buffer mồi từ chuyên gia SAC cho TD3")
    parser.add_argument("--sac-model", type=str, default=None, help="Đường dẫn model SAC (.zip). Mặc định: tự tìm file drone_sac mới nhất")
    parser.add_argument("--output", type=str, default=os.path.join(BUFFERS_DIR, "sac_expert_buffer.npz"), help="Đường dẫn lưu file buffer nén (.npz)")
    parser.add_argument("--steps", type=int, default=40000, help="Tổng số bước (transitions) cần thu thập (Mặc định: 40,000)")
    parser.add_argument("--num-cpu", type=int, default=6, help="Số CPU chạy song song thu thập mẫu (Mặc định: 6)")
    parser.add_argument("--level", type=int, default=max_lvl, help=f"Cấp độ môi trường thu thập (0 đến {max_lvl}, Mặc định: {max_lvl})")
    parser.add_argument("--expert-ratio", type=float, default=0.60, help="Tỷ lệ tập bay dùng SAC chuẩn deterministic (Mặc định: 0.60)")
    parser.add_argument("--noisy-ratio", type=float, default=0.25, help="Tỷ lệ tập bay dùng SAC + nhiễu Gaussian (Mặc định: 0.25, phần còn lại là Random)")
    parser.add_argument("--noise-std", type=float, default=0.25, help="Độ lệch chuẩn nhiễu cộng vào SAC ở chế độ Noisy (Mặc định: 0.25)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Thiết bị chạy SAC predict (Mặc định: auto)")
    args = parser.parse_args()

    if not 0 <= args.level <= max_lvl:
        parser.error(f"--level phải nằm trong [0, {max_lvl}]")
    if args.expert_ratio + args.noisy_ratio > 1.0 or args.expert_ratio < 0 or args.noisy_ratio < 0:
        parser.error("Tổng --expert-ratio + --noisy-ratio phải nằm trong [0.0, 1.0]")
    return args


def sample_worker_mode(rng: np.random.Generator, expert_ratio: float, noisy_ratio: float) -> int:
    """0 = Pure Expert, 1 = Noisy Expert, 2 = Pure Random."""
    u = float(rng.random())
    if u < expert_ratio:
        return 0
    elif u < expert_ratio + noisy_ratio:
        return 1
    return 2


def main():
    args = parse_args()
    sac_path = args.sac_model if (args.sac_model and os.path.exists(args.sac_model)) else get_default_sac_path()
    if not os.path.exists(sac_path):
        print(f"❌ Không tìm thấy file model SAC tại: {sac_path}")
        print("   Hãy truyền đường dẫn chính xác qua cờ --sac-model <duong_dan_file.zip>")
        return

    rand_ratio = max(0.0, 1.0 - args.expert_ratio - args.noisy_ratio)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print("=" * 88)
    print("🧪 THU THẬP REPLAY BUFFER CHUYÊN GIA TỪ SAC CHO TD3 (GRADUATION)")
    print("=" * 88)
    print(f"📦 Model chuyên gia SAC : {sac_path}")
    print(f"💾 File xuất Buffer     : {args.output}")
    print(f"🎯 Cấp độ (Level)       : Level {args.level} | Tổng mẫu cần gom: {args.steps:,} | Workers: {args.num_cpu}")
    print(f"🎲 Tỷ lệ pha trộn mẫu   : {args.expert_ratio*100:.0f}% SAC Chuẩn | {args.noisy_ratio*100:.0f}% SAC Nhiễu (σ={args.noise_std}) | {rand_ratio*100:.0f}% Ngẫu nhiên")
    print("-" * 88)

    env_fns = [make_env(rank=i, seed=100, level=args.level) for i in range(args.num_cpu)]
    raw_vec_env = VecMonitor(SubprocVecEnv(env_fns))

    # Nạp SAC (SB3 tự động bọc VecTransposeImage cho ảnh sang (C, H, W) khớp với ReplayBuffer)
    sac_model = SAC.load(sac_path, env=raw_vec_env, buffer_size=1, device=args.device)
    env = sac_model.get_env()

    n_envs = args.num_cpu
    total_target = args.steps
    rng = np.random.default_rng(2026)

    obs = env.reset()
    rgb_shape = obs["rgb"].shape[1:]      # (3, 64, 64)
    state_shape = obs["state"].shape[1:]  # (18,)
    act_dim = env.action_space.shape[-1]  # 3

    # Cấp phát mảng lưu trữ đúng số bước cần thu thập
    obs_rgb_buf = np.zeros((total_target, *rgb_shape), dtype=np.uint8)
    obs_state_buf = np.zeros((total_target, *state_shape), dtype=np.float32)
    next_rgb_buf = np.zeros((total_target, *rgb_shape), dtype=np.uint8)
    next_state_buf = np.zeros((total_target, *state_shape), dtype=np.float32)
    actions_buf = np.zeros((total_target, act_dim), dtype=np.float32)
    rewards_buf = np.zeros((total_target,), dtype=np.float32)
    dones_buf = np.zeros((total_target,), dtype=np.bool_)
    timeouts_buf = np.zeros((total_target,), dtype=np.bool_)

    # Gán chế độ cho từng worker theo từng tập bay
    worker_modes = [sample_worker_mode(rng, args.expert_ratio, args.noisy_ratio) for _ in range(n_envs)]

    collected = 0
    wins_by_mode = [0, 0, 0]
    eps_by_mode = [0, 0, 0]
    collisions = 0
    start_t = time.time()

    try:
        while collected < total_target:
            # Dự đoán hành động từ SAC cho cả batch n_envs
            sac_actions, _ = sac_model.predict(obs, deterministic=True)
            actions = sac_actions.copy()

            for i in range(n_envs):
                m = worker_modes[i]
                if m == 1:
                    noise = rng.normal(0.0, args.noise_std, size=act_dim).astype(np.float32)
                    actions[i] = np.clip(actions[i] + noise, -1.0, 1.0)
                elif m == 2:
                    actions[i] = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)

            next_obs, rewards, dones, infos = env.step(actions)

            for i in range(n_envs):
                if collected >= total_target:
                    break

                obs_rgb_buf[collected] = obs["rgb"][i]
                obs_state_buf[collected] = obs["state"][i]
                actions_buf[collected] = actions[i]
                rewards_buf[collected] = rewards[i]
                dones_buf[collected] = bool(dones[i])
                timeouts_buf[collected] = bool(infos[i].get("TimeLimit.truncated", False))

                # Khi tập kết thúc (done=True), next_obs trả về từ VecEnv là trạng thái reset của tập mới,
                # phải lấy terminal_observation thật sự của bước cuối giống chuẩn SB3!
                if dones[i] and "terminal_observation" in infos[i]:
                    term_obs = infos[i]["terminal_observation"]
                    next_rgb_buf[collected] = term_obs["rgb"]
                    next_state_buf[collected] = term_obs["state"]
                else:
                    next_rgb_buf[collected] = next_obs["rgb"][i]
                    next_state_buf[collected] = next_obs["state"][i]

                if dones[i]:
                    m = worker_modes[i]
                    eps_by_mode[m] += 1
                    if infos[i].get("win", False):
                        wins_by_mode[m] += 1
                    if infos[i].get("collision", False):
                        collisions += 1
                    worker_modes[i] = sample_worker_mode(rng, args.expert_ratio, args.noisy_ratio)

                collected += 1

            obs = next_obs

            if collected % max(n_envs * 400, 2400) < n_envs or collected >= total_target:
                elapsed = max(1e-3, time.time() - start_t)
                fps = collected / elapsed
                total_eps = sum(eps_by_mode)
                total_wins = sum(wins_by_mode)
                wr_all = (total_wins / total_eps * 100.0) if total_eps > 0 else 0.0
                wr_exp = (wins_by_mode[0] / eps_by_mode[0] * 100.0) if eps_by_mode[0] > 0 else 0.0
                print(
                    f"   ⏳ Đã gom: {collected:>7,}/{total_target:,} mẫu ({collected/total_target*100:5.1f}%) | "
                    f"FPS: {fps:4.1f} | Tập xong: {total_eps} | Win chung: {wr_all:4.1f}% (SAC chuẩn: {wr_exp:4.1f}%) | Va chạm: {collisions}"
                )

        print("\n💾 Đang nén và ghi dữ liệu ra ổ cứng (vui lòng đợi vài giây)...")
        np.savez_compressed(
            args.output,
            obs_rgb=obs_rgb_buf,
            obs_state=obs_state_buf,
            next_rgb=next_rgb_buf,
            next_state=next_state_buf,
            actions=actions_buf,
            rewards=rewards_buf,
            dones=dones_buf,
            timeouts=timeouts_buf,
        )
        size_mb = os.path.getsize(args.output) / (1024 ** 2)
        total_eps = sum(eps_by_mode)
        print("=" * 88)
        print(f"🎉 HOÀN TẤT! Đã lưu {collected:,} mẫu vào: {args.output} ({size_mb:.1f} MB)")
        print(f"   • SAC Chuẩn : {wins_by_mode[0]}/{eps_by_mode[0]} tập thắng ({wins_by_mode[0]/max(1,eps_by_mode[0])*100:.1f}%)")
        print(f"   • SAC Nhiễu : {wins_by_mode[1]}/{eps_by_mode[1]} tập thắng ({wins_by_mode[1]/max(1,eps_by_mode[1])*100:.1f}%)")
        print(f"   • Ngẫu nhiên: {wins_by_mode[2]}/{eps_by_mode[2]} tập thắng ({wins_by_mode[2]/max(1,eps_by_mode[2])*100:.1f}%)")
        print(f"   • Tổng mẫu va chạm (-20 điểm): {collisions}/{total_eps} tập")
        print("-" * 88)
        print("🚀 Lệnh chạy TD3 nạp sẵn Buffer chuyên gia này:")
        print(f"   python train_parallel_td3.py --exp-name TD3_Seeded --no-curriculum --resume-buffer {args.output} --learning-starts 0 --timesteps 1500000 --num-cpu {args.num_cpu} --buffer-size 250000 --batch-size 256 --lr 1e-4 --gamma 0.99 --policy-delay 2 --action-noise 0.15 --device cuda")
        print("=" * 88)
    finally:
        env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
