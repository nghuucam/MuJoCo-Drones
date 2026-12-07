import os
import sys
import time
import argparse
from collections import deque
import multiprocessing as mp
import numpy as np
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
workspace_root = os.path.abspath(os.path.join(current_dir, "..", ".."))

for path in [current_dir, parent_dir, workspace_root]:
    if path not in sys.path:
        sys.path.insert(0, path)

from drone_ppo_curriculum_env import DronePPOCurriculumEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
import config
from flight_logger_callback import FlightLoggerCallback


class GlobalCurriculumCallback(BaseCallback):
    """Callback theo dõi Success Rate toàn cục để chuyển cấp Curriculum (Level 1 -> 2 -> 3)
    và cập nhật hệ số phạt mềm APF Teacher beta_eff = 0.005 * (100 - WR%) cho tất cả CPU workers."""

    def __init__(
        self,
        window_size: int = 100,
        threshold_advance: float = 0.8,
        threshold_retreat: float = 0.2,
        min_level: int = config.MIN_CURRICULUM_LEVEL,
        max_level: int = config.MAX_CURRICULUM_LEVEL,
        start_level: int = config.MIN_CURRICULUM_LEVEL,
        enable_level_switch: bool = True,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.window_size = window_size
        self.threshold_advance = threshold_advance
        self.threshold_retreat = threshold_retreat
        self.min_level = min_level
        self.max_level = max_level
        self.current_level = start_level
        self.enable_level_switch = enable_level_switch
        self.episode_outcomes = deque(maxlen=window_size)

    def _init_callback(self) -> None:
        self._update_env_levels()
        self._sync_apf_win_rate(0.0)

    def _update_env_levels(self) -> None:
        self.training_env.env_method("set_level", self.current_level)

    def _sync_apf_win_rate(self, win_rate_pct: float) -> None:
        self.training_env.env_method("set_win_rate", float(win_rate_pct))

    def _on_step(self) -> bool:
        wr = float(np.mean(self.episode_outcomes)) if len(self.episode_outcomes) > 0 else 0.0
        self.logger.record("curriculum/level", float(self.current_level))
        if len(self.episode_outcomes) > 0:
            self.logger.record("curriculum/win_rate", wr)
        if getattr(config, "APF_TEACHER_ENABLED", True):
            beta_eff = float(getattr(config, "APF_BETA_SCALE", 0.005) * (100.0 - wr * 100.0))
            self.logger.record("apf/beta_eff", beta_eff)

        if self.num_timesteps < getattr(self.model, "learning_starts", 0):
            return True

        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        updated = False
        for done, info in zip(dones, infos):
            if done and "is_success" in info:
                self.episode_outcomes.append(float(info.get("is_success", False)))
                updated = True
                if self.enable_level_switch:
                    self._maybe_adjust_level()

        if updated:
            new_wr_pct = (float(np.mean(self.episode_outcomes)) * 100.0) if len(self.episode_outcomes) > 0 else 0.0
            self._sync_apf_win_rate(new_wr_pct)

        return True

    def _maybe_adjust_level(self) -> None:
        if len(self.episode_outcomes) < self.window_size:
            return

        success_rate = float(np.mean(self.episode_outcomes))

        if success_rate >= self.threshold_advance and self.current_level < self.max_level:
            self.current_level += 1
            self.episode_outcomes.clear()
            self._update_env_levels()
            if self.verbose > 0:
                lvl_name = config.CURRICULUM_LEVELS[self.current_level]["name"]
                print(
                    f"\n🎉 [CURRICULUM UP] Success Rate đạt {success_rate * 100:.1f}% >= {self.threshold_advance * 100:.1f}%!"
                )
                print(f"🚀 TỰ ĐỘNG CHUYỂN SANG LEVEL {self.current_level} ({lvl_name}) cho tất cả các CPU!\n")

        elif success_rate <= self.threshold_retreat and self.current_level > self.min_level:
            self.current_level -= 1
            self.episode_outcomes.clear()
            self._update_env_levels()
            if self.verbose > 0:
                lvl_name = config.CURRICULUM_LEVELS[self.current_level]["name"]
                print(
                    f"\n⚠️ [CURRICULUM DOWN] Success Rate tụt xuống {success_rate * 100:.1f}% <= {self.threshold_retreat * 100:.1f}%!"
                )
                print(f"📉 HẠ BỚT ĐỘ KHÓ VỀ LEVEL {self.current_level} ({lvl_name}) để drone học lại nền tảng!\n")


def make_env(rank: int, seed: int = 0, initial_level: int = config.MIN_CURRICULUM_LEVEL):
    def _init():
        env = DronePPOCurriculumEnv(gui=False, initial_level=initial_level)
        env.set_level(initial_level)
        env.reset(seed=seed + rank)
        return env
    return _init


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện song song PPO cho Drone với Curriculum Learning 3 cấp độ")
    parser.add_argument("--exp-name", type=str, default=None, help="Tên thí nghiệm riêng biệt để cách ly thư mục models, logs và flight_log")
    parser.add_argument("--num-cpu", type=int, default=4, help="Số lượng CPU workers chạy song song (Mặc định: 4)")
    parser.add_argument("--timesteps", type=int, default=3000000, help="Tổng số bước huấn luyện PPO (Mặc định: 3,000,000)")
    parser.add_argument("--save-freq", type=int, default=500000, help="Chu kỳ lưu checkpoint tổng thể (Mặc định: 500,000 bước)")
    parser.add_argument("--resume-model", type=str, default=None, help="Đường dẫn file model .zip để tiếp tục huấn luyện (Resume)")

    parser.add_argument("--lr", type=float, default=1e-4, help="Tốc độ học Learning rate (Mặc định: 1e-4)")
    parser.add_argument("--n-steps", type=int, default=512, help="Số bước lấy mẫu mỗi worker trước khi update (Mặc định: 512)")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size PPO (Mặc định: 256)")
    parser.add_argument("--n-epochs", type=int, default=10, help="Số epochs cập nhật mạng mỗi chu kỳ (Mặc định: 10)")
    parser.add_argument("--gamma", type=float, default=0.99, help="Hệ số chiết khấu phần thưởng tương lai Discount Factor (Mặc định: 0.99)")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="Hệ số GAE Lambda (Mặc định: 0.95)")
    parser.add_argument("--clip-range", type=float, default=0.2, help="Biên cắt tỷ lệ chính sách PPO Clipping (Mặc định: 0.2)")
    parser.add_argument("--ent-coef", type=float, default=0.001, help="Hệ số Entropy khuyến khích khám phá (Mặc định: 0.001)")
    parser.add_argument("--target-kl", type=float, default=0.05, help="Ngưỡng Target KL divergence ngắt sớm (Mặc định: 0.05)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Thiết bị tính toán mạng nơ-ron PPO ('auto', 'cuda', 'cpu', Mặc định: auto)")

    curr_group = parser.add_mutually_exclusive_group()
    curr_group.add_argument("--curriculum", dest="use_curriculum", action="store_true", help="Bật Curriculum Learning 3 cấp độ (Mặc định: BẬT)")
    curr_group.add_argument("--no-curriculum", dest="use_curriculum", action="store_false", help="Tắt hoàn toàn Curriculum Learning, cố định ở Level 3 (hoặc --start-level chỉ định)")
    parser.set_defaults(use_curriculum=True)

    parser.add_argument("--start-level", type=int, default=None, help="Level khởi đầu hoặc level cố định khi tắt curriculum (1 đến 3, Mặc định: 1 khi bật curriculum, 3 khi --no-curriculum)")
    parser.add_argument("--window-size", type=int, default=100, help="Cửa sổ đánh giá số episode gần nhất (Mặc định: 100)")
    parser.add_argument("--threshold-advance", type=float, default=0.8, help="Tỷ lệ thắng tối thiểu để thăng cấp Level (Mặc định: 0.8)")
    parser.add_argument("--threshold-retreat", type=float, default=0.2, help="Tỷ lệ thắng tối thiểu để không bị hạ Level (Mặc định: 0.2)")

    args = parser.parse_args()
    if args.num_cpu < 1:
        parser.error(f"--num-cpu phải >= 1 (nhận được: {args.num_cpu})")

    if args.start_level is not None and not (config.MIN_CURRICULUM_LEVEL <= args.start_level <= config.MAX_CURRICULUM_LEVEL):
        parser.error(
            f"--start-level phải nằm trong khoảng {config.MIN_CURRICULUM_LEVEL} đến {config.MAX_CURRICULUM_LEVEL} (nhận được: {args.start_level})"
        )

    return args


def main():
    args = parse_args()

    buffer_size = args.n_steps * args.num_cpu
    assert buffer_size % args.batch_size == 0, (
        f"Lỗi cấu hình: Buffer size ({buffer_size} = {args.n_steps} n_steps * {args.num_cpu} CPU) "
        f"phải chia hết cho batch-size ({args.batch_size})!"
    )

    target_level = (
        args.start_level
        if args.start_level is not None
        else (config.MIN_CURRICULUM_LEVEL if args.use_curriculum else config.MAX_CURRICULUM_LEVEL)
    )

    if args.exp_name:
        models_dir = os.path.join(current_dir, "models", args.exp_name)
        logs_dir = os.path.join(current_dir, "logs", args.exp_name)
        flight_log_path = os.path.join(logs_dir, f"drone_flight_log_{args.exp_name}.csv")
        monitor_log_path = os.path.join(logs_dir, f"monitor_{args.exp_name}.csv")
        ckpt_prefix = f"drone_ppo_{args.exp_name}_{args.num_cpu}cpu"
        final_filename = f"drone_ppo_{args.exp_name}_final.zip"
        interrupted_filename = f"drone_ppo_{args.exp_name}_interrupted.zip"
    else:
        models_dir = os.path.join(current_dir, "models", "ppo")
        logs_dir = os.path.join(current_dir, "logs", "ppo")
        flight_log_path = os.path.join(logs_dir, "drone_flight_log_ppo.csv")
        monitor_log_path = os.path.join(logs_dir, "monitor_ppo.csv")
        tag = "curriculum" if args.use_curriculum else "nocurr"
        ckpt_prefix = f"drone_ppo_{tag}_{args.num_cpu}cpu"
        final_filename = f"drone_ppo_{tag}_final.zip"
        interrupted_filename = f"drone_ppo_{tag}_interrupted.zip"

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    lvl_name = config.CURRICULUM_LEVELS[target_level]["name"]
    print("=" * 85)
    print("🌵 HUẤN LUYỆN SONG SONG PPO CURRICULUM + ẢNH FPV & TỌA ĐỘ ĐÍCH (GRADUATION)")
    print("=" * 85)
    if args.exp_name:
        print(f"🏷️ Tên thí nghiệm (Exp Name): {args.exp_name} (Thư mục độc lập)")
    gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Không có GPU (Dùng CPU)"
    print(f"💻 Workers CPU: {args.num_cpu} | Buffer size: {buffer_size} mẫu")
    print(f"🚀 Thiết bị tính toán (Device): {args.device} | CUDA khả dụng: {torch.cuda.is_available()} [{gpu_info}]")
    print(f"📦 Batch Size: {args.batch_size} | N_Steps: {args.n_steps} | N_Epochs: {args.n_epochs}")
    print(f"⚙️ LR: {args.lr} | Gamma: {args.gamma} | GAE: {args.gae_lambda} | Clip: {args.clip_range} | Ent: {args.ent_coef}")
    print(f"🎯 Tổng số bước huấn luyện: {args.timesteps:,}")
    if args.use_curriculum:
        print(f"📈 Curriculum Learning: BẬT (Bắt đầu từ Level {target_level} - {lvl_name}, Tự động tăng/giảm theo Win Rate)")
        print(f"   Window={args.window_size} | Advance={args.threshold_advance} | Retreat={args.threshold_retreat}")
    else:
        print(f"🚫 Curriculum Learning: TẮT (Khóa cứng độ khó ở Level {target_level} - {lvl_name})")
    print(f"🛡️ Margin va chạm gai (Collision Margin): {config.COLLISION_MARGIN}m")
    print(f"🎯 Bán kính đích (Goal Threshold): {config.GOAL_THRESHOLD}m | Đích Y: {config.GOAL_Y_RANGE}m")
    print(f"📁 Thư mục lưu Models: {models_dir}")
    print(f"📁 Thư mục lưu Logs TensorBoard: {logs_dir}")
    if args.resume_model:
        print(f"🔄 Tiếp tục huấn luyện từ (Resume): {args.resume_model}")
    print("-" * 85)

    print(f"⏳ Đang khởi tạo {args.num_cpu} tiến trình môi trường MuJoCo...")
    env_fns = [make_env(rank=i, seed=42, initial_level=target_level) for i in range(args.num_cpu)]
    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecMonitor(vec_env, filename=monitor_log_path)
    vec_env.env_method("set_level", target_level)
    print(f"✅ Đã khởi tạo thành công tất cả các CPU workers (Độ khó ban đầu: Level {target_level} - {lvl_name})!")

    callbacks = []
    curriculum_cb = GlobalCurriculumCallback(
        window_size=args.window_size,
        threshold_advance=args.threshold_advance,
        threshold_retreat=args.threshold_retreat,
        min_level=config.MIN_CURRICULUM_LEVEL,
        max_level=config.MAX_CURRICULUM_LEVEL,
        start_level=target_level,
        enable_level_switch=args.use_curriculum,
        verbose=1,
    )
    callbacks.append(curriculum_cb)

    checkpoint_cb = CheckpointCallback(
        save_freq=max(1, args.save_freq // args.num_cpu),
        save_path=models_dir,
        name_prefix=ckpt_prefix
    )
    callbacks.append(checkpoint_cb)

    flight_logger_cb = FlightLoggerCallback(
        log_path=flight_log_path,
        verbose=1
    )
    callbacks.append(flight_logger_cb)
    print(f"📊 Nhật ký bay chi tiết (Excel CSV): {flight_log_path}")

    if args.resume_model and os.path.exists(args.resume_model):
        print(f"📦 Đang nạp trọng số mô hình cũ từ: {args.resume_model}")
        model = PPO.load(
            args.resume_model,
            env=vec_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            target_kl=args.target_kl,
            ent_coef=args.ent_coef,
            device=args.device,
            tensorboard_log=logs_dir
        )
    else:
        model = PPO(
            policy="MultiInputPolicy",
            env=vec_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            target_kl=args.target_kl,
            ent_coef=args.ent_coef,
            device=args.device,
            verbose=1,
            tensorboard_log=logs_dir
        )

    mode_str = f"PPO CURRICULUM (START LEVEL {target_level})" if args.use_curriculum else f"PPO KHÓA CỨNG LEVEL {target_level}"
    print(f"\n🏁 BẮT ĐẦU HUẤN LUYỆN [{mode_str}] (Nhấn Ctrl+C để dừng an toàn bất kỳ lúc nào)...")
    print("=" * 85)

    start_t = time.time()
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks
        )
        final_path = os.path.join(models_dir, final_filename)
        model.save(final_path)
        elapsed = time.time() - start_t
        print("\n" + "=" * 85)
        print(f"🎉 HUẤN LUYỆN HOÀN TẤT THÀNH CÔNG sau {elapsed / 60:.2f} phút!")
        print(f"💾 Model đã được lưu tại: {final_path}")
        print("=" * 85)
    except KeyboardInterrupt:
        print("\n🛑 Phát hiện Ctrl+C! Đang lưu checkpoint khẩn cấp...")
        interrupted_path = os.path.join(models_dir, interrupted_filename)
        model.save(interrupted_path)
        print(f"💾 Đã lưu model an toàn tại: {interrupted_path}")
    finally:
        vec_env.close()
        print("🧹 Đã đóng tất cả các tiến trình con!")


if __name__ == "__main__":
    mp.freeze_support()
    main()
