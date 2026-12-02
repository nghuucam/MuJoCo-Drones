import os
import sys
import time
import argparse
import multiprocessing as mp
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
from stable_baselines3.common.callbacks import CheckpointCallback
import config
from flight_logger_callback import FlightLoggerCallback


def make_env(rank: int, seed: int = 0):
    def _init():
        env = DronePPOCurriculumEnv(gui=False)
        env.reset(seed=seed + rank)
        return env
    return _init


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện song song PPO cho Drone với Cột trụ Gai xương rồng")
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

    args = parser.parse_args()
    if args.num_cpu < 1:
        parser.error(f"--num-cpu phải >= 1 (nhận được: {args.num_cpu})")

    return args


def main():
    args = parse_args()

    buffer_size = args.n_steps * args.num_cpu
    assert buffer_size % args.batch_size == 0, (
        f"Lỗi cấu hình: Buffer size ({buffer_size} = {args.n_steps} n_steps * {args.num_cpu} CPU) "
        f"phải chia hết cho batch-size ({args.batch_size})!"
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
        ckpt_prefix = f"drone_ppo_{args.num_cpu}cpu"
        final_filename = "drone_ppo_final.zip"
        interrupted_filename = "drone_ppo_interrupted.zip"

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    print("=" * 85)
    print("🌵 HUẤN LUYỆN SONG SONG PPO + ẢNH FPV & TỌA ĐỘ ĐÍCH (GRADUATION)")
    print("=" * 85)
    if args.exp_name:
        print(f"🏷️ Tên thí nghiệm (Exp Name): {args.exp_name} (Thư mục độc lập)")
    gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Không có GPU (Dùng CPU)"
    print(f"💻 Workers CPU: {args.num_cpu} | Buffer size: {buffer_size} mẫu")
    print(f"🚀 Thiết bị tính toán (Device): {args.device} | CUDA khả dụng: {torch.cuda.is_available()} [{gpu_info}]")
    print(f"📦 Batch Size: {args.batch_size} | N_Steps: {args.n_steps} | N_Epochs: {args.n_epochs}")
    print(f"⚙️ LR: {args.lr} | Gamma: {args.gamma} | GAE: {args.gae_lambda} | Clip: {args.clip_range} | Ent: {args.ent_coef}")
    print(f"🎯 Tổng số bước huấn luyện: {args.timesteps:,}")
    print(f"🌵 Cấu hình bản đồ: {config.NUM_OBSTACLES} cột xương rồng | Đích Y: {config.GOAL_Y_RANGE}m")
    print(f"🛡️ Margin va chạm gai (Collision Margin): {config.COLLISION_MARGIN}m")
    print(f"🎯 Bán kính đích (Goal Threshold): {config.GOAL_THRESHOLD}m")
    print(f"📁 Thư mục lưu Models: {models_dir}")
    print(f"📁 Thư mục lưu Logs TensorBoard: {logs_dir}")
    if args.resume_model:
        print(f"🔄 Tiếp tục huấn luyện từ (Resume): {args.resume_model}")
    print("-" * 85)

    print(f"⏳ Đang khởi tạo {args.num_cpu} tiến trình môi trường MuJoCo...")
    env_fns = [make_env(rank=i, seed=42) for i in range(args.num_cpu)]
    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecMonitor(vec_env, filename=monitor_log_path)
    print("✅ Đã khởi tạo thành công tất cả các CPU workers!")

    callbacks = []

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

    print("\n🏁 BẮT ĐẦU HUẤN LUYỆN [PPO] (Nhấn Ctrl+C để dừng an toàn bất kỳ lúc nào)...")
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
