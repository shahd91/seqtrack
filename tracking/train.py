import os
import argparse
import torch
import sys
import time

def parse_args():
    """
    Parse command-line arguments for training configuration.
    """
    parser = argparse.ArgumentParser(description='SeqTrack Training Script')
    parser.add_argument('--script', type=str, required=True, help='Training script name')
    parser.add_argument('--config', type=str, default='baseline', help='YAML configuration file name')
    parser.add_argument('--save_dir', type=str, required=True, help='Root directory to save checkpoints, logs, etc.')
    parser.add_argument('--mode', type=str, choices=["single", "multiple"], default="single",
                        help="Train on single GPU or multiple GPUs")
    parser.add_argument('--nproc_per_node', type=int, help="Number of GPUs per node (for multi-GPU mode)")
    parser.add_argument('--use_lmdb', type=int, choices=[0, 1], default=0, help="Use LMDB dataset format")
    parser.add_argument('--resume', type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument('--save_freq', type=int, default=1000, help="Save checkpoint every N samples")

    return parser.parse_args()


def check_gpu():
    """
    Check GPU availability and print GPU details.
    """
    print("=" * 50)
    print("GPU Check:")
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"✅ CUDA available: True")
        print(f"GPU device count: {device_count}")
        for i in range(device_count):
            print(f"GPU {i} name: {torch.cuda.get_device_name(i)}")
        print(f"Current device index: {torch.cuda.current_device()}")
    else:
        print("❌ CUDA available: False — training will run on CPU.")
        print("Tip: Check your CUDA installation or NVIDIA driver.")
    print("=" * 50 + "\n")


def run_training(args):
    """
    Launch training using single or multi-GPU mode.
    """
    # Enable cuDNN autotuning for faster performance
    torch.backends.cudnn.benchmark = True

    # Create save directory if it doesn't exist
    os.makedirs(args.save_dir, exist_ok=True)

    # Add environment optimizations
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["OMP_NUM_THREADS"] = "4"

    if args.mode == "single":
        # Single GPU training
        train_cmd = (
            f"python lib/train/run_training.py "
            f"--script {args.script} "
            f"--config {args.config} "
            f"--save_dir {args.save_dir} "
            f"--use_lmdb {args.use_lmdb}"
        )

    elif args.mode == "multiple":
        # Multi-GPU (you only have one, but kept for future use)
        if not args.nproc_per_node:
            args.nproc_per_node = torch.cuda.device_count()
        train_cmd = (
            f"torchrun --nproc_per_node={args.nproc_per_node} "
            f"lib/train/run_training.py "
            f"--script {args.script} "
            f"--config {args.config} "
            f"--save_dir {args.save_dir} "
            f"--use_lmdb {args.use_lmdb}"
        )
    else:
        raise ValueError("mode should be 'single' or 'multiple'.")

    print(f"\n🚀 Running training command:\n{train_cmd}\n")
    # os.system(train_cmd)
    print("⚙️ (Test Mode) Would run command:")
    print(train_cmd)
    print("✅ Script logic works — training not started.")


def save_checkpoint_every_1000(model, optimizer, epoch, step, save_dir):
    """
    Save checkpoint every 1000 samples.
    """
    if (step + 1) % 1000 == 0:
        ckpt_path = os.path.join(save_dir, f"checkpoint_epoch{epoch}_step{step+1}.pth")
        torch.save({
            "epoch": epoch,
            "step": step + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }, ckpt_path)
        print(f"✅ Saved checkpoint: {ckpt_path}")


def load_last_checkpoint(model, optimizer, resume_path):
    """
    Resume training from last checkpoint.
    """
    if resume_path and os.path.exists(resume_path):
        checkpoint = torch.load(resume_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"✅ Resumed from checkpoint: {resume_path}")
        return checkpoint["epoch"], checkpoint["step"]
    return 0, 0


def main():
    args = parse_args()
    check_gpu()
    run_training(args)


if __name__ == "__main__":
    main()
