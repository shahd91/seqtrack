#!/usr/bin/env python3
"""
Script to run SeqTrack training in two phases:
Phase 1: Train from scratch for 10 epochs
Phase 2: Resume from epoch 3 and continue to epoch 10
"""

import os
import subprocess
import yaml

def update_config_for_phase(config_path, phase):
    """Update config file for the specified phase"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if phase == 1:
        config['TRAIN']['RESUME_EPOCH'] = None
        print("Phase 1: Training from scratch")
    elif phase == 2:
        config['TRAIN']['RESUME_EPOCH'] = 3
        print("Phase 2: Resuming from epoch 3")

    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

def run_training_phase(script_name, config_name, save_dir, phase):
    """Run a single training phase"""
    print(f"\n{'='*50}")
    print(f"Starting Phase {phase}")
    print(f"{'='*50}")

    # Update config for the phase
    config_path = f"experiments/{script_name}/{config_name}.yaml"
    update_config_for_phase(config_path, phase)

    # Run training
    cmd = [
        "python", "tracking/train.py",
        "--script", script_name,
        "--config", config_name,
        "--save_dir", save_dir,
        "--mode", "multiple"  # Use multiple GPUs
    ]

    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=os.getcwd())

    if result.returncode != 0:
        print(f"Phase {phase} failed with return code {result.returncode}")
        return False

    print(f"Phase {phase} completed successfully")
    return True

def main():
    script_name = "seqtrack"
    config_name = "seqtrack_b256"
    save_dir = "."

    # Phase 1: Train from scratch
    if not run_training_phase(script_name, config_name, save_dir, phase=1):
        return

    # Phase 2: Resume from epoch 3
    if not run_training_phase(script_name, config_name, save_dir, phase=2):
        return

    print("\n" + "="*50)
    print("All training phases completed successfully!")
    print("Checkpoints saved locally and uploaded to Hugging Face")
    print("="*50)

if __name__ == "__main__":
    main()