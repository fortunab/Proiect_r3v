"""
Master Experiment Runner: Runs all experiments sequentially with chapter headers.
Unified Framework for Clinically-Oriented Medical AI (Babuc, 2026)

Run:
  PowerShell:  python experiments\run_all_experiments.py
  Bash/WSL:    python experiments/run_all_experiments.py

Options:
  --from N   Start from experiment number N (e.g. --from 3)
  --only N   Run only experiment number N
"""
import sys, io
# Force UTF-8 stdout on Windows (avoids cp1252 crashes from emoji / special chars)
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import subprocess
import sys
import os
import argparse
import time

EXPERIMENTS = [
    (0,  "00_setup_verify.py",         "Environment Setup & Framework Verification"),
    (1,  "01_data_synthetic_vae_gan.py","Dataset Catalogue & VAE-GAN Synthetic Data"),
    (2,  "02_preprocessing_pipeline.py","Preprocessing Pipeline (std_norm, scale_large, sign, spatial)"),
    (3,  "03_biogater_train_eval.py",   "HistoDyn::BioGater Training & 8-Class Confusion Matrix"),
    (4,  "04_medmoe_train_eval.py",     "MedMoE-Histo Training & Binary Confusion Matrix"),
    (5,  "05_ad_zeronas_search_train.py","AD-ZeroNAS Zero-Cost Search & Training"),
    (6,  "06_voidhistmixer_train_eval.py","VoidHistMixer Training & 8-Class Confusion Matrix"),
    (7,  "07_sam2_lora_train_eval.py",  "SAM2.1+LoRA Segmentation Fine-Tuning & Pixel Metrics"),
    (8,  "08_daphne_train_eval.py",     "DAPHne Adversarial Detection Calibration & Confusion Matrix"),
    (9,  "09_vae_gan_augmentation.py",  "VAE-GAN Generative Training & Augmentation Impact"),
    (10, "10_qwen_vlm_train_eval.py",   "Qwen3.5-0.8B-LoRA VLM Training & VQA Evaluation"),
    (11, "11_full_pipeline_e2e.py",     "Full 5-Worker End-to-End Pipeline Orchestration"),
]


def run_experiment(exp_id: int, script: str, title: str, exp_dir: str) -> bool:
    script_path = os.path.join(exp_dir, script)
    print("\n" + "=" * 80)
    print(f"  RUNNING EXPERIMENT {exp_id:02d}: {title}")
    print(f"  Script: {script_path}")
    print("=" * 80)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"  # force UTF-8 for all child processes

    t_start = time.time()
    result = subprocess.run(
        [sys.executable, script_path],
        cwd=os.path.dirname(exp_dir),
        env=env,
    )
    elapsed = time.time() - t_start

    status = "PASSED" if result.returncode == 0 else "FAILED"
    print(f"\n  [{status}] Experiment {exp_id:02d} finished in {elapsed:.1f}s")
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Run all experiments for Unified Medical AI Framework")
    parser.add_argument("--from", dest="from_exp", type=int, default=0,
                        help="Start from experiment number N")
    parser.add_argument("--only", dest="only_exp", type=int, default=None,
                        help="Run only experiment number N")
    args = parser.parse_args()

    exp_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 80)
    print("  UNIFIED MEDICAL AI FRAMEWORK — FULL EXPERIMENT SUITE")
    print("  Drd. Diogen Babuc (2026) — West University of Timisoara")
    print("=" * 80)
    print(f"  Total experiments: {len(EXPERIMENTS)}")
    print()

    experiments_to_run = EXPERIMENTS
    if args.only_exp is not None:
        experiments_to_run = [e for e in EXPERIMENTS if e[0] == args.only_exp]
        if not experiments_to_run:
            print(f"  [ERROR] Experiment {args.only_exp} not found.")
            sys.exit(1)
    else:
        experiments_to_run = [e for e in EXPERIMENTS if e[0] >= args.from_exp]

    results = {}
    for exp_id, script, title in experiments_to_run:
        passed = run_experiment(exp_id, script, title, exp_dir)
        results[exp_id] = ("PASSED" if passed else "FAILED", title)

    print("\n" + "=" * 80)
    print("  EXPERIMENT SUITE SUMMARY")
    print("=" * 80)
    print(f"\n  {'Exp':>4}  {'Status':>8}  Description")
    print("  " + "-" * 72)
    for exp_id, (status, title) in results.items():
        icon = "[OK]" if status == "PASSED" else "[!!]"
        print(f"  {exp_id:>4}  {icon} {status:>6}  {title}")

    total = len(results)
    passed_count = sum(1 for s, _ in results.values() if s == "PASSED")
    print(f"\n  Result: {passed_count}/{total} experiments passed.")
    print("=" * 80)

    sys.exit(0 if passed_count == total else 1)


if __name__ == "__main__":
    main()
