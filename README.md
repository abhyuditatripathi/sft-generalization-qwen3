# SFT Generalization: Standard SFT vs. Prompt-Diverse CoT Scaffolding (Qwen3-LoRA)

A compact, reproducible proof-of-work experiment inspired by **"Debunk the Myth of SFT Generalization"** (Lin, Sang, Wang, & Zhang, 2025, [arXiv:2510.00237](https://arxiv.org/abs/2510.00237)).

## Motivation
Supervised Fine-Tuning (SFT) is often assumed to memorize training distributions and generalize poorly out-of-distribution (OOD) compared to Reinforcement Learning (RL). Lin et al. (2025) demonstrate that **data-centric curation, prompt diversity, and Chain-of-Thought (CoT) scaffolding** significantly improve SFT's OOD generalization.

This repository provides a minimal, reproducible LoRA experiment on **Qwen3** comparing:
1. **Standard SFT:** Fixed single-template instruction + direct answer formatting on GSM8K.
2. **Prompt-Diverse CoT SFT:** Randomized prompt templates + step-by-step CoT scaffolding on the same training budget.

## Setup
```bash
pip install -r requirements.txt
```

## Usage

### 1. Train Standard SFT Baseline
```bash
python train_sft.py --mode standard --model_name Qwen/Qwen3-0.6B --max_samples 500 --output_dir ./outputs/standard_sft
```

### 2. Train Prompt-Diverse CoT SFT
```bash
python train_sft.py --mode diverse_cot --model_name Qwen/Qwen3-0.6B --max_samples 500 --output_dir ./outputs/diverse_cot_sft
```

### 3. Evaluate OOD Generalization
Evaluates both checkpoints on held-out GSM8K test examples wrapped in unseen instruction templates:
```bash
python evaluate_ood.py --model_path ./outputs/standard_sft --base_model Qwen/Qwen3-0.6B --num_samples 100
python evaluate_ood.py --model_path ./outputs/diverse_cot_sft --base_model Qwen/Qwen3-0.6B --num_samples 100
```

## Author
Abhyudita Tripathi — B.Tech Chemical Engineering, IIT Kharagpur (2025–2029) | [GitHub](https://github.com/ART001-coder)
