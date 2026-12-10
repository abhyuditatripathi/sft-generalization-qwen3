"""
Minimal LoRA SFT script comparing Standard SFT vs. Prompt-Diverse CoT Scaffolding
on GSM8K, inspired by Lin et al. (2025) "Debunk the Myth of SFT Generalization".
"""
import argparse
import random
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

DIVERSE_TEMPLATES = [
    "Solve the following math problem step by step:\n{question}\nReasoning:",
    "Carefully work through this arithmetic question and show your steps:\n{question}\nSolution:",
    "Break down the problem below logically before giving the final number:\n{question}\nStep-by-step:",
    "You are a careful math tutor. Explain how to solve:\n{question}\nExplanation:",
]


def format_example(example: dict, mode: str, seed: int = 42) -> str:
    question = example["question"].strip()
    answer = example["answer"].strip()
    if mode == "standard":
        return f"Question: {question}\nAnswer: {answer}"
    template = random.choice(DIVERSE_TEMPLATES)
    return f"{template.format(question=question)}\n{answer}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["standard", "diverse_cot"], required=True)
    parser.add_argument("--model_name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    random.seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("openai/gsm8k", "main", split=f"train[:{args.max_samples}]")
    dataset = dataset.map(
        lambda ex: tokenizer(
            format_example(ex, args.mode),
            truncation=True,
            max_length=512,
        ),
        remove_columns=dataset.column_names,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=20,
        save_strategy="epoch",
        fp16=False,
        bf16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved {args.mode} LoRA checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
