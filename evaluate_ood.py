"""
Evaluate OOD prompt-template generalization on held-out GSM8K test examples.
"""
import argparse
import re
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

UNSEEN_OOD_TEMPLATE = (
    "Read the scenario carefully, reason through every calculation, "
    "and end with '#### <number>':\n{question}\n"
)


def extract_final_number(text: str) -> str | None:
    match = re.search(r"####\s*(-?\d+(?:,\d+)*(?:\.\d+)?)", text)
    if match:
        return match.group(1).replace(",", "")
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    return numbers[-1] if numbers else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--num_samples", type=int, default=100)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base, args.model_path)
    model.eval()

    test_ds = load_dataset("openai/gsm8k", "main", split=f"test[:{args.num_samples}]")
    correct = 0
    for ex in test_ds:
        prompt = UNSEEN_OOD_TEMPLATE.format(question=ex["question"].strip())
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        pred_text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        pred_num = extract_final_number(pred_text)
        gold_num = extract_final_number(ex["answer"])
        if pred_num is not None and pred_num == gold_num:
            correct += 1

    acc = correct / len(test_ds) * 100
    print(f"OOD Accuracy ({args.model_path}): {correct}/{len(test_ds)} ({acc:.2f}%)")


if __name__ == "__main__":
    main()
