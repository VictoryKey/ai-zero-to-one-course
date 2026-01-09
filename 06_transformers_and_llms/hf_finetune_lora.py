"""LoRA微调脚手架（教学版）
说明：
- 该脚手架用于展示“如何组织微调工程”，不保证在所有机器上默认跑通（需要GPU更顺畅）
- 建议：先CPU跑通 06_transformers_and_llms/hf_text_generation.py，再迁移到GPU环境执行本脚本

运行（示例）：
    python 06_transformers_and_llms/hf_finetune_lora.py

依赖：transformers, datasets, peft, accelerate
"""
from __future__ import annotations

def main():
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
    from peft import LoraConfig, get_peft_model

    model_name = "gpt2"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.pad_token = tok.eos_token

    # 极小教学数据（真实微调请换成你自己的指令数据集）
    data = [
        {"instruction": "What is overfitting?", "response": "Overfitting is when a model memorizes training data and fails to generalize."},
        {"instruction": "Explain ROC-AUC.", "response": "ROC-AUC measures how well a classifier ranks positives above negatives across thresholds."},
    ]
    ds = Dataset.from_list(data)

    def format_example(ex):
        text = f"Instruction: {ex['instruction']}\nResponse: {ex['response']}\n"
        return {"text": text}

    ds = ds.map(format_example)

    def tokenize(ex):
        out = tok(ex["text"], truncation=True, max_length=256)
        out["labels"] = out["input_ids"].copy()
        return out

    ds = ds.map(tokenize, remove_columns=ds.column_names)

    model = AutoModelForCausalLM.from_pretrained(model_name)

    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["c_attn"],  # GPT2常见注入点（教学示例）
    )
    model = get_peft_model(model, lora)

    args = TrainingArguments(
        output_dir="outputs/lora_demo",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        logging_steps=1,
        save_steps=10,
        fp16=False,
        report_to=[],
    )

    trainer = Trainer(model=model, args=args, train_dataset=ds)
    trainer.train()
    trainer.save_model("outputs/lora_demo")

    print("saved to outputs/lora_demo")


if __name__ == "__main__":
    main()
