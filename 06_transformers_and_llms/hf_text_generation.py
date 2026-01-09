"""Hugging Face 文本生成示例（需要安装 transformers 并联网下载模型）
运行：
    python 06_transformers_and_llms/hf_text_generation.py
"""
from __future__ import annotations

def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM

    model_name = "gpt2"  # 教学演示：小模型
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    prompt = "Explain gradient descent in simple terms:\n"
    inputs = tok(prompt, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=80, temperature=0.8, do_sample=True)
    print(tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
