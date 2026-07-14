"""
01_apply.py — 应用 J-lens 读取模型的隐性思考

加载训练好的 lens，输入一个问题，可视化各层中间激活里
"正在思考但还没输出"的词汇概率排名。

用法：先运行 03_fit.py 生成 jacobian_lens.pt，再运行本脚本。
"""

import jlens
import sys
import torch
import transformers

# Windows 终端 GBK 编码兼容
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODEL_PATH = r"D:\python_code\jacobian-lens\model\Qwen2-1.5B-Instruct"
LENS_PATH = "jacobian_lens.pt"

jlens.configure_logging()

# 1. 加载模型
print(f"[1/3] 加载模型: {MODEL_PATH}")
hf_model = transformers.AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_PATH)
model = jlens.from_hf(hf_model, tokenizer)
print(f"      模型: {model}")

# 2. 加载训练好的 lens
print(f"[2/3] 加载 lens: {LENS_PATH}")
lens = jlens.JacobianLens.load(LENS_PATH)
print(f"      {lens}")

# 3. 应用 J-lens 读取隐性思考
print("[3/3] 应用 J-lens")
prompt = "Question: 有8条腿、会织网的动物是什么？\nAnswer:"
print(f"      Prompt: {prompt!r}")

# 选取几个代表性层观察：浅层、中层、中深层、近末层
layers = [
    model.n_layers // 4,
    model.n_layers // 2,
    model.n_layers * 3 // 4,
    model.n_layers - 2,
]
print(f"      观察层: {layers}")

# 读取最后一个 token 位置的内部状态
jlens_logits, model_logits, _ = lens.apply(
    model, prompt, layers=layers, positions=[-1]
)

"""
对比：不用 Jacobian 的 vanilla logit-lens
模型本身做的事：残差从 Layer 0 流到 Layer 27 → 进 final norm → 进 unembedding → 出 logits。

logit-lens 做的事：跳过中间层，直接把 Layer 7（或 14）的残差扔进 unembedding decode。
相当于问："如果不让模型继续思考，现在能蹦出什么词？"

但中间层残差和最终层残差不在同一个"基"里——残差流在每一层都在变换，直接 decode 浅层残差必然是噪音。J-lens 就是
用 J_l 修正这个基不匹配问题，所以能在浅层就读出有意义的内容

旨在体现 J-lens 对 logit-lens 的优越性
"""
logit_lens, _, _ = lens.apply(
    model, prompt, layers=layers, positions=[-1], use_jacobian=False
)


def top5_words(logits, tok):
    """解码 top5 token id，过滤无意义 token（\ufffd / 控制字符 / 单字符）"""
    result = []
    top_ids = logits.topk(15).indices.tolist()
    for t in top_ids:
        word = tok.decode([t])
        if "\ufffd" in word:
            continue
        stripped = word.strip()
        if not stripped or len(stripped) <= 1:
            continue
        result.append(stripped)
        if len(result) >= 5:
            break
    while len(result) < 5:
        result.append("(无)")
    return result


print("\n" + "=" * 60)
print("各层隐性思考 Top5（最后一个 token 位置）")
print("=" * 60)
for layer in layers:
    print(f"\nLayer {layer:>2}:")
    print(f"  J-lens:    {top5_words(jlens_logits[layer][0], tokenizer)}")
    print(f"  logit-lens:{top5_words(logit_lens[layer][0], tokenizer)}")

print(f"\n模型最终输出 Top5: {top5_words(model_logits[0], tokenizer)}")
