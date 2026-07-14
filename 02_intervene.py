"""
02_intervene.py — J-space 概念方向干预

在 J-space 中将一个概念替换为另一个概念（如"蜘蛛"→"蚂蚁"），
观察模型输出如何变化。不修改输入 prompt，直接作用于内部推理链路。

用法：先运行 03_fit.py 生成 jacobian_lens.pt，再运行本脚本。

原理：
  1. 在目标层捕获残差 h
  2. 映射到 J-space: h_j = J_l @ h
  3. 在 J-space 中，源概念方向替换为目标概念方向
  4. 伪逆映射回残差: delta = pinv(J_l) @ (alpha * direction_delta)
  5. 通过 hook 注入 h + delta，模型继续运行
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

# ============================================================
# 1. 加载模型和 lens
# ============================================================
print(f"[1/4] 加载模型: {MODEL_PATH}")
hf_model = transformers.AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_PATH)
model = jlens.from_hf(hf_model, tokenizer)
print(f"      模型: {model}")

print(f"[2/4] 加载 lens: {LENS_PATH}")
lens = jlens.JacobianLens.load(LENS_PATH)
print(f"      {lens}")

# ============================================================
# 2. 配置干预参数
# ============================================================
# 目标层：选模型中层（全局工作空间）
TARGET_LAYER = model.n_layers // 2

# 概念的 token id（源概念 → 目标概念）
SOURCE_CONCEPT = "蜘蛛"
TARGET_CONCEPT = "蚂蚁"
ALPHA = 5.0  # 干预强度，越大越明显

print(f"\n[3/4] 干预配置:")
print(f"      目标层: L{TARGET_LAYER}")
print(f"      概念替换: '{SOURCE_CONCEPT}' → '{TARGET_CONCEPT}'")
print(f"      干预强度: α = {ALPHA}")

source_token_id = tokenizer.encode(SOURCE_CONCEPT, add_special_tokens=False)[0]
target_token_id = tokenizer.encode(TARGET_CONCEPT, add_special_tokens=False)[0]
print(f"      token_id: {source_token_id} → {target_token_id}")

# ============================================================
# 3. 准备 prompt
# ============================================================
prompt = "Question: 有8条腿、会织网的动物是什么？\nAnswer:"
print(f"\n      Prompt: {prompt!r}")

# 获取 J_l 矩阵（目标层）
J_l = lens.jacobians[TARGET_LAYER]  # [d_model, d_model]，在 CPU 上
device = hf_model.device if hasattr(hf_model, "device") else next(hf_model.parameters()).device
J_l = J_l.to(device)

# 预计算伪逆（一次性，后面复用）
# J_l 是 1536×1536 但可能不是满秩的（有些方向不可逆）。伪逆 pinv(J_l)给出最小二乘意义下的广义逆
# 即：J_l @ pinv(J_l) @ y ≈ y。它满足"用最小的范数找到 x 使得 J_l @ x = y"
print("      计算 J_l 伪逆...")
J_l_pinv = torch.linalg.pinv(J_l.float()).to(torch.bfloat16)  # 用 fp32 算伪逆再转 bf16

# 概念方向向量：取 unembedding 权重矩阵中对应 token 的行
lm_head_weight = hf_model.lm_head.weight  # [vocab_size, d_model]
# lm_head_weight[token_id] 就是该 token 在最终层输出空间中的方向向量
v_source = lm_head_weight[source_token_id].float().to(device)  # [d_model]
v_target = lm_head_weight[target_token_id].float().to(device)  # [d_model]

# 在 J-space 中需要修改的方向量
direction_delta = ALPHA * (v_target - v_source)  # [d_model]

# 已知：J_l @ delta = direction_delta
# 我们想求 delta（在残差空间变多少），使得它在 J-space 中的效果恰好是 direction_delta。用伪逆求解：
# delta = pinv(J_l) @ direction_delta
# 这是最小范数解——在所有满足方程的 delta 中，选改动最小的那个，避免把残差推到奇怪的方向
delta_residual = (J_l_pinv @ direction_delta.to(torch.bfloat16)).to(torch.bfloat16)

print(f"      delta_residual norm = {delta_residual.norm().item():.4f}")

# ============================================================
# 4. 无干预 forward → 获取基准 logits
# ============================================================
print(f"\n[4/4] 运行干预对比")

# 用 apply 获取基准
_, model_logits_before, _ = lens.apply(
    model, prompt, layers=[TARGET_LAYER], positions=[-1]
)


def _decode_filtered(logits_2d, tok, topk_out, topk_search=20):
    """解码 top-k token，过滤 \ufffd / 空白 / 单字符"""
    result = []
    for t in logits_2d[0].topk(topk_search).indices.tolist():
        word = tok.decode([t])
        if "\ufffd" in word:
            continue
        stripped = word.strip()
        if not stripped or len(stripped) <= 1:
            continue
        result.append(stripped)
        if len(result) >= topk_out:
            break
    while len(result) < topk_out:
        result.append("(无)")
    return result


baseline_top10 = _decode_filtered(model_logits_before, tokenizer, 10)
print(f"      无干预 → 最终输出 Top10: {baseline_top10}")

# ============================================================
# 5. 干预 forward — 在目标层注入修改后的残差
# ============================================================
# 注册 hook：在目标层将残差叠加 intervention delta
hook_applied = False


def intervene_hook(module, inputs, output):
    """Forward hook：在目标层修改残差输出，注入 J-space 概念替换"""
    global hook_applied
    if hook_applied:
        return output  # 只干预第一次（prefill），后续 generate 步骤不做修改
    hook_applied = True

    tensor = output if torch.is_tensor(output) else output[0]  # [1, seq_len, d_model]
    # 只在最后一个 token 位置（即将生成回答的位置）注入修改
    tensor[:, -1, :] = tensor[:, -1, :] + delta_residual.unsqueeze(0).to(tensor.dtype)
    return tensor if torch.is_tensor(output) else (tensor, *output[1:])


# h_14 从 Layer 14 出来、准备进入 Layer 15 的那一刻，PyTorch 调用 intervene_hook(h_14)
# 把 h_14 改成 h_14 + delta，返回修改后的值，Layer 15 收到的就是修改后的残差
handle = model.layers[TARGET_LAYER].register_forward_hook(intervene_hook)

# 重新 forward，正常依次运行一遍
jlens_logits_after, model_logits_after, _ = lens.apply(
    model, prompt, layers=[TARGET_LAYER], positions=[-1]
)

handle.remove()

intervened_top10 = _decode_filtered(model_logits_after, tokenizer, 10)
print(f"      干预后 → 最终输出 Top10: {intervened_top10}")

# ============================================================
# 6. 展示 layer-by-layer 变化
# ============================================================
print(f"\n{'=' * 60}")
print(f"L{TARGET_LAYER} J-space 干预效果：'{SOURCE_CONCEPT}' → '{TARGET_CONCEPT}'")
print(f"{'=' * 60}")

# 干预前后，各层 J-lens 在该位置读出的 top5 对比
layers_to_show = [
    TARGET_LAYER - 2,
    TARGET_LAYER,
    TARGET_LAYER + 2,
    model.n_layers - 2,
]

jlens_before_all, _, _ = lens.apply(
    model, prompt, layers=layers_to_show, positions=[-1]
)
# 注意：这里需要重新跑，但干预 hook 已经移除了
# 用 hook 重新跑一次干预 forward
hook_applied = False
handle = model.layers[TARGET_LAYER].register_forward_hook(intervene_hook)
jlens_after_all, _, _ = lens.apply(
    model, prompt, layers=layers_to_show, positions=[-1]
)
handle.remove()

for layer in layers_to_show:
    before = _decode_filtered(jlens_before_all[layer], tokenizer, 3, topk_search=10)
    after = _decode_filtered(jlens_after_all[layer], tokenizer, 3, topk_search=10)
    print(f"\nL{layer:>2} J-lens Top3:")
    print(f"  干预前: {before}")
    print(f"  干预后: {after}")

# 最终输出
print(f"\n最终层 (L{model.n_layers - 1}) Top10 对比:")
print(f"  干预前: {baseline_top10}")
print(f"  干预后: {intervened_top10}")
