"""
03_fit.py — 正式训练版：从 corpus.txt 读取中文语料，训练全部 27 层 J-lens

语料文件：corpus.txt（每行一条 prompt，UTF-8 编码，共 100 条）
运行时间：100 条 prompt × 27 层 ≈ 30-60 分钟（RTX 3060 6GB）
"""

import os
import jlens
import torch
import transformers

# ============================================================
# 配置
# ============================================================
MODEL_PATH = r"D:\python_code\jacobian-lens\model\Qwen2-1.5B-Instruct"
CORPUS_FILE = "corpus.txt"  # 25个领域，每个领域4个语句
DIM_BATCH = 4
MAX_SEQ_LEN = 128  # 每个prompt最大长度
CHECKPOINT_PATH = "fit_ckpt.pt"
LENS_PATH = "jacobian_lens.pt"

# 删除旧检查点
if os.path.exists(CHECKPOINT_PATH):
    os.remove(CHECKPOINT_PATH)

jlens.configure_logging()

# ============================================================
# 1. 加载模型
# ============================================================
print(f"[1/3] 加载模型: {MODEL_PATH}")
hf_model = transformers.AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_PATH)
model = jlens.from_hf(hf_model, tokenizer)
print(f"      模型: {model}")

# ============================================================
# 2. 读取语料（每行一个 prompt）
# ============================================================
print(f"[2/3] 从 {CORPUS_FILE} 读取语料")

with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    prompts = [line.strip() for line in f if line.strip()]

avg_chars = sum(len(p) for p in prompts) // len(prompts)
print(f"      共 {len(prompts)} 条 prompt，平均 {avg_chars} 字符")

# ============================================================
# 3. 拟合 lens（全部 27 层）
# ============================================================
print(f"[3/3] 拟合 lens (全部 {model.n_layers - 1} 层, dim_batch={DIM_BATCH})")
lens = jlens.fit(
    model,
    prompts,
    dim_batch=DIM_BATCH,
    max_seq_len=MAX_SEQ_LEN,
    checkpoint_path=CHECKPOINT_PATH,
)

print(f"完成！保存到 {LENS_PATH}")
lens.save(LENS_PATH)
print(f"Lens: {lens}")
