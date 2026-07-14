### 二、基础示例：读取模型的隐性思考

这是官方 README 提供的最小可运行逻辑，作用是输入一段提示词，输出模型每一层中间激活里「正在思考但还没输出」的词汇概率排名。

```python
import torch
import transformers
import jlens

# 1. 加载开源大模型（HuggingFace格式，可替换为任意开源模型）
# 入门推荐先用小模型测试，例如 Qwen2-1.5B、Llama-3-8B 等
model_name = "Qwen/Qwen2-1.5B-Instruct"
hf_model = transformers.AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)

# 2. 包装为 jlens 兼容的模型对象
model = jlens.from_hf(hf_model, tokenizer)

# 3. 加载预训练 J-lens 透镜
# 官方暂未发布开源模型的预训练透镜，需先自行训练（训练代码见下文）
# lens = jlens.JacobianLens.from_pretrained("./my-jlens", filename="lens.pt")

# 4. 应用 J-lens，读取指定位置的内部激活
prompt = "Question: 有8条腿、会织网的动物是什么？\nAnswer:"
lens_logits, model_logits, _ = lens.apply(
    model,
    prompt,
    positions=[-1],  # 分析最后一个 token 位置的内部状态
)

# 5. 输出每一层激活中概率最高的 Top5 词汇
print("=== 各层隐性思考词汇（Top5） ===")
for layer_idx, logits in sorted(lens_logits.items()):
    top_token_ids = torch.topk(logits[0], k=5).indices
    top_words = [tokenizer.decode(tok) for tok in top_token_ids]
    print(f"第 {layer_idx} 层: {top_words}")
```

#### 预期效果

输入问题后，模型最终输出答案前，中间层的 J-lens 会先读出「蜘蛛」这个概念 —— 它既不在输入文本里，也还没到输出步骤，是模型内部推理的中间结论 。

------

### 三、进阶示例：定向干预模型内部概念

J-lens 不仅能读取内部状态，还可以通过修改 J-space 中的概念方向，主动改变模型的输出结果。以下是概念替换的核心实现逻辑：

```python
import torch

def intervene_concept(
    lens,
    model,
    prompt: str,
    source_concept: str,
    target_concept: str,
    target_layer: int
):
    """
    将模型内部推理中的源概念替换为目标概念，返回干预后的生成结果
    """
    # 1. 获取两个概念在 J-space 中的方向向量
    source_dir = lens.get_concept_direction(source_concept)
    target_dir = lens.get_concept_direction(target_concept)

    # 2. 前向传播到目标层，获取原始激活向量
    _, activations = model.forward_get_activations(prompt, target_layer=target_layer)
    h = activations[target_layer]

    # 3. 计算原始激活在两个概念方向上的投影强度
    source_proj = h @ source_dir / (source_dir @ source_dir)
    target_proj = h @ target_dir / (target_dir @ target_dir)

    # 4. 交换两个概念的投影强度，构造修改后的激活
    delta = (target_proj - source_proj) * source_dir + (source_proj - target_proj) * target_dir
    patched_h = h + delta

    # 5. 将修改后的激活送回模型，继续后续生成
    output = model.forward_from_layer(
        patched_h,
        start_layer=target_layer,
        max_new_tokens=32
    )
    return output

# 调用示例：把推理中的「蜘蛛」换成「蚂蚁」，观察答案变化
result = intervene_concept(
    lens=lens,
    model=model,
    prompt="Question: 有8条腿、会织网的动物是什么？\nAnswer:",
    source_concept="蜘蛛",
    target_concept="蚂蚁",
    target_layer=12  # 通常选择模型中间层，对应全局工作空间所在位置
)

print(f"干预后输出: {result}")
```

#### 预期效果

原始模型会输出「蜘蛛，有 8 条腿」；将 J-space 中的「蜘蛛」替换为「蚂蚁」后，模型输出会变为「蚂蚁，有 6 条腿」—— 整个过程不修改输入提示词，直接作用于模型内部推理链路 。

------

### 四、训练自己的 J-lens 透镜

如果没有预训练透镜，可以用以下代码在自定义语料上完成训练：

```python
from jlens import fit_jacobian_lens

# 训练语料：建议覆盖多领域通用文本，数量至少上千条效果更佳
corpus = [
    "法国的首都是巴黎。",
    "水在标准大气压下的沸点是100摄氏度。",
    "Python是一种解释型编程语言。",
    # ... 补充更多语料
]

# 训练模型所有层的雅可比透镜
lens = fit_jacobian_lens(
    model=model,
    corpus=corpus,
    batch_size=4,
    layers=range(model.num_layers)
)

# 保存透镜权重，后续可直接加载使用
lens.save_pretrained("./my-jlens")
```