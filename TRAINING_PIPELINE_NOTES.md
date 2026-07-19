# MiniMind 训练链路笔记

本文整理自对本仓库训练流程的分析，梳理从 Tokenizer 到 Agentic RL 的完整链路，供后续阅读代码时参考。

## 前置条件：Tokenizer（不是流水线的一环）

[model/tokenizer.json](model/tokenizer.json) 与 [model/tokenizer_config.json](model/tokenizer_config.json) 已经训练好并直接存放在仓库中，**正常训练流程不会重新执行 [trainer/train_tokenizer.py](trainer/train_tokenizer.py)**。

原因：词表与模型权重强绑定。`embed_tokens` 是一个 `[vocab_size, hidden_size]` 矩阵，每一行的位置对应词表里某个 token ID。只要重新训练一次 BPE 分词器，同一个词大概率会被分配到不同的 token ID（哪怕训练语料只是略有变化），导致已有的预训练权重与新词表完全对不上——相当于给字典换了页码顺序，但所有引用页码的地方都没有同步更新。

因此 `train_tokenizer.py` 的定位是**教学参考实现**：展示 BPE 分词器训练的内部细节，而不是每次训练都要重跑的步骤。若确实需要更换/扩充词表，代价是必须放弃现有预训练权重、从零开始整条链路。

## 完整训练链路

```
[Tokenizer 已训练好，直接复用]
      ↓
Pretrain → SFT/LoRA → DPO → PPO/GRPO → Agentic RL
                                  ↘ Distillation（可选）
```

### 1. Pretrain（[trainer/train_pretrain.py](trainer/train_pretrain.py)）

- 目标：在海量无标注文本（`pretrain_t2t_mini.jsonl`）上学习"续写"，获得语言能力和世界知识。
- 数据处理（`PretrainDataset`）：整段文本前后加 `bos`/`eos`，**全文参与 loss 计算**（padding 部分用 `-100` 忽略），没有对话结构、没有 mask。
- 从随机初始化权重开始（`--from_weight none`），学习率是链路中最高的（`5e-4`）。
- Loss = 语言模型 CE loss + MoE 辅助负载均衡 loss（仅 `use_moe=1` 时非零）。

### 2. SFT / LoRA（[trainer/train_full_sft.py](trainer/train_full_sft.py) / [trainer/train_lora.py](trainer/train_lora.py)）

- 目标：教模型"按对话格式说话"，在预训练权重基础上（`--from_weight pretrain`）用对话数据继续训练。
- 与 Pretrain 最本质的区别在于 loss mask（`SFTDataset.generate_labels`）：把对话拼成完整 chat_template 文本后，**只有 assistant 回复部分参与 loss**，user/system 内容及格式符号全部 mask 掉。
- `train_full_sft.py`：全参数微调，学习率极低（`1e-5`，为预训练的 1/50），避免灾难性遗忘。
- `train_lora.py`：冻结主干，只训练插入的低秩矩阵（`model/model_lora.py`），适合领域适配（如默认的医疗数据 `lora_medical.jsonl`），checkpoint 极小且不影响原模型通用能力，可用 `scripts/convert_model.py` 合并回主干。
- 现版本 `toolcall` 能力已混入 `sft_t2t` 主线数据，标准 `full_sft` 后模型即具备基础工具调用能力。

### 3. DPO（[trainer/train_dpo.py](trainer/train_dpo.py)）

- 目标：在 SFT 权重上（`--from_weight full_sft`）用偏好对数据（`chosen` vs `rejected`）做对齐。
- 同时加载策略模型（会更新）和参考模型（权重冻结，`requires_grad_(False)`），Loss 为标准 DPO 公式：
  `-log σ(β · [(logπ_chosen - logπ_rejected) - (logπ_ref_chosen - logπ_ref_rejected)])`，只在回答 token 上计算。
- 不需要显式奖励模型，直接从偏好数据中隐式学习奖励信号。
- 学习率极低（`4e-8`，脚本注释建议 ≤5e-8），DPO 阶段特别容易冲掉 SFT 学到的能力。

### 4. PPO / GRPO（[trainer/train_ppo.py](trainer/train_ppo.py) / [trainer/train_grpo.py](trainer/train_grpo.py)）

在线强化学习：模型自己生成回答（rollout），再依据奖励信号更新自身，而非在静态数据上训练。

- 共同的奖励设计（`calculate_rewards`）：回答长度合理性、`<think>` 思考内容长度与闭合性、n-gram 重复度惩罚，再叠加外部 Reward Model（`internlm2-1_8b-reward`）打分。
- **PPO**：经典 Actor-Critic，额外训练 `ValueHead` 估计 token 级价值，用 GAE 计算 advantage，裁剪目标（`clip_epsilon`）更新策略，同时训练 critic 的 value loss。
- **GRPO**：省去 critic，对同一 prompt 采样 `num_generations` 个回答，用组内奖励均值/标准差归一化得到 advantage，本质是用"组内相对排名"代替价值函数估计，更轻量（DeepSeek-R1 同类思路）。README 中提到还有 CISPO 变体。
- 两者都依赖 [trainer/rollout_engine.py](trainer/rollout_engine.py) 解耦出的生成后端（可切换 `torch` 原生生成或 `sglang`），并对策略更新做 KL 散度约束（相对 `ref_model`）。

### 5. Agentic RL（[trainer/train_agent.py](trainer/train_agent.py)）

链路中最复杂的一环，在 GRPO 框架上扩展到多轮工具调用场景：

- `rollout_single`：模型生成回答 → 解析 `<tool_call>` → 执行工具（`execute_tool`）→ 结果以 `tool` 角色加回对话 → 继续生成，最多循环 `max_turns=3` 轮。
- 奖励函数在长度/思考格式分之外，新增工具调用维度：调用工具数量是否匹配标准答案数量（`tool_gap`）、返回结果是否命中标准答案关键词、是否在轮数耗尽前完成任务。
- 依然采用 GRPO 式分组优势估计，但以整条多轮轨迹作为一个 rollout 单元计算 reward。

### 6. Distillation（可选，[trainer/train_distillation.py](trainer/train_distillation.py)）

- 用更大的 teacher 模型指导 student 模型训练，让小模型逼近大模型的输出分布。
- 核心损失为标准 Hinton 蒸馏公式：`loss = α · CE(student, 真实标签) + (1-α) · T² · KL(student_soft ‖ teacher_soft)`。
- 非必需环节，用于在有限参数量下进一步提升小模型效果上限。

## 小结

- 训练阶段越靠后，学习率越低（Pretrain `5e-4` → SFT `1e-5` → DPO `4e-8`），因为越靠后越是在"精修"已具备能力的模型，过大学习率会破坏前面阶段学到的知识。
- 词表在整条链路开始前就已固定，不属于"每次训练都要跑"的步骤。

## 附录：推理加速——投机采样（Speculative Decoding）

MiniMind 当前的 [`generate()`](model/model_minimind.py:249) 是标准逐 token 自回归解码：每次前向只产出 1 个 token，生成 N 个 token 需要串行跑 N 次前向，是典型的内存带宽瓶颈（算力没跑满，时间花在搬运权重上）。投机采样是一种**无损**的加速方案：

1. **草稿**：用更小更快的 draft 模型一次性自回归生成 k 个候选 token。
2. **验证**：把这 k 个草稿 token 一起喂给大模型（target），一次前向并行算出每个位置的真实分布。
3. **接受/拒绝**：从左到右比较，用基于概率比值的接受准则逐个判断；一旦某位置被拒绝，丢弃其后所有草稿 token，改用大模型该位置的分布重新采样，本轮结束。

关键性质：最终输出分布与直接用大模型采样**完全等价**，不是近似降质方案。加速收益来自大模型一次前向能"顺带"验证多个位置，平均下来每次前向净产出 token 数 > 1。

若要给本仓库加投机采样，可考虑：用更小的 MiniMind checkpoint（如 `minimind2-small` 26M）作为 draft、`minimind2` 104M 作为 target；或用同一模型的浅层 early-exit 做自投机（self-speculative）。

## 附录：如何计算模型参数量

**代码直接数（最准确）：**

```python
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
```

**手动推导公式**（以 [model/model_minimind.py](model/model_minimind.py) 的 Decoder-only 结构为例）：

| 部分 | 公式 |
|---|---|
| Embedding | `vocab_size × hidden_size` |
| 每层 Attention（GQA） | `q_proj + k_proj + v_proj + o_proj`，其中 k/v 的输出维度按 `num_kv_heads × head_dim` 算，比标准 MHA 更小 |
| 每层 FFN（SwiGLU） | `gate_proj + up_proj + down_proj` ≈ `3 × hidden_size × intermediate_size` |
| LayerNorm/RMSNorm | 每个仅 `hidden_size` 个参数，相比前两项可忽略 |
| lm_head | 若与 Embedding **权重共享**（本仓库 `embed_tokens.weight = lm_head.weight`），不重复计算 |

`总参数 ≈ Embedding + num_layers × (Attention_per_layer + FFN_per_layer)`

**用 MiniMind 默认配置验证**（`hidden_size=768, num_layers=8, vocab_size=6400, num_heads=8, num_kv_heads=4, intermediate_size≈2432`）：

- Embedding（共享）：`6400×768 ≈ 491万`
- 单层 Attention：`768×768 + 768×384×2 + 768×768 ≈ 177万`
- 单层 FFN：`3×768×2432 ≈ 560万`
- 8 层合计：`8×(177万+560万) ≈ 5900万`
- **总计 ≈ 6390万 ≈ 64M**，与 README 中 `minimind-3: 64M` 吻合。

**MoE 场景**需区分总参数量与激活参数量：FFN 部分按 `num_experts` 份计算得到总参数量（决定显存/文件大小），但每个 token 只激活 `num_experts_per_tok` 个专家，激活参数量才决定实际计算量。这正是 README 中 `minimind-3-moe: 198M / A64M` 的含义——总参数 198M，每次前向实际激活约 64M。
