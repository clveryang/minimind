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
