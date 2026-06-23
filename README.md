# 客服 FAQ 自动分类 — 改进版

## 改进思路

### 原始代码主要问题

1. **API Key 硬编码**：密钥直接写在源码中，存在安全风险
2. **无异常处理**：API 调用失败时直接崩溃，导致"偶发报错"
3. **Prompt 设计粗糙**：无 system prompt、无类别定义、无边界规则、无输出格式约束
4. **缺少输入校验**：空问题或异常数据会导致崩溃或无意义调用
5. **无可观测性**：无日志，出问题难以排查

### 改进措施

| 类别 | 改进 | 文件 |
|------|------|------|
| 安全 | API Key 改为 `OPENAI_API_KEY` 环境变量 | `classifier_v2.py` |
| 稳定性 | 指数退避重试（RateLimit / Timeout / Connection / ServerError） | `classifier_v2.py` |
| Prompt | System/User 分离 + 嵌入类别定义 + 边界规则 + 输出约束 | `classifier_v2.py` + `task1_prompt_v2.md` |
| 鲁棒性 | 输入校验 + 返回结果校验 + 模糊匹配兜底 | `classifier_v2.py` |
| 可观测性 | 结构化日志（INFO/WARNING/ERROR） | `classifier_v2.py` |
| 测试 | Mock 模式 + 评估脚本 | `evaluate.py` |

### Prompt 关键改动

1. **System Prompt 嵌入完整类别知识**：将 `categories.md` 的定义、典型问法、边界规则全部写入，模型不再"裸猜"
2. **边界规则明确化**："退款进度查询→退款退货"、"退货+快递→退款退货"、"纯辱骂→其他"
3. **约束"其他"滥用**：明确"不确定时应优先尝试前 5 类"
4. **输出严格约束 + 后处理兜底**：要求纯类别名称，同时后处理做模糊匹配

---

## 文件说明

```
├── task1_classifier.py      # 原始版本 (v1)
├── classifier_v2.py         # 改进版本 (v2)
├── task1_prompt.md          # 原始 prompt 文档
├── task1_prompt_v2.md       # 改进版 prompt 文档
├── task1_categories.md      # 分类标签定义
├── task1_test_samples.json  # 测试样本（30条已标注）
├── evaluate.py              # 评估脚本（对比 v1 vs v2）
├── evaluation_result.json   # 评估结果（运行后生成）
└── README.md                # 本文件
```

---

## 如何运行

### 1. 安装依赖

```bash
pip install openai
```

### 2. Mock 模式评估（无需 API Key）

```bash
python evaluate.py
```

### 3. 真实 API 评估

```bash
export OPENAI_API_KEY="sk-your-key-here"
python evaluate.py --real
```

### 4. 批量分类（改进版）

Mock 模式：
```bash
export CLASSIFIER_MOCK=1
python classifier_v2.py input.json output.json
```

真实模式：
```bash
export OPENAI_API_KEY="sk-your-key-here"
python classifier_v2.py input.json output.json
```

### 5. 环境变量说明

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `OPENAI_API_KEY` | OpenAI API 密钥 | （空） |
| `CLASSIFIER_MODEL` | 模型名称 | `gpt-4o-mini` |
| `CLASSIFIER_MOCK` | 设为 `1` 启用 mock 模式 | `0` |
| `CLASSIFIER_MAX_RETRIES` | 最大重试次数 | `3` |
| `CLASSIFIER_TIMEOUT` | 单次请求超时（秒） | `30` |

---

## AI 工具使用情况

| 工具 | 用途 |
|------|------|
| Claude Code (DeepSeek V4 Pro) | 代码审查、prompt 重构、评估脚本编写、README 撰写 |
| OpenAI API (gpt-4o-mini) | 真实分类推理（通过 `classifier_v2.py` 调用） |

本项目的所有代码改进和文档均由 AI 辅助完成，人工负责最终审核和决策。
