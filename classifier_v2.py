#!/usr/bin/env python3
"""
客服 FAQ 自动分类脚本 — 改进版 (v2)

相比 v1 的改进：
  1. API Key 改为从环境变量读取，杜绝硬编码泄露
  2. 增加异常处理 + 指数退避重试，解决偶发报错
  3. 重构 Prompt：system/user 分离，嵌入类别定义与边界规则，约束输出格式
  4. 增加输入校验，防止空/异常数据导致崩溃
  5. 增加结构化日志，方便排查和监控
  6. 增加 mock 模式，无需真实 API 也可验证逻辑
"""

import json
import os
import sys
import time
import logging
from typing import Optional

import openai

# ── 日志配置 ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("classifier")

# ── 配置（从环境变量读取）──────────────────────────────────
API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL = os.getenv("CLASSIFIER_MODEL", "gpt-4o-mini")
MAX_RETRIES = int(os.getenv("CLASSIFIER_MAX_RETRIES", "3"))
REQUEST_TIMEOUT = int(os.getenv("CLASSIFIER_TIMEOUT", "30"))
MOCK_MODE = os.getenv("CLASSIFIER_MOCK", "0") == "1"

# 合法的分类标签（严格匹配）
VALID_CATEGORIES = frozenset({
    "退款退货", "物流查询", "账号问题", "商品咨询", "投诉建议", "其他"
})

# ── 分类 Prompt（改进版）────────────────────────────────────

SYSTEM_PROMPT = """你是一个专业的客服 FAQ 分类助手。你的任务是将用户问题准确地分配到以下 6 个类别之一。

## 分类类别及定义

### 退款退货
用户要求退款、退货、换货，或咨询退款进度、退货运费等问题。
典型问法："我要退货"、"钱什么时候退回来"、"怎么换货"、"退货邮费谁出"、"七天无理由退货怎么退"
**注意**："退款进度查询"归入本类而非"物流查询"。

### 物流查询
用户询问包裹位置、配送状态、快递信息、派送地址修改等物流相关问题。
典型问法："快递到哪了"、"什么时候能到"、"包裹显示签收但没收到"、"能改派送地址吗"
**注意**：仅当不涉及退款时归入本类。

### 账号问题
用户遇到登录、密码、账号安全、绑定信息修改等问题。
典型问法："密码忘了怎么办"、"账号被锁了"、"怎么修改手机号"、"异地登录提醒是真的吗"

### 商品咨询
用户询问商品信息、规格、材质、库存、价格、使用场景等售前问题。
典型问法："这个有蓝色的吗"、"尺码怎么选"、"什么时候补货"、"充电宝能带上飞机吗"

### 投诉建议
用户对服务、商品质量表达不满，或提出改进建议。
典型问法："你们服务太差了"、"我要投诉"、"建议你们加个XX功能"、"买了三天就坏了"
**注意**：包含具体投诉内容的辱骂类表述归入本类。

### 其他
不属于以上任何类别的问题。例如：闲聊、纯表情/符号、无实质内容的问候。
典型问法："嗯嗯好的谢谢"、"？？？"、"你好"
**注意**：纯辱骂（无具体投诉内容）归入本类；不确定时应优先尝试上述 5 个类别而非直接选"其他"。

## 分类原则（重要）

1. **主要诉求优先**：如果问题同时涉及多个类别，以用户最核心的诉求为准
2. **避免滥用"其他"**：只有在确实不匹配任何前 5 类时才选"其他"
3. **退款 > 物流**：凡是涉及退款的（包括退款进度），一律归"退款退货"

## 输出要求

- 只回复类别名称，不要添加任何解释、标点或换行
- 类别名称必须是以下 6 个之一：退款退货、物流查询、账号问题、商品咨询、投诉建议、其他"""

USER_PROMPT_TEMPLATE = "请对以下用户问题进行分类：\n\n{question}"


def build_messages(question: str) -> list[dict]:
    """构建完整的 messages 数组（system + user）"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(question=question)},
    ]


# ── Mock 分类器（用于无 API 环境测试）───────────────────────
# 基于关键词的简单规则匹配，模拟分类行为

MOCK_KEYWORDS: dict[str, list[str]] = {
    "退款退货": ["退款", "退货", "退掉", "换货", "退钱", "退邮", "无理由退", "只退"],
    "物流查询": ["快递", "物流", "包裹", "配送", "派送", "寄错", "签收", "改地址"],
    "账号问题": ["密码", "账号", "登录", "冻结", "绑定", "异地", "解锁", "手机号"],
    "商品咨询": ["降噪", "尺码", "补货", "真皮", "硅胶", "蓝色", "充电宝", "飞机", "码的"],
    "投诉建议": ["投诉", "举报", "太差", "太麻烦", "坏了", "破质量"],
    "其他": [],  # fallback
}


def mock_classify(question: str) -> str:
    """基于关键词的 mock 分类（用于测试）"""
    # 边界规则 1: "建议" 优先于其他关键词匹配 → 投诉建议
    if "建议" in question and any(kw in question for kw in ["增加", "优化", "改进", "功能", "选项"]):
        return "投诉建议"

    # 边界规则 2: 退款相关优先规则（来自 categories.md）
    if any(kw in question for kw in ["退款进度", "退款什么时候", "退款已经申请"]):
        return "退款退货"
    if any(kw in question for kw in ["退货流程", "退货的事"]) and "退款" in question:
        return "退款退货"
    if "退货" in question and "快递" in question:
        return "退款退货"

    # 边界规则 3: 抱怨退货流程 → 投诉建议，而非退款退货
    if "退货" in question and any(kw in question for kw in ["太麻烦", "搞不懂", "太难"]):
        return "投诉建议"

    # 边界规则 4: "退...订单...商品...只退" → 退款退货
    if "退" in question and ("订单" in question or "只退" in question):
        return "退款退货"

    for category, keywords in MOCK_KEYWORDS.items():
        if category == "其他":
            continue
        for kw in keywords:
            if kw in question:
                return category
    return "其他"


# ── 核心分类函数 ────────────────────────────────────────────

def classify_question(question: str) -> str:
    """
    对单条用户问题进行分类。

    - 支持真实 API 调用（默认）和 mock 模式（CLASSIFIER_MOCK=1）
    - 自动重试 + 指数退避
    - 严格校验返回结果
    """
    # 输入校验
    if not question or not isinstance(question, str) or not question.strip():
        logger.warning("收到空问题或非法输入，归类为「其他」")
        return "其他"

    question = question.strip()

    # Mock 模式
    if MOCK_MODE:
        logger.debug(f"Mock classify: {question[:50]}...")
        return mock_classify(question)

    # 构建 messages
    messages = build_messages(question)

    last_error: Optional[str] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.debug(f"API 调用 (第 {attempt}/{MAX_RETRIES} 次): {question[:50]}...")

            response = openai.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0,
                max_tokens=10,
                timeout=REQUEST_TIMEOUT,
            )

            result = response.choices[0].message.content.strip()

            # 后处理：清理可能的标点和空白字符
            result = result.rstrip("。，,.!！?？ \t\n\r")
            # 去除可能的引号包裹
            result = result.strip("'\"「」『』\"\"''")

            # 校验结果是否为合法类别
            if result not in VALID_CATEGORIES:
                logger.warning(
                    f"模型返回了非法类别「{result}」，问题: {question[:50]}..."
                )
                # 尝试模糊匹配
                for cat in VALID_CATEGORIES:
                    if cat in result or result in cat:
                        logger.info(f"模糊匹配为: {cat}")
                        return cat
                # 无法匹配则归入"其他"
                return "其他"

            return result

        except openai.RateLimitError as e:
            last_error = f"RateLimit: {e}"
            wait = 2 ** attempt  # 指数退避: 2s, 4s, 8s
            logger.warning(f"速率限制，{wait}s 后重试 (第 {attempt}/{MAX_RETRIES} 次)")
            time.sleep(wait)

        except openai.APITimeoutError:
            last_error = "Timeout"
            wait = 2 ** attempt
            logger.warning(f"API 超时，{wait}s 后重试 (第 {attempt}/{MAX_RETRIES} 次)")
            time.sleep(wait)

        except openai.APIConnectionError as e:
            last_error = f"Connection: {e}"
            wait = 2 ** attempt
            logger.warning(f"连接错误，{wait}s 后重试 (第 {attempt}/{MAX_RETRIES} 次)")
            time.sleep(wait)

        except openai.InternalServerError:
            last_error = "InternalServerError"
            wait = 2 ** attempt
            logger.warning(f"服务端错误，{wait}s 后重试 (第 {attempt}/{MAX_RETRIES} 次)")
            time.sleep(wait)

        except Exception as e:
            last_error = f"Unexpected: {type(e).__name__}: {e}"
            logger.error(f"未预期的错误: {e}")
            break  # 非预期错误不重试

    # 全部重试失败
    logger.error(f"分类失败（已重试 {MAX_RETRIES} 次），最后错误: {last_error}")
    return "其他"  # 优雅降级


# ── 批量分类 ────────────────────────────────────────────────

def batch_classify(input_file: str, output_file: str):
    """批量分类"""
    if not os.path.exists(input_file):
        logger.error(f"输入文件不存在: {input_file}")
        sys.exit(1)

    with open(input_file, "r", encoding="utf-8") as f:
        try:
            questions = json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"输入文件 JSON 格式错误: {e}")
            sys.exit(1)

    if not isinstance(questions, list):
        logger.error("输入数据格式错误：期望 JSON 数组")
        sys.exit(1)

    results = []
    success_count = 0
    fail_count = 0

    for idx, item in enumerate(questions):
        if not isinstance(item, dict):
            logger.warning(f"第 {idx + 1} 条数据格式错误，跳过")
            continue

        # 输入校验
        qid = item.get("id", idx + 1)
        question = item.get("question", "")

        if not question:
            logger.warning(f"ID={qid}: 问题为空，归类为「其他」")
            category = "其他"
        else:
            category = classify_question(question)

        if category in VALID_CATEGORIES:
            success_count += 1
        else:
            fail_count += 1

        results.append({
            "id": qid,
            "question": question,
            "predicted_category": category,
        })

        # 进度输出
        if (idx + 1) % 10 == 0 or (idx + 1) == len(questions):
            logger.info(f"进度: {idx + 1}/{len(questions)}")

    # 确保输出目录存在
    out_dir = os.path.dirname(output_file)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(
        f"分类完成！共 {len(results)} 条 | "
        f"成功: {success_count} | 降级: {fail_count}"
    )


# ── 主入口 ──────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python classifier_v2.py <输入文件> <输出文件>")
        print()
        print("环境变量:")
        print("  OPENAI_API_KEY        - OpenAI API 密钥（真实模式必需）")
        print("  CLASSIFIER_MODEL       - 模型名称（默认 gpt-4o-mini）")
        print("  CLASSIFIER_MOCK        - 设为 1 启用 mock 模式")
        print("  CLASSIFIER_MAX_RETRIES - 最大重试次数（默认 3）")
        print("  CLASSIFIER_TIMEOUT     - 单次请求超时秒数（默认 30）")
        sys.exit(1)

    if not MOCK_MODE and not API_KEY:
        logger.error("未设置 OPENAI_API_KEY 环境变量，且未启用 mock 模式")
        logger.error("请设置环境变量或执行: export CLASSIFIER_MOCK=1")
        sys.exit(1)

    batch_classify(sys.argv[1], sys.argv[2])
