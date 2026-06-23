#!/usr/bin/env python3
"""
评估脚本：对比 v1（旧 prompt + 无工程化改进）和 v2（新 prompt + 工程化改进）的分类准确率。

用法：
  # Mock 模式（默认，无需 API key）
  python evaluate.py

  # 真实 API 模式
  export OPENAI_API_KEY="sk-..."
  python evaluate.py --real
"""

import json
import os
import sys
import time
from typing import Optional

# 将当前目录加入路径，以便导入 classifier_v2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ── V1 分类器（旧版逻辑，独立实现以便对比）─────────────────────

# 旧版 prompt（与 task1_classifier.py 完全一致）
OLD_SYSTEM_PROMPT = None  # V1 没有 system prompt

OLD_USER_PROMPT_TEMPLATE = (
    "你是一个客服分类助手。请对以下用户问题进行分类。\n\n"
    "分类类别：退款退货、物流查询、账号问题、商品咨询、投诉建议、其他\n\n"
    "用户问题：{question}\n\n"
    "请直接回复分类结果，只回复类别名称。"
)

OLD_MOCK_KEYWORDS: dict[str, list[str]] = {
    "退款退货": ["退款", "退货", "退掉", "换货", "退钱"],
    "物流查询": ["快递", "物流", "包裹", "配送", "签收"],
    "账号问题": ["密码", "账号", "登录", "冻结", "绑定"],
    "商品咨询": ["降噪", "尺码", "补货", "真皮", "硅胶", "蓝色", "充电宝"],
    "投诉建议": ["投诉", "举报", "建议", "太差"],
    "其他": [],
}

# 新版 mock 关键词（与 classifier_v2.py 一致）
NEW_MOCK_KEYWORDS: dict[str, list[str]] = {
    "退款退货": ["退款", "退货", "退掉", "换货", "退钱", "退邮", "无理由退", "只退"],
    "物流查询": ["快递", "物流", "包裹", "配送", "派送", "寄错", "签收", "改地址"],
    "账号问题": ["密码", "账号", "登录", "冻结", "绑定", "异地", "解锁", "手机号"],
    "投诉建议": ["投诉", "举报", "太差", "太麻烦", "坏了", "破质量"],
    "商品咨询": ["降噪", "尺码", "补货", "真皮", "硅胶", "蓝色", "充电宝", "飞机", "码的"],
    "其他": [],
}


def old_mock_classify(question: str) -> str:
    """模拟 v1 分类逻辑（简单关键词匹配，无边界规则）"""
    for category, keywords in OLD_MOCK_KEYWORDS.items():
        if category == "其他":
            continue
        for kw in keywords:
            if kw in question:
                return category
    return "其他"


def new_mock_classify(question: str) -> str:
    """模拟 v2 分类逻辑（含边界规则）"""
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

    for category, keywords in NEW_MOCK_KEYWORDS.items():
        if category == "其他":
            continue
        for kw in keywords:
            if kw in question:
                return category
    return "其他"


# ── 真实 API 分类器（调用 classifier_v2）────────────────────

def real_classify_v1(question: str) -> Optional[str]:
    """使用真实 API + 旧 prompt 分类"""
    import openai

    try:
        response = openai.chat.completions.create(
            model=os.getenv("CLASSIFIER_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "user", "content": OLD_USER_PROMPT_TEMPLATE.format(question=question)},
            ],
            temperature=0,
            max_tokens=10,
            timeout=30,
        )
        result = response.choices[0].message.content.strip()
        result = result.rstrip("。，,.!！?？ \t\n\r")
        result = result.strip("'\"「」『』\"\"''")
        return result
    except Exception as e:
        print(f"  V1 API 调用失败: {e}")
        return None


def real_classify_v2(question: str) -> Optional[str]:
    """使用真实 API + 新 prompt 分类"""
    from classifier_v2 import classify_question
    return classify_question(question)


# ── 评估核心 ────────────────────────────────────────────────

def load_test_samples(filepath: str) -> list[dict]:
    """加载测试样本"""
    with open(filepath, "r", encoding="utf-8") as f:
        samples = json.load(f)
    # 校验
    for s in samples:
        assert "id" in s and "question" in s and "label" in s, f"样本格式错误: {s}"
    return samples


def evaluate(
    samples: list[dict],
    classify_fn,
    label: str,
) -> dict:
    """
    运行评估，返回详细结果和统计信息。

    返回:
        {
            "model": "...",
            "total": int,
            "correct": int,
            "accuracy": float,
            "errors": [...],
            "per_category": {...},
        }
    """
    correct = 0
    errors = []
    per_category = {}  # {category: {"total": N, "correct": N}}

    for s in samples:
        true_label = s["label"]
        pred = classify_fn(s["question"])

        # 初始化类别统计
        if true_label not in per_category:
            per_category[true_label] = {"total": 0, "correct": 0}
        per_category[true_label]["total"] += 1

        if pred == true_label:
            correct += 1
            per_category[true_label]["correct"] += 1
        else:
            errors.append({
                "id": s["id"],
                "question": s["question"],
                "true_label": true_label,
                "predicted": pred,
            })

    total = len(samples)
    accuracy = correct / total if total > 0 else 0

    return {
        "model": label,
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "errors": errors,
        "per_category": per_category,
    }


def print_report(result: dict):
    """打印评估报告"""
    print()
    print("=" * 72)
    print(f"  评估结果: {result['model']}")
    print("=" * 72)
    print(f"  总样本数:   {result['total']}")
    print(f"  正确数:     {result['correct']}")
    print(f"  准确率:     {result['accuracy']:.2%}")
    print("-" * 72)
    print("  各类别准确率:")
    for cat in ["退款退货", "物流查询", "账号问题", "商品咨询", "投诉建议", "其他"]:
        stats = result["per_category"].get(cat)
        if stats:
            acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
            bar = "#" * int(acc * 20) + "-" * (20 - int(acc * 20))
            print(f"    {cat:<8s}  {bar}  {acc:.0%}  ({stats['correct']}/{stats['total']})")
        else:
            print(f"    {cat:　<6s}  (无样本)")

    if result["errors"]:
        print("-" * 72)
        print(f"  错误详情 ({len(result['errors'])} 条):")
        for e in result["errors"]:
            print(f"    #{e['id']:02d} | 真实: {e['true_label']} | 预测: {e['predicted']}")
            print(f"         {e['question'][:60]}")
    print("=" * 72)


def main():
    use_real = "--real" in sys.argv

    test_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task1_test_samples.json")
    if not os.path.exists(test_file):
        print(f"错误: 测试文件不存在: {test_file}")
        sys.exit(1)

    samples = load_test_samples(test_file)
    print(f"已加载 {len(samples)} 条测试样本")

    if use_real:
        # 真实 API 模式
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            print("错误: 真实模式需要设置 OPENAI_API_KEY 环境变量")
            sys.exit(1)

        # 临时设置 mock 模式为 0
        os.environ["CLASSIFIER_MOCK"] = "0"

        print("\n>>> 使用真实 API 评估 v1 (旧 prompt)...")
        result_v1 = evaluate(samples, real_classify_v1, "v1 (旧 prompt + 真实 API)")
        print_report(result_v1)

        print("\n>>> 使用真实 API 评估 v2 (新 prompt)...")
        result_v2 = evaluate(samples, real_classify_v2, "v2 (新 prompt + 真实 API)")
        print_report(result_v2)
    else:
        # Mock 模式
        print("\n[MOCK] Mock 模式 (基于关键词模拟分类)")
        print("  注意: Mock 模式只验证分类逻辑和 prompt 设计思路，")
        print("  真实准确率需使用 --real 参数调用 LLM API 获得。\n")

        print(">>> Mock 评估 v1 (旧关键词匹配，无边界规则)...")
        result_v1 = evaluate(samples, old_mock_classify, "v1 (旧关键词 + 无边界规则)")
        print_report(result_v1)

        print("\n>>> Mock 评估 v2 (新关键词匹配 + 边界规则)...")
        result_v2 = evaluate(samples, new_mock_classify, "v2 (新关键词 + 边界规则)")
        print_report(result_v2)

    # 对比总结
    print()
    print("=" * 72)
    print("  对比总结")
    print("=" * 72)
    print(f"  v1 准确率: {result_v1['accuracy']:.2%}  ({result_v1['correct']}/{result_v1['total']})")
    print(f"  v2 准确率: {result_v2['accuracy']:.2%}  ({result_v2['correct']}/{result_v2['total']})")
    delta = result_v2["accuracy"] - result_v1["accuracy"]
    if delta > 0:
        print(f"  改进:     +{delta:.2%} [UP]")
    elif delta < 0:
        print(f"  变化:     {delta:.2%} [DOWN]")
    else:
        print(f"  无变化")
    print("=" * 72)

    # 保存结果
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "real" if use_real else "mock",
        "v1": {
            "accuracy": result_v1["accuracy"],
            "correct": result_v1["correct"],
            "total": result_v1["total"],
            "errors": result_v1["errors"],
        },
        "v2": {
            "accuracy": result_v2["accuracy"],
            "correct": result_v2["correct"],
            "total": result_v2["total"],
            "errors": result_v2["errors"],
        },
    }
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluation_result.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n评估结果已保存至: {output_path}")


if __name__ == "__main__":
    main()
