"""RAG 系统离线评估脚本

【做什么】
读取黄金评估集（data/eval/golden_qa.json），对每个问题:
1. 跑一遍 RAG（检索 + 生成）
2. 用 LLM-as-judge 评估忠实度 / 答案相关性 / 上下文精度
3. 可选: 对比基础检索 vs 高级检索（rerank + 查询改写）的效果
最后汇总指标，输出 markdown 报告到 docs/EVALUATION_RESULT.md。

【使用方法】
  python scripts/evaluate_rag.py                      # 评估高级检索
  python scripts/evaluate_rag.py --mode basic         # 评估基础检索
  python scripts/evaluate_rag.py --compare            # 对比两种检索
  python scripts/evaluate_rag.py --limit 5            # 只评估前 5 条

【前置条件】
- 已导入文档（python scripts/import_documents.py --dir data/raw --auto-tag）
- 已配置 DASHSCOPE_API_KEY
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.logger import logger
from app.db.database import SessionLocal
from app.services.evaluation_service import get_evaluation_service
from app.services.llm_service import get_llm_service
from app.services.retrieval_service import RetrievalService

GOLDEN_PATH = Path(__file__).parent.parent / "data" / "eval" / "golden_qa.json"
REPORT_PATH = Path(__file__).parent.parent / "docs" / "EVALUATION_RESULT.md"


def run_rag(db, question: str, region: str | None, mode: str) -> tuple[str, list[str]]:
    """跑一次 RAG，返回 (答案, 上下文列表)"""
    retrieval = RetrievalService(db)
    llm = get_llm_service()

    if mode == "advanced":
        chunks = retrieval.advanced_search(question=question, region=region)
    else:
        chunks = retrieval.search(question=question, region=region)

    contexts = [c["content"] for c in chunks]
    if not chunks:
        return "（未检索到相关资料）", contexts

    answer = llm.generate(question=question, context_chunks=chunks)
    return answer, contexts


def evaluate_mode(db, items: list[dict], mode: str) -> list[dict]:
    """对给定模式评估所有样例"""
    evaluator = get_evaluation_service()
    results = []

    for idx, item in enumerate(items, 1):
        question = item["question"]
        region = item.get("region")
        logger.info(f"[{idx}/{len(items)}] ({mode}) 评估: {question[:40]}...")

        start = time.time()
        try:
            answer, contexts = run_rag(db, question, region, mode)
            scores = evaluator.evaluate(question, answer, contexts)
            elapsed = time.time() - start
            results.append(
                {
                    "id": item["id"],
                    "question": question,
                    "region": region,
                    "answer": answer,
                    "context_count": len(contexts),
                    "faithfulness": scores["faithfulness"].get("score", 0),
                    "answer_relevancy": scores["answer_relevancy"].get("score", 0),
                    "context_precision": scores["context_precision"].get("score", 0),
                    "overall": scores["overall_score"],
                    "elapsed": round(elapsed, 2),
                }
            )
        except Exception as e:
            logger.error(f"评估失败 (id={item['id']}): {e}")
            results.append(
                {
                    "id": item["id"],
                    "question": question,
                    "region": region,
                    "answer": f"评估出错: {e}",
                    "context_count": 0,
                    "faithfulness": 0,
                    "answer_relevancy": 0,
                    "context_precision": 0,
                    "overall": 0,
                    "elapsed": 0,
                }
            )

    return results


def aggregate(results: list[dict]) -> dict:
    """汇总平均指标"""
    n = len(results) or 1
    return {
        "count": len(results),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in results) / n, 4),
        "avg_answer_relevancy": round(sum(r["answer_relevancy"] for r in results) / n, 4),
        "avg_context_precision": round(sum(r["context_precision"] for r in results) / n, 4),
        "avg_overall": round(sum(r["overall"] for r in results) / n, 4),
        "avg_elapsed": round(sum(r["elapsed"] for r in results) / n, 2),
    }


def write_report(all_results: dict[str, list[dict]], summaries: dict[str, dict]) -> None:
    """生成 markdown 评估报告"""
    lines = [
        "# RAG 系统评估报告",
        "",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        "> 评估方法: LLM-as-judge（通义千问裁判）  ",
        "> 指标对标 RAGAS 框架（忠实度 / 答案相关性 / 上下文精度）",
        "",
        "## 一、汇总指标",
        "",
        "| 检索模式 | 样本数 | 忠实度 | 答案相关性 | 上下文精度 | 综合分 | 平均耗时(s) |",
        "|---------|-------|-------|-----------|-----------|-------|-----------|",
    ]
    mode_names = {"basic": "基础检索", "advanced": "高级检索(rerank+改写)"}
    for mode, s in summaries.items():
        lines.append(
            f"| {mode_names.get(mode, mode)} | {s['count']} | {s['avg_faithfulness']} | "
            f"{s['avg_answer_relevancy']} | {s['avg_context_precision']} | "
            f"**{s['avg_overall']}** | {s['avg_elapsed']} |"
        )

    # 若对比了两种模式，给出提升幅度
    if "basic" in summaries and "advanced" in summaries:
        b, a = summaries["basic"], summaries["advanced"]
        delta = round(a["avg_overall"] - b["avg_overall"], 4)
        pct = round(delta / b["avg_overall"] * 100, 1) if b["avg_overall"] else 0
        lines += [
            "",
            f"**高级检索相比基础检索，综合分提升 {delta}（{pct:+}%）**",
        ]

    # 明细
    for mode, results in all_results.items():
        lines += [
            "",
            f"## 二、明细 - {mode_names.get(mode, mode)}",
            "",
            "| ID | 问题 | 忠实度 | 相关性 | 上下文精度 | 综合 |",
            "|----|------|-------|-------|-----------|------|",
        ]
        for r in results:
            q = r["question"][:30] + ("..." if len(r["question"]) > 30 else "")
            lines.append(
                f"| {r['id']} | {q} | {r['faithfulness']} | {r['answer_relevancy']} | "
                f"{r['context_precision']} | {r['overall']} |"
            )

    lines += [
        "",
        "## 三、指标说明",
        "",
        "- **忠实度 (Faithfulness)**: 答案论断能否从检索资料中找到依据，越高越抗幻觉",
        "- **答案相关性 (Answer Relevancy)**: 答案是否切题回应问题",
        "- **上下文精度 (Context Precision)**: 检索到的资料与问题的相关程度，衡量检索质量",
        "- **综合分 (Overall)**: 三项均分",
        "",
        "> 注：LLM-as-judge 为无参考评估，分数为相对参考值，适合做版本间横向对比。",
        "",
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"评估报告已生成: {REPORT_PATH}")


def main():
    parser = argparse.ArgumentParser(description="RAG 离线评估")
    parser.add_argument(
        "--mode",
        choices=["basic", "advanced"],
        default="advanced",
        help="检索模式（默认 advanced）",
    )
    parser.add_argument(
        "--compare", action="store_true", help="同时评估 basic 和 advanced 并对比"
    )
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 条")
    parser.add_argument(
        "--golden",
        default=None,
        help="评估集路径（默认 data/eval/golden_qa.json；可指定 golden_qa_hard.json 等）",
    )
    args = parser.parse_args()

    golden_path = Path(args.golden) if args.golden else GOLDEN_PATH
    if not golden_path.exists():
        logger.error(f"评估集不存在: {golden_path}")
        sys.exit(1)

    data = json.loads(golden_path.read_text(encoding="utf-8"))
    items = data["items"]
    if args.limit:
        items = items[: args.limit]

    logger.info(f"加载评估集: {len(items)} 条样例")

    modes = ["basic", "advanced"] if args.compare else [args.mode]

    db = SessionLocal()
    all_results: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}
    try:
        for mode in modes:
            results = evaluate_mode(db, items, mode)
            all_results[mode] = results
            summaries[mode] = aggregate(results)
            s = summaries[mode]
            logger.info(
                f"[{mode}] 综合分={s['avg_overall']}, 忠实度={s['avg_faithfulness']}, "
                f"相关性={s['avg_answer_relevancy']}, 上下文精度={s['avg_context_precision']}"
            )

        write_report(all_results, summaries)
        print("\n=== 评估完成 ===")
        for mode, s in summaries.items():
            print(f"[{mode}] 综合分={s['avg_overall']}  (报告见 {REPORT_PATH})")
    finally:
        db.close()


if __name__ == "__main__":
    main()
