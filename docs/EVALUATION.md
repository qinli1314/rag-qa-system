# RAG 评估指南

本项目内置了一套 RAG 质量评估体系，用于量化「检索准不准、答案好不好」，
并支持对比不同检索策略的效果。

## 为什么需要评估

RAG 系统有两个独立的失败点：

1. **检索失败**：没召回到相关文档 —— 巧妇难为无米之炊
2. **生成失败**：召回了对的文档，但 LLM 答跑偏或编造（幻觉）

传统的「准确率」无法定位是哪一环出问题，需要分维度评估。

## 评估指标（对标 RAGAS）

| 指标 | 英文 | 含义 | 衡量什么 |
|------|------|------|---------|
| 忠实度 | Faithfulness | 答案论断能否从检索资料找到依据 | 生成质量 / 抗幻觉 |
| 答案相关性 | Answer Relevancy | 答案是否切题回应问题 | 生成质量 |
| 上下文精度 | Context Precision | 检索资料与问题的相关程度 | 检索质量 |
| 综合分 | Overall | 三项均分 | 整体 |

## 评估方法：LLM-as-judge

用一个 LLM（本项目复用通义千问）作为「裁判」，对每个维度打分（0.0–1.0）。
这是当前业界主流的**无参考评估**方法 —— 无需人工标注标准答案即可评估，
适合快速迭代和版本间横向对比。

> 注意：LLM-as-judge 的分数是相对参考值，受裁判模型本身能力影响，
> 最适合用于「同一套题、不同策略」的横向对比，而非绝对达标判定。

## 使用方法

### 前置条件

```bash
# 1. 已导入文档
python scripts/import_documents.py --dir data/raw --auto-tag

# 2. 已配置 DASHSCOPE_API_KEY（见 .env）
```

### 运行评估

```bash
# 评估高级检索（默认）
python scripts/evaluate_rag.py

# 只评估基础检索
python scripts/evaluate_rag.py --mode basic

# 对比基础检索 vs 高级检索（推荐，能直接看出增强效果）
python scripts/evaluate_rag.py --compare

# 只跑前 5 条（快速冒烟）
python scripts/evaluate_rag.py --limit 5
```

评估报告会生成到 `docs/EVALUATION_RESULT.md`，包含汇总指标、明细和提升幅度。

## 评估集

评估集位于 `data/eval/golden_qa.json`，每条包含：

```json
{
  "id": 1,
  "question": "天津市海河英才计划中，全日制本科学历落户的年龄要求是多少？",
  "region": "tianjin",
  "reference_answer": "全日制本科学历人才落户天津，年龄不超过40周岁。",
  "tags": ["落户", "学历型人才"]
}
```

可按需扩充评估集（增加题目数量能让指标更稳定）。

## 在线幻觉检测

除了离线评估，问答接口也支持**实时**幻觉检测：

```bash
curl -X POST http://localhost:8000/qa/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "天津本科生怎么落户？", "region": "tianjin", "check_groundedness": true}'
```

响应会多出 `groundedness` 字段：

```json
{
  "answer": "...",
  "groundedness": {
    "grounded": true,
    "score": 0.95,
    "reason": "答案各论断均能在检索资料中找到依据"
  }
}
```

可作为答案的「可信度标签」展示给用户，或用于过滤低可信度答案。

## 评估报告样例

运行 `--compare` 后，报告大致形如：

```
| 检索模式 | 样本数 | 忠实度 | 答案相关性 | 上下文精度 | 综合分 |
|---------|-------|-------|-----------|-----------|-------|
| 基础检索 | 12    | 0.83  | 0.88      | 0.79      | 0.833 |
| 高级检索 | 12    | 0.91  | 0.90      | 0.89      | 0.900 |

高级检索相比基础检索，综合分提升 0.067（+8.0%）
```

> 以上为格式示例，实际数值取决于你导入的文档和评估集。
