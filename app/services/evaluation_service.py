"""
RAG 评估服务 - 量化"检索准不准、答案好不好"

【为什么 RAG 需要专门的评估】
RAG 系统有两个独立的失败点:
1. 检索失败: 没召回到相关文档 → 巧妇难为无米之炊
2. 生成失败: 召回了对的文档，但 LLM 答跑偏 / 编造（幻觉）

传统准确率指标无法定位是哪一环出了问题，需要分维度评估。

【本模块实现的核心指标（对标 RAGAS 框架）】

1. faithfulness（忠实度 / 抗幻觉）
   答案中的每个论断是否都能从检索到的上下文中找到依据？
   低 = 模型在编造，没有"忠实"于资料。这是 RAG 最关键的指标。

2. answer_relevancy（答案相关性）
   答案是否切题地回应了用户问题？（而不是答非所问）

3. context_precision（上下文精度）
   检索到的上下文里，有多少是真正相关的？衡量检索质量。

【评估方法: LLM-as-judge】
用一个 LLM（这里复用通义千问）当"裁判"，给每个维度打分（0-1）。
这是当前业界主流的无参考评估方法，无需人工标注答案即可评估。

【幻觉检测（在线）】
check_groundedness() 是 faithfulness 的轻量在线版:
问答时实时校验答案是否有据可依，可作为答案的"可信度标签"返回给前端。
"""
import json

from app.core.logger import logger
from app.services.llm_service import get_llm_service

# 忠实度评估 prompt
FAITHFULNESS_PROMPT = """你是一个严格的 RAG 答案审核员。请判断【答案】中的论断是否都能从【参考资料】中得到支持。

评分标准（0.0 - 1.0）：
- 1.0: 答案的所有关键论断都能在参考资料中找到明确依据
- 0.5: 部分论断有依据，部分是参考资料中没有的内容
- 0.0: 答案大量内容无法从参考资料中得到支持（严重幻觉）

【参考资料】
{context}

【答案】
{answer}

请只输出一个 JSON 对象：{{"score": 分数, "reason": "简要理由", "unsupported_claims": ["无依据的论断..."]}}"""


# 答案相关性评估 prompt
ANSWER_RELEVANCY_PROMPT = """请判断【答案】是否切题地回应了【问题】。

评分标准（0.0 - 1.0）：
- 1.0: 答案直接、完整地回应了问题
- 0.5: 答案部分回应了问题，或包含较多无关内容
- 0.0: 答案答非所问

【问题】
{question}

【答案】
{answer}

请只输出一个 JSON 对象：{{"score": 分数, "reason": "简要理由"}}"""


# 上下文精度评估 prompt
CONTEXT_PRECISION_PROMPT = """请判断【检索到的资料】对于回答【问题】的相关程度。

评分标准（0.0 - 1.0）：
- 1.0: 检索资料高度相关，足以回答问题
- 0.5: 资料部分相关，包含一些无关内容
- 0.0: 检索资料与问题基本无关

【问题】
{question}

【检索到的资料】
{context}

请只输出一个 JSON 对象：{{"score": 分数, "reason": "简要理由"}}"""


# 在线幻觉检测 prompt（更轻量，只判定是否 grounded）
GROUNDEDNESS_PROMPT = """判断下面的【回答】是否完全基于【参考资料】，没有编造资料外的事实。

【参考资料】
{context}

【回答】
{answer}

只输出 JSON：{{"grounded": true 或 false, "score": 0到1的可信度, "reason": "简要理由"}}"""


class EvaluationService:
    """RAG 评估服务（LLM-as-judge）"""

    def __init__(self):
        self.llm_service = get_llm_service()

    def evaluate(
        self, question: str, answer: str, contexts: list[str]
    ) -> dict:
        """对单条问答做完整三维评估

        参数:
        - question: 用户问题
        - answer:   系统生成的答案
        - contexts: 检索到的上下文文本列表

        返回:
        {
            "faithfulness": {"score": .., "reason": ..},
            "answer_relevancy": {...},
            "context_precision": {...},
            "overall_score": 三项均分,
        }
        """
        context_text = "\n\n".join(contexts) if contexts else "（无检索资料）"

        faithfulness = self._judge(
            FAITHFULNESS_PROMPT.format(context=context_text, answer=answer)
        )
        relevancy = self._judge(
            ANSWER_RELEVANCY_PROMPT.format(question=question, answer=answer)
        )
        precision = self._judge(
            CONTEXT_PRECISION_PROMPT.format(question=question, context=context_text)
        )

        scores = [
            faithfulness.get("score", 0),
            relevancy.get("score", 0),
            precision.get("score", 0),
        ]
        overall = round(sum(scores) / len(scores), 4)

        return {
            "faithfulness": faithfulness,
            "answer_relevancy": relevancy,
            "context_precision": precision,
            "overall_score": overall,
        }

    def check_groundedness(self, answer: str, contexts: list[str]) -> dict:
        """在线幻觉检测: 答案是否有据可依（轻量，单次 LLM 调用）

        返回 {"grounded": bool, "score": float, "reason": str}。
        失败时返回保守默认（grounded=True，避免误伤正常答案）。
        """
        context_text = "\n\n".join(contexts) if contexts else "（无检索资料）"
        prompt = GROUNDEDNESS_PROMPT.format(context=context_text, answer=answer)
        result = self._judge(prompt)

        return {
            "grounded": result.get("grounded", True),
            "score": result.get("score", 1.0),
            "reason": result.get("reason", ""),
        }

    def _judge(self, prompt: str) -> dict:
        """调 LLM 当裁判，解析出 JSON 评分

        temperature=0 让评分稳定可复现。解析失败返回 score=0。
        """
        try:
            resp = self.llm_service.client.chat.completions.create(
                model=self.llm_service.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=500,
            )
            raw = resp.choices[0].message.content or ""
            return self._parse_json(raw)
        except Exception as e:
            logger.warning(f"评估裁判调用失败: {e}")
            return {"score": 0, "reason": f"评估失败: {e}"}

    @staticmethod
    def _parse_json(raw: str) -> dict:
        """从 LLM 输出里提取 JSON 对象（容错代码块围栏）"""
        text = raw.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 容错: 截取第一个 { 到最后一个 }
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass

        return {"score": 0, "reason": "无法解析评估结果"}


# 单例
_evaluation_service: EvaluationService | None = None


def get_evaluation_service() -> EvaluationService:
    """获取 EvaluationService 单例"""
    global _evaluation_service
    if _evaluation_service is None:
        _evaluation_service = EvaluationService()
    return _evaluation_service
