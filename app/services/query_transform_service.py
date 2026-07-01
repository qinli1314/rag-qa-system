"""
查询改写服务 (Query Transformation) - 在检索之前优化"问什么"

【为什么要改写查询】
RAG 的检索质量高度依赖问题的表述方式。用户的原始问题往往:
- 太口语化（"落户难不难"）
- 关键词不全（漏掉同义词: 户口/户籍/落户）
- 与文档表述风格不一致（用户问"怎么办"，文档写"申请流程")

直接拿原始问题检索，召回可能不全。改写就是在检索前做"问题增强"。

【本模块实现三种主流技术】

1. 多查询改写 (Multi-Query)
   让 LLM 把一个问题改写成多个语义等价但表述不同的问题，
   每个都去检索，再融合结果。覆盖更多表述角度，召回更全。
   例: "天津落户条件" → ["天津落户需要什么条件", "如何在天津市落户",
                          "天津户籍办理要求", "天津落户政策门槛"]

2. HyDE (Hypothetical Document Embeddings, 假设性文档嵌入)
   核心洞察: 问题和答案在向量空间里不一定靠得近（问题短、答案长，风格不同）。
   做法: 先让 LLM "假装"回答这个问题（生成一段假设性答案），
        再用这段假设答案去做向量检索。
   因为假设答案和真实文档风格更接近，召回往往比用原问题更准。
   假设答案哪怕有事实错误也没关系——我们只用它的"向量"去找真文档。

3. RRF 融合 (Reciprocal Rank Fusion, 倒数排名融合)
   多路检索（多个改写 query + HyDE）会得到多个结果列表，怎么合并？
   RRF 是业界公认稳健的融合算法:
       score(doc) = Σ  1 / (k + rank_i(doc))
   - rank_i 是 doc 在第 i 个列表里的排名（从 1 开始）
   - k 是平滑常数（通常取 60），削弱头部排名的过度主导
   - 一个文档在多个列表里都靠前 → 总分高 → 排到最前
   优点: 不依赖各列表分数的绝对值（向量相似度和关键词分数量纲不同），
        只看排名，天然抗量纲差异。
"""
import json

from app.core.config import settings
from app.core.logger import logger
from app.services.llm_service import get_llm_service

# 多查询改写的 prompt: 要求 LLM 输出 JSON 数组，方便解析
MULTI_QUERY_PROMPT = """你是一个检索查询优化助手。用户的问题将用于在政务政策文档库中做语义检索。
请把下面的问题改写成 {n} 个语义等价、但表述角度不同的检索查询，覆盖同义词和不同问法，
以提升检索召回率。

要求：
- 保留原问题的核心意图和涉及的地区
- 使用政务文档中可能出现的规范表述（如"落户"也写作"户籍办理""户口迁入"）
- 每个查询独立成句，简洁
- 严格只输出一个 JSON 数组（字符串数组），不要任何额外说明

原始问题：{question}

输出（JSON 数组）："""


# HyDE 的 prompt: 让 LLM 生成一段"假设性答案"
HYDE_PROMPT = """你是京津冀政务政策助手。请针对下面的问题，写一段简短的、像政策文件原文风格的假设性回答。
这段回答会用于文档检索，所以请使用政务公文的规范表述，包含可能出现在真实政策文件中的关键词。
不需要保证内容完全准确，重点是模拟真实政策文档的语言风格和术语。

问题：{question}

假设性政策原文（150 字以内）："""


class QueryTransformService:
    """查询改写服务（多查询 + HyDE + RRF 融合）"""

    def __init__(self):
        self.llm_service = get_llm_service()

    def multi_query(self, question: str, n: int | None = None) -> list[str]:
        """多查询改写: 1 个问题 → n 个等价查询

        返回的列表总是包含原始问题（第 0 个），即使 LLM 改写失败也能正常检索。
        """
        n = n or settings.MULTI_QUERY_COUNT
        prompt = MULTI_QUERY_PROMPT.format(n=n, question=question)

        try:
            # 复用 LLM service 的底层 client，直接发一条无 context 的请求
            raw = self._raw_complete(prompt, max_tokens=400, temperature=0.5)
            queries = self._parse_query_list(raw)
            # 原问题始终保留，去重后返回
            all_queries = [question] + [q for q in queries if q and q != question]
            deduped = list(dict.fromkeys(all_queries))[: n + 1]
            logger.info(f"多查询改写: '{question[:30]}...' → {len(deduped)} 个查询")
            return deduped
        except Exception as e:
            # 改写失败不影响主流程，降级为只用原问题
            logger.warning(f"多查询改写失败，降级为单查询: {e}")
            return [question]

    def hyde(self, question: str) -> str:
        """HyDE: 生成假设性答案文档（用于替代原问题做向量检索）

        失败时降级返回原问题。
        """
        prompt = HYDE_PROMPT.format(question=question)
        try:
            hypothetical = self._raw_complete(prompt, max_tokens=300, temperature=0.3)
            hypothetical = (hypothetical or "").strip()
            if not hypothetical:
                return question
            logger.info(f"HyDE 生成假设文档: {len(hypothetical)} 字")
            # 拼上原问题，兼顾两种风格
            return f"{question}\n{hypothetical}"
        except Exception as e:
            logger.warning(f"HyDE 生成失败，降级为原问题: {e}")
            return question

    @staticmethod
    def reciprocal_rank_fusion(
        result_lists: list[list[dict]],
        k: int = 60,
        id_key: str = "chunk_id",
    ) -> list[dict]:
        """RRF 倒数排名融合: 合并多路检索结果

        参数:
        - result_lists: 多个检索结果列表，每个列表已按各自相关性排好序
        - k:            平滑常数（默认 60，RRF 论文推荐值）
        - id_key:       用哪个字段标识同一个文档（默认 chunk_id）

        返回: 融合后按 RRF 分数降序的统一列表，每个 dict 带 "rrf_score"。

        算法:
            对每个列表，文档排名 rank（从 1 开始）贡献 1/(k+rank)，
            同一文档在多个列表的贡献累加。
        """
        fused: dict = {}

        for result_list in result_lists:
            for rank, doc in enumerate(result_list, start=1):
                doc_id = doc.get(id_key)
                if doc_id is None:
                    continue
                contribution = 1.0 / (k + rank)
                if doc_id in fused:
                    fused[doc_id]["rrf_score"] += contribution
                else:
                    # 复制一份，避免改到原始 dict
                    fused[doc_id] = {**doc, "rrf_score": contribution}

        merged = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
        for d in merged:
            d["rrf_score"] = round(d["rrf_score"], 6)
        return merged

    def _raw_complete(
        self, prompt: str, max_tokens: int = 400, temperature: float = 0.5
    ) -> str:
        """直接调一次 LLM（无 RAG context，纯文本补全）

        复用 llm_service 已建好的 OpenAI 兼容 client，不重复建连接。
        """
        client = self.llm_service.client
        response = client.chat.completions.create(
            model=self.llm_service.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    @staticmethod
    def _parse_query_list(raw: str) -> list[str]:
        """从 LLM 输出里解析出 JSON 字符串数组

        LLM 有时会包裹 ```json ``` 代码块或加说明文字，这里做容错提取。
        """
        text = raw.strip()

        # 去掉 markdown 代码块围栏
        if text.startswith("```"):
            text = text.strip("`")
            # 去掉可能的 "json" 语言标记
            if text.lower().startswith("json"):
                text = text[4:]

        # 尝试直接解析
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return [str(q).strip() for q in data if str(q).strip()]
        except json.JSONDecodeError:
            pass

        # 容错: 截取第一个 [ 到最后一个 ] 之间的内容再试
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
                if isinstance(data, list):
                    return [str(q).strip() for q in data if str(q).strip()]
            except json.JSONDecodeError:
                pass

        # 最后兜底: 按行切分
        lines = [line.strip("-•* \t") for line in text.splitlines() if line.strip()]
        return [line for line in lines if len(line) > 3][:5]


# 单例
_query_transform_service: QueryTransformService | None = None


def get_query_transform_service() -> QueryTransformService:
    """获取 QueryTransformService 单例"""
    global _query_transform_service
    if _query_transform_service is None:
        _query_transform_service = QueryTransformService()
    return _query_transform_service
