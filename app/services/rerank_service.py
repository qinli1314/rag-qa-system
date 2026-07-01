"""
重排序服务 (Reranking) - 两阶段检索的"精排"环节

【为什么需要重排序】
向量检索是"粗排": 用一个 1024 维向量代表整段文本，快但粗糙。
- 优点: 快，能在百万级向量里毫秒返回 top-K
- 缺点: 语义压缩成单个向量会丢细节，排序不够精准

重排序是"精排": 用一个专门的 Cross-Encoder 模型，把
"问题 + 每个候选文档"成对喂进去，直接打一个相关性分数。
- 优点: 问题和文档做交叉注意力，精度远高于向量余弦
- 缺点: 慢（每个候选都要过一次模型），所以只能排几十个候选

【两阶段检索范式（业界标配 RAG 架构）】
    问题
     ↓
    向量检索 / 混合检索  → 召回 top-50（粗排，快）
     ↓
    Rerank 模型         → 精排出 top-5（慢，但准）
     ↓
    交给 LLM 生成

这样既有召回的"广"，又有精排的"准"，是 RAG 提升准确率最有效的手段之一。

【模型选择: gte-rerank-v2】
阿里云百炼提供的重排序模型，中文效果好。
注意: rerank 不走 OpenAI 兼容协议，必须用 dashscope 原生 SDK。

【降级策略】
若 rerank 不可用（API Key 无权限、用了不支持 rerank 的中转代理、网络异常），
自动降级: 直接返回原始向量排序结果，不阻塞用户。
这与项目里"关键词检索失败就跳过"的容错哲学一致。
"""
from app.core.config import settings
from app.core.logger import logger


class RerankService:
    """重排序服务（DashScope gte-rerank-v2）"""

    def __init__(self):
        # dashscope 原生 SDK，与 OpenAI 兼容协议分开
        # 懒加载在 _ensure_ready 里做，避免 import 期就报错
        self._ready = False
        self._dashscope = None

    def _ensure_ready(self) -> bool:
        """懒加载 dashscope SDK 并配置 API Key

        返回 True 表示可用，False 表示不可用（调用方据此降级）。
        """
        if self._ready:
            return True

        if not settings.RERANK_ENABLED:
            return False

        if not settings.DASHSCOPE_API_KEY:
            logger.warning("Rerank 未配置 API Key，降级为向量排序")
            return False

        try:
            import dashscope

            dashscope.api_key = settings.DASHSCOPE_API_KEY
            # 自定义中转代理也支持设置 base_url（部分代理不支持 rerank，会在调用时降级）
            if settings.DASHSCOPE_BASE_URL:
                base = settings.DASHSCOPE_BASE_URL.replace("/compatible-mode/v1", "")
                dashscope.base_http_api_url = base + "/api/v1"
            self._dashscope = dashscope
            self._ready = True
            return True
        except Exception as e:
            logger.warning(f"Rerank SDK 初始化失败，降级为向量排序: {e}")
            return False

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_n: int | None = None,
        content_key: str = "content",
    ) -> list[dict]:
        """对候选文档重排序

        参数:
        - query:       用户问题
        - documents:   候选文档列表（每个 dict 至少含 content_key 字段）
        - top_n:       返回前 N 个，默认返回全部重排结果
        - content_key: 取哪个字段作为文档正文（默认 "content"）

        返回: 按相关性降序排列的文档列表，每个 dict 多一个 "rerank_score" 字段。
              降级时原样返回（不加 rerank_score），不报错。
        """
        if not documents:
            return documents

        top_n = top_n or len(documents)

        # 不可用 → 降级: 原序返回（已按向量相似度排好）
        if not self._ensure_ready():
            return documents[:top_n]

        texts = [d.get(content_key, "") for d in documents]

        try:
            resp = self._dashscope.TextReRank.call(
                model=settings.RERANK_MODEL,
                query=query,
                documents=texts,
                top_n=top_n,
                return_documents=False,  # 只要序号和分数，文档我们本地已有
            )

            if resp.status_code != 200:
                logger.warning(f"Rerank 返回非 200（{resp.status_code}），降级为向量排序")
                return documents[:top_n]

            # results 形如 [{"index": 2, "relevance_score": 0.97}, ...] 已按分数降序
            results = resp.output["results"]
            reranked = []
            for item in results:
                idx = item["index"]
                score = item["relevance_score"]
                doc = {**documents[idx], "rerank_score": round(float(score), 4)}
                reranked.append(doc)

            logger.info(
                f"Rerank 完成: {len(documents)} 候选 → top {len(reranked)}, "
                f"最高分 {reranked[0]['rerank_score'] if reranked else 'N/A'}"
            )
            return reranked

        except Exception as e:
            # 任何异常都降级，绝不阻塞主流程
            logger.warning(f"Rerank 调用失败，降级为向量排序: {e}")
            return documents[:top_n]


# 单例: 复用 SDK 配置
_rerank_service: RerankService | None = None


def get_rerank_service() -> RerankService:
    """获取 RerankService 单例"""
    global _rerank_service
    if _rerank_service is None:
        _rerank_service = RerankService()
    return _rerank_service
