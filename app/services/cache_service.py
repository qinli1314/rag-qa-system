"""
语义缓存服务 - 用问题向量做缓存键，相似问题直接命中

【解决什么问题】
用户问法多样但意图重复:
    "天津怎么落户" ≈ "如何在天津落户" ≈ "天津落户流程"
普通缓存（字符串精确匹配）全部 miss，每次都要重新检索 + 调 LLM，
浪费 token、增加延迟。

语义缓存把问题向量化，新问题向量与缓存中问题向量的余弦相似度 ≥ 阈值即命中，
直接返回历史答案。

【收益】
- 省 token: 命中时跳过 LLM 生成（生成是最贵的一步）
- 降延迟: 命中只需一次向量化 + 一次向量检索（毫秒级）
- 抗压: 高频重复问题不再反复打 LLM

【阈值权衡】
阈值高（如 0.92）: 严格，几乎只命中"换了说法的同一问题"，安全但命中率低
阈值低（如 0.80）: 宽松，命中率高但可能误命中"相似但不同"的问题
政务场景求稳，默认用高阈值 0.92。

【作用域隔离】
不同 region 的同一问法答案不同（"落户条件"在北京和天津不一样），
所以缓存按 region 隔离，避免跨地区误命中。
"""
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logger import logger
from app.services.embedding_service import get_embedding_service


class SemanticCacheService:
    """语义缓存服务（基于 PgVector）"""

    def __init__(self, db: Session):
        self.db = db
        self.embedding_service = get_embedding_service()

    def lookup(self, question: str, region: str | None = None) -> dict | None:
        """查缓存: 找语义最相近的历史问题

        命中（相似度 ≥ 阈值）返回 {answer, sources, similarity, cache_id}；
        未命中返回 None。

        任何异常都返回 None（视为未命中），保证不阻塞主流程。
        """
        if not settings.SEMANTIC_CACHE_ENABLED:
            return None

        try:
            query_embedding = self.embedding_service.embed_text(question)
            embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

            # 在缓存表里找余弦相似度最高的一条（同 region）
            sql = """
                SELECT
                    id, question, answer, sources,
                    1 - (embedding <=> CAST(:embedding AS vector)) AS similarity
                FROM semantic_cache
                WHERE embedding IS NOT NULL
            """
            params: dict = {"embedding": embedding_str}

            # region 作用域: NULL 缓存匹配 NULL 查询，避免跨地区误命中
            if region:
                sql += " AND region = :region"
                params["region"] = region
            else:
                sql += " AND region IS NULL"

            sql += """
                ORDER BY embedding <=> CAST(:embedding AS vector)
                LIMIT 1
            """

            row = self.db.execute(text(sql), params).fetchone()
            if not row:
                return None

            similarity = float(row.similarity)
            if similarity >= settings.SEMANTIC_CACHE_THRESHOLD:
                # 命中: 累加命中计数（异步感知热点问题）
                self._increment_hit(row.id)
                logger.info(
                    f"语义缓存命中: '{question[:30]}...' ≈ "
                    f"'{row.question[:30]}...' (相似度 {similarity:.4f})"
                )
                return {
                    "answer": row.answer,
                    "sources": row.sources or [],
                    "similarity": round(similarity, 4),
                    "cache_id": row.id,
                    "matched_question": row.question,
                }

            return None
        except Exception as e:
            # 缓存查询失败不影响主流程
            logger.warning(f"语义缓存查询失败，跳过: {e}")
            return None

    def store(
        self,
        question: str,
        answer: str,
        region: str | None = None,
        sources: list | None = None,
    ) -> None:
        """写缓存: 把新的问答对存进缓存表

        失败不抛异常（缓存写失败不应影响已经成功的问答）。
        """
        if not settings.SEMANTIC_CACHE_ENABLED:
            return

        try:
            from app.models.database import SemanticCache

            query_embedding = self.embedding_service.embed_text(question)
            cache_entry = SemanticCache(
                question=question,
                answer=answer,
                embedding=query_embedding,
                region=region,
                sources=sources,
            )
            self.db.add(cache_entry)
            self.db.commit()
            logger.debug(f"写入语义缓存: '{question[:30]}...'")
        except Exception as e:
            logger.warning(f"写入语义缓存失败，跳过: {e}")
            self.db.rollback()

    def _increment_hit(self, cache_id: int) -> None:
        """命中计数 +1（统计热点问题用）"""
        try:
            self.db.execute(
                text("UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = :id"),
                {"id": cache_id},
            )
            self.db.commit()
        except Exception:
            self.db.rollback()

    def clear(self, region: str | None = None) -> int:
        """清空缓存（可按 region），返回删除条数"""
        try:
            from app.models.database import SemanticCache

            query = self.db.query(SemanticCache)
            if region:
                query = query.filter(SemanticCache.region == region)
            count = query.delete()
            self.db.commit()
            logger.info(f"清空语义缓存: {count} 条")
            return count
        except Exception as e:
            logger.error(f"清空缓存失败: {e}")
            self.db.rollback()
            return 0
