"""
向量检索服务 - RAG 中的 R (Retrieval)

【RAG 流程中的位置】
用户问题 → [向量检索: 本模块] → 检索到的相关 chunk → LLM 生成回答

【核心算法: 余弦相似度】
- 文档块和问题都是 1024 维向量
- 余弦相似度 = 1 - 余弦距离，范围 [0, 1]
- 越接近 1 越相似（语义越近）
- pgvector 用 <=> 操作符计算余弦距离

【索引加速】
WHERE c.embedding 与查询向量比较时，pgvector 的 ivfflat 索引让 100 万条向量
也能在毫秒级返回 top-K 结果（暴力扫描需要秒级）。

【检索模式】
1. search()           : 单地区/全局向量检索（默认）
2. search_by_regions(): 多地区分别检索（用于对比问答）
3. hybrid_search()    : 向量 + 关键词混合检索（关键词命中加分）
4. advanced_search()  : 两阶段高级检索 —— 查询改写/HyDE 多路召回
                        → RRF 融合 → rerank 精排（检索质量最高）
"""
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import RetrievalError
from app.core.logger import logger
from app.core.regions import normalize_region
from app.services.embedding_service import get_embedding_service
from app.services.query_transform_service import get_query_transform_service
from app.services.rerank_service import get_rerank_service


class RetrievalService:
    """向量检索服务"""

    def __init__(self, db: Session):
        self.db = db
        self.embedding_service = get_embedding_service()
        # 高级检索用到的两个增强服务（懒用，不影响基础检索）
        self._query_transform = None
        self._rerank = None

    @property
    def query_transform(self):
        """查询改写服务（懒加载单例）"""
        if self._query_transform is None:
            self._query_transform = get_query_transform_service()
        return self._query_transform

    @property
    def rerank_service(self):
        """重排序服务（懒加载单例）"""
        if self._rerank is None:
            self._rerank = get_rerank_service()
        return self._rerank

    def search(
        self,
        question: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        category: str | None = None,
        region: str | None = None,
    ) -> list[dict]:
        """语义检索 - 主入口

        流程:
        1. 把问题转成向量
        2. 在 PgVector 里找最相似的 top_k 个 chunk
        3. 过滤掉相似度低于阈值的结果
        """
        top_k = top_k or settings.TOP_K
        similarity_threshold = similarity_threshold or settings.SIMILARITY_THRESHOLD

        # 第一步: 问题向量化
        try:
            query_embedding = self.embedding_service.embed_text(question)
        except Exception as e:
            raise RetrievalError(f"问题向量化失败: {e}")

        # 第二步: 数据库相似度搜索
        try:
            results = self._vector_search(
                query_embedding, top_k, similarity_threshold, category, region
            )
            logger.info(
                f"检索完成: 问题='{question[:50]}...', "
                f"region={region}, 返回 {len(results)} 条, "
                f"top_k={top_k}, threshold={similarity_threshold}"
            )
            return results
        except Exception as e:
            raise RetrievalError(f"向量检索失败: {e}")

    def _search_by_embedding(
        self,
        query_embedding: list[float],
        top_k: int,
        similarity_threshold: float = 0.0,
        category: str | None = None,
        region: str | None = None,
    ) -> list[dict]:
        """用"已算好的向量"直接检索（不再重复向量化）

        advanced_search 里多路召回会复用同一些 embedding，
        抽出这个方法避免重复请求 Embedding API。
        """
        try:
            return self._vector_search(
                query_embedding, top_k, similarity_threshold, category, region
            )
        except Exception as e:
            raise RetrievalError(f"向量检索失败: {e}")

    def advanced_search(
        self,
        question: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        category: str | None = None,
        region: str | None = None,
        use_query_rewrite: bool = True,
        use_hyde: bool = True,
        use_rerank: bool = True,
        recall_k: int | None = None,
    ) -> list[dict]:
        """两阶段高级检索 —— RAG 检索质量的"天花板"配置

        完整流水线:
          1. 查询改写: 原问题 → 多个等价查询（Multi-Query）
          2. HyDE:     生成假设性答案文档，作为额外一路检索
          3. 多路召回: 每路独立向量检索 recall_k 个候选（粗排，广撒网）
          4. RRF 融合: 用倒数排名融合把多路结果合并去重
          5. Rerank:   用 gte-rerank 对融合候选精排，取 top_k（精排，准）

        每一步都可单独开关，且任一增强失败都自动降级，保证总能返回结果。

        参数:
        - use_query_rewrite: 是否多查询改写
        - use_hyde:          是否启用 HyDE
        - use_rerank:        是否 rerank 精排
        - recall_k:          粗排阶段每路召回数量（默认 settings.RECALL_K）
        """
        top_k = top_k or settings.TOP_K
        recall_k = recall_k or settings.RECALL_K
        # 粗排阶段放宽阈值（多召回候选），精排后再保证质量
        recall_threshold = 0.0

        # ---------- 第 1 步: 构造多路查询 ----------
        queries: list[str] = [question]
        if use_query_rewrite and settings.QUERY_REWRITE_ENABLED:
            queries = self.query_transform.multi_query(question)

        # ---------- 第 2 步: 各路查询向量化并召回 ----------
        result_lists: list[list[dict]] = []
        for q in queries:
            try:
                emb = self.embedding_service.embed_text(q)
                hits = self._search_by_embedding(
                    emb, recall_k, recall_threshold, category, region
                )
                if hits:
                    result_lists.append(hits)
            except Exception as e:
                logger.warning(f"查询 '{q[:20]}...' 召回失败，跳过: {e}")

        # HyDE 作为额外一路（用假设答案的向量检索）
        if use_hyde and settings.HYDE_ENABLED:
            try:
                hyde_text = self.query_transform.hyde(question)
                hyde_emb = self.embedding_service.embed_text(hyde_text)
                hyde_hits = self._search_by_embedding(
                    hyde_emb, recall_k, recall_threshold, category, region
                )
                if hyde_hits:
                    result_lists.append(hyde_hits)
            except Exception as e:
                logger.warning(f"HyDE 召回失败，跳过: {e}")

        if not result_lists:
            logger.info("高级检索: 所有召回路均为空")
            return []

        # ---------- 第 3 步: RRF 融合多路结果 ----------
        if len(result_lists) == 1:
            fused = result_lists[0]
        else:
            fused = self.query_transform.reciprocal_rank_fusion(result_lists)

        # rerank 之前保留较多候选（取 recall_k 个进精排）
        candidates = fused[:recall_k]

        # ---------- 第 4 步: Rerank 精排 ----------
        if use_rerank and settings.RERANK_ENABLED:
            reranked = self.rerank_service.rerank(question, candidates, top_n=top_k)
            # rerank 成功时按 rerank_score 过滤；降级时按原相似度过滤
            final = reranked[:top_k]
        else:
            final = candidates[:top_k]

        # ---------- 第 5 步: 阈值过滤 ----------
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else settings.SIMILARITY_THRESHOLD
        )
        # rerank 后用 rerank_score 过滤（量纲不同，用独立阈值）；
        # 否则用向量 similarity 过滤
        filtered = []
        for d in final:
            if "rerank_score" in d:
                if d["rerank_score"] >= settings.RERANK_THRESHOLD:
                    filtered.append(d)
            elif d.get("similarity", 0) >= threshold:
                filtered.append(d)

        logger.info(
            f"高级检索完成: {len(queries)} 路查询 + HyDE → "
            f"融合 {len(fused)} 候选 → 精排返回 {len(filtered)} 条"
        )
        return filtered

    def search_by_regions(
        self,
        question: str,
        regions: list[str],
        top_k_per_region: int = 3,
        similarity_threshold: float = 0.6,
    ) -> dict[str, list[dict]]:
        """按多个地区分别检索 - 用于对比问答

        【为什么不能一次性检索】
        如果合并检索，相关性高的几个地区可能挤掉其他地区，导致对比不全面。
        分地区独立检索保证每个地区都有 chunk 进入对比。

        返回: {region_code: [chunk1, chunk2, ...]}
        """
        results: dict[str, list[dict]] = {}
        for region in regions:
            normalized = normalize_region(region)
            if not normalized:
                logger.warning(f"未识别的地区: {region}")
                continue
            try:
                # 每个地区独立做一次检索
                region_results = self.search(
                    question=question,
                    top_k=top_k_per_region,
                    similarity_threshold=similarity_threshold,
                    region=normalized,
                )
                results[normalized] = region_results
            except Exception as e:
                logger.error(f"检索 {normalized} 失败: {e}")
                results[normalized] = []
        return results

    def _vector_search(
        self,
        query_embedding: list[float],
        top_k: int,
        similarity_threshold: float,
        category: str | None = None,
        region: str | None = None,
    ) -> list[dict]:
        """执行 PgVector 余弦相似度检索（核心 SQL）

        关键 SQL 解读:
        - c.embedding <=> CAST(:embedding AS vector)
            → <=> 是 pgvector 的余弦距离操作符
            → 距离越小越相似（0 = 完全相同，2 = 完全相反）
        - 1 - distance 转成相似度（[0, 1]，越大越好）
        - ORDER BY embedding <=> ... 让索引生效（必须按距离排序）
        - LIMIT :limit 只返回 top_k
        """
        # 把 Python list 转成 PgVector 字符串格式: "[0.1,0.2,...]"
        embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

        sql = """
            SELECT
                c.id AS chunk_id,
                c.document_id,
                c.chunk_index,
                c.content,
                d.title AS document_title,
                d.category,
                d.region,
                d.department,
                d.publish_date,
                1 - (c.embedding <=> CAST(:embedding AS vector)) AS similarity
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.embedding IS NOT NULL
              AND d.status = 'completed'
              AND (1 - (c.embedding <=> CAST(:embedding AS vector))) >= :threshold
        """

        # 用 :param 参数化查询，防止 SQL 注入
        params: dict = {"embedding": embedding_str, "threshold": similarity_threshold}

        # 动态拼 WHERE 条件（按需过滤分类/地区）
        if category:
            sql += " AND d.category = :category"
            params["category"] = category

        if region:
            normalized = normalize_region(region)
            if normalized:
                sql += " AND d.region = :region"
                params["region"] = normalized

        # 排序必须用 <=> 而不是 1-<=>，否则索引失效
        sql += """
            ORDER BY c.embedding <=> CAST(:embedding AS vector)
            LIMIT :limit
        """
        params["limit"] = top_k

        rows = self.db.execute(text(sql), params).fetchall()

        # 转成 dict 列表，方便上层使用
        results = []
        for row in rows:
            results.append(
                {
                    "chunk_id": row.chunk_id,
                    "document_id": row.document_id,
                    "chunk_index": row.chunk_index,
                    "content": row.content,
                    "document_title": row.document_title,
                    "category": row.category,
                    "region": row.region,
                    "department": row.department,
                    "publish_date": row.publish_date,
                    "similarity": float(row.similarity),
                }
            )

        return results

    def hybrid_search(
        self,
        question: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        category: str | None = None,
        region: str | None = None,
        keyword_weight: float = 0.3,
    ) -> list[dict]:
        """混合检索 - 向量检索 + 关键词检索

        【为什么需要混合】
        - 纯向量: 语义相似但可能错过精确匹配（"户口"和"户籍"语义相近但词不同）
        - 纯关键词: 精确但忽略语义（"如何落户" vs "落户条件"）
        - 混合: 语义召回基础上，关键词命中加分

        keyword_weight 控制关键词权重，默认 0.3 表示语义占 70%、关键词占 30%
        """
        top_k = top_k or settings.TOP_K

        # 召回数量翻倍（×2），让混合排序后还有足够候选
        vector_results = self.search(
            question,
            top_k=top_k * 2,
            similarity_threshold=0.0,  # 这里不过滤，统一在合并后过滤
            category=category,
            region=region,
        )

        keyword_results = self._keyword_search(question, top_k * 2, category, region)

        merged = self._merge_results(
            vector_results, keyword_results, keyword_weight=keyword_weight
        )

        # 合并后再按阈值过滤
        threshold = similarity_threshold or settings.SIMILARITY_THRESHOLD
        merged = [r for r in merged if r["similarity"] >= threshold]

        return merged[:top_k]

    def _keyword_search(
        self,
        question: str,
        limit: int,
        category: str | None = None,
        region: str | None = None,
    ) -> list[dict]:
        """关键词检索 - 基于 PostgreSQL 全文索引

        ts_rank() 计算文档与查询的相关性分数（不是相似度，但越大越相关）
        plainto_tsquery() 把用户输入转成 tsquery（自动处理空格、词形）
        """
        sql = """
            SELECT
                c.id AS chunk_id,
                c.document_id,
                c.chunk_index,
                c.content,
                d.title AS document_title,
                d.category,
                d.region,
                d.department,
                d.publish_date,
                ts_rank(to_tsvector('simple', c.content), plainto_tsquery('simple', :query)) AS rank
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE d.status = 'completed'
              AND to_tsvector('simple', c.content) @@ plainto_tsquery('simple', :query)
        """
        params: dict = {"query": question, "limit": limit}

        if category:
            sql += " AND d.category = :category"
            params["category"] = category

        if region:
            normalized = normalize_region(region)
            if normalized:
                sql += " AND d.region = :region"
                params["region"] = normalized

        sql += " ORDER BY rank DESC LIMIT :limit"

        try:
            rows = self.db.execute(text(sql), params).fetchall()
            return [
                {
                    "chunk_id": row.chunk_id,
                    "document_id": row.document_id,
                    "chunk_index": row.chunk_index,
                    "content": row.content,
                    "document_title": row.document_title,
                    "category": row.category,
                    "region": row.region,
                    "department": row.department,
                    "publish_date": row.publish_date,
                    "similarity": float(row.rank),
                }
                for row in rows
            ]
        except Exception as e:
            # 关键词检索失败时降级（只用向量结果），不阻塞用户
            logger.warning(f"关键词检索失败，跳过: {e}")
            return []

    @staticmethod
    def _merge_results(
        vector_results: list[dict],
        keyword_results: list[dict],
        keyword_weight: float = 0.3,
    ) -> list[dict]:
        """合并两路检索结果

        策略:
        - 同一 chunk_id 的两路分数加权求和
        - 关键词分数先归一化（除以最大值），再乘权重
        - 最后按总分降序排
        """
        merged: dict[int, dict] = {}
        vector_weight = 1.0 - keyword_weight

        # 第一路: 向量检索结果，分数 × 向量权重
        for r in vector_results:
            chunk_id = r["chunk_id"]
            merged[chunk_id] = {**r, "similarity": r["similarity"] * vector_weight}

        # 第二路: 关键词检索结果归一化后加分
        max_keyword = max((r["similarity"] for r in keyword_results), default=1.0)
        for r in keyword_results:
            chunk_id = r["chunk_id"]
            normalized_score = (r["similarity"] / max_keyword) * keyword_weight if max_keyword > 0 else 0
            if chunk_id in merged:
                # 同时被两路命中: 分数累加
                merged[chunk_id]["similarity"] += normalized_score
            else:
                # 只被关键词命中: 单独加入
                merged[chunk_id] = {**r, "similarity": normalized_score}

        # 按总分降序
        results = sorted(merged.values(), key=lambda x: x["similarity"], reverse=True)
        return results
