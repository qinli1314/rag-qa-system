"""
问答服务 - RAG 问答流程的最终编排者

【在 RAG 中的位置】
本模块是用户视角的"入口"，编排 retrieval + llm + 日志:

    用户问题
       ↓
    [QAService.answer] ─────────┐
       ↓                         │
    RetrievalService.search   ──→ chunks
       ↓
    LLMService.generate(question, chunks) ──→ answer
       ↓
    记录 QueryLog
       ↓
    返回给用户

【两种模式】
- answer():        单地区/全局问答（一次检索 + 一次生成）
- compare():       跨地区对比（多次检索分组 + 一次对比生成）
- answer_stream(): 流式问答（生成时逐字返回）

【为什么单独提取 _to_source_ref】
单地区和对比两种模式都要把 chunk dict 转成 SourceReference 对象，
抽出来避免重复代码。
"""
import time
from typing import AsyncGenerator

from sqlalchemy.orm import Session

from app.core.logger import logger
from app.core.regions import get_region_name
from app.models.database import QueryLog
from app.models.schemas import (
    CompareRequest,
    CompareResponse,
    QueryRequest,
    QueryResponse,
    RegionAnswer,
    SourceReference,
)
from app.services.cache_service import SemanticCacheService
from app.services.evaluation_service import get_evaluation_service
from app.services.llm_service import get_llm_service
from app.services.retrieval_service import RetrievalService


def _to_source_ref(c: dict) -> SourceReference:
    """检索结果 dict → API 响应的 SourceReference 对象

    chunk_content 截取前 200 字（完整内容用户可点 chunk_id 查询，避免响应过大）
    """
    return SourceReference(
        document_id=c["document_id"],
        document_title=c["document_title"],
        chunk_id=c["chunk_id"],
        chunk_content=c["content"][:200],
        similarity=round(c["similarity"], 4),
        rerank_score=c.get("rerank_score"),
        region=c.get("region"),
        region_name=get_region_name(c.get("region")),
        department=c.get("department"),
        publish_date=c.get("publish_date"),
    )


class QAService:
    """问答服务 - 核心 RAG 编排器"""

    def __init__(self, db: Session):
        self.db = db
        self.retrieval_service = RetrievalService(db)
        self.llm_service = get_llm_service()
        self.cache_service = SemanticCacheService(db)

    def answer(self, request: QueryRequest) -> QueryResponse:
        """完整 RAG 问答流程 - 单地区/全局

        流程:
        0. 语义缓存查询（命中则直接返回，省检索 + 生成）
        1. 向量检索（或高级检索）召回 top_k 个相关 chunk
        2. 检索为空 → 友好提示用户（不调用 LLM 浪费 token）
        3. 检索非空 → LLM 基于 chunk 生成回答
        4. 可选: 幻觉检测（答案是否有据可依）
        5. 写入语义缓存 + 记录 QueryLog
        """
        start_time = time.time()
        logger.info(
            f"接收问题: {request.question} "
            f"(region={request.region}, advanced={request.use_advanced})"
        )

        # === 第 0 步: 语义缓存 ===
        if request.use_cache:
            cached = self.cache_service.lookup(request.question, request.region)
            if cached:
                response_time = time.time() - start_time
                return QueryResponse(
                    question=request.question,
                    answer=cached["answer"],
                    sources=[
                        SourceReference(**s)
                        for s in cached["sources"]
                        if isinstance(s, dict)
                    ]
                    if cached.get("sources")
                    else [],
                    response_time=round(response_time, 3),
                    cached=True,
                    retrieval_mode="cache",
                )

        # === 第 1 步: 检索（基础 or 高级）===
        if request.use_advanced:
            retrieved_chunks = self.retrieval_service.advanced_search(
                question=request.question,
                top_k=request.top_k,
                similarity_threshold=request.similarity_threshold,
                category=request.category,
                region=request.region,
            )
            retrieval_mode = "advanced"
        else:
            retrieved_chunks = self.retrieval_service.search(
                question=request.question,
                top_k=request.top_k,
                similarity_threshold=request.similarity_threshold,
                category=request.category,
                region=request.region,
            )
            retrieval_mode = "basic"

        groundedness = None
        if not retrieved_chunks:
            answer_text = (
                "根据现有资料，未能找到与您问题相关的内容。\n"
                "建议您：\n"
                "1. 尝试使用其他关键词重新提问\n"
                "2. 检查所选地区/分类是否正确\n"
                "3. 联系相关部门获取最新信息"
            )
            sources = []
        else:
            answer_text = self.llm_service.generate(
                question=request.question,
                context_chunks=retrieved_chunks,
            )
            sources = [_to_source_ref(c) for c in retrieved_chunks]

            # === 第 4 步: 可选幻觉检测 ===
            if request.check_groundedness:
                try:
                    contexts = [c["content"] for c in retrieved_chunks]
                    groundedness = get_evaluation_service().check_groundedness(
                        answer_text, contexts
                    )
                except Exception as e:
                    logger.warning(f"幻觉检测失败，跳过: {e}")

        response_time = time.time() - start_time

        query_log = self._log_query(
            request, answer_text, retrieved_chunks, response_time
        )

        # === 第 5 步: 写缓存（仅检索到内容时缓存）===
        if request.use_cache and retrieved_chunks:
            cache_sources = [s.model_dump() for s in sources]
            self.cache_service.store(
                request.question, answer_text, request.region, cache_sources
            )

        logger.info(f"问答完成: 耗时 {response_time:.2f}s, mode={retrieval_mode}")

        return QueryResponse(
            question=request.question,
            answer=answer_text,
            sources=sources,
            response_time=round(response_time, 3),
            query_id=query_log.id if query_log else None,
            cached=False,
            retrieval_mode=retrieval_mode,
            groundedness=groundedness,
        )

    def compare(self, request: CompareRequest) -> CompareResponse:
        """跨地区对比问答

        与 answer() 区别:
        - 检索: 对每个地区独立检索（search_by_regions），保证各地区都有 chunks
        - 生成: 用 generate_compare（不同的 system prompt + 分组 context）
        - 响应: 多了 region_results 字段，前端可分地区展示来源
        """
        start_time = time.time()
        logger.info(
            f"对比问答: {request.question}, regions={request.regions}"
        )

        if len(request.regions) < 2:
            raise ValueError("对比问答至少需要 2 个地区")

        # 关键: 各地区独立检索（不混在一起，避免某些地区被挤掉）
        region_chunks = self.retrieval_service.search_by_regions(
            question=request.question,
            regions=request.regions,
            top_k_per_region=request.top_k,
            similarity_threshold=request.similarity_threshold,
        )

        total_chunks = sum(len(v) for v in region_chunks.values())
        if total_chunks == 0:
            answer_text = (
                "根据现有资料，未能找到所选地区的相关政策。\n"
                "建议：\n"
                "1. 调低相似度阈值（如 0.5）\n"
                "2. 尝试更换关键词\n"
                "3. 确认对应地区已导入文档"
            )
            region_results = [
                RegionAnswer(
                    region=r,
                    region_name=get_region_name(r) or r,
                    sources=[],
                )
                for r in request.regions
            ]
        else:
            answer_text = self.llm_service.generate_compare(
                question=request.question,
                region_chunks=region_chunks,
            )
            region_results = [
                RegionAnswer(
                    region=r,
                    region_name=get_region_name(r) or r,
                    sources=[_to_source_ref(c) for c in region_chunks.get(r, [])],
                )
                for r in request.regions
            ]

        response_time = time.time() - start_time

        all_chunks = [c for chunks in region_chunks.values() for c in chunks]
        query_log = self._log_compare_query(
            request, answer_text, all_chunks, response_time
        )

        logger.info(f"对比问答完成: 耗时 {response_time:.2f}s")

        return CompareResponse(
            question=request.question,
            regions=request.regions,
            answer=answer_text,
            region_results=region_results,
            response_time=round(response_time, 3),
            query_id=query_log.id if query_log else None,
        )

    async def answer_stream(
        self, request: QueryRequest
    ) -> AsyncGenerator[dict, None]:
        """流式问答"""
        start_time = time.time()
        logger.info(f"流式问答: {request.question}")

        retrieved_chunks = self.retrieval_service.search(
            question=request.question,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            category=request.category,
            region=request.region,
        )

        sources = [
            {
                "document_id": c["document_id"],
                "document_title": c["document_title"],
                "chunk_id": c["chunk_id"],
                "similarity": round(c["similarity"], 4),
                "region": c.get("region"),
                "region_name": get_region_name(c.get("region")),
                "department": c.get("department"),
            }
            for c in retrieved_chunks
        ]

        yield {"type": "sources", "data": sources}

        if not retrieved_chunks:
            yield {"type": "answer", "data": "根据现有资料，未能找到相关内容。"}
            yield {"type": "done", "data": {"response_time": time.time() - start_time}}
            return

        full_answer = ""
        async for chunk in self.llm_service.generate_stream(
            question=request.question,
            context_chunks=retrieved_chunks,
        ):
            full_answer += chunk
            yield {"type": "answer", "data": chunk}

        response_time = time.time() - start_time
        self._log_query(request, full_answer, retrieved_chunks, response_time)

        yield {"type": "done", "data": {"response_time": round(response_time, 3)}}

    def _log_query(
        self,
        request: QueryRequest,
        answer: str,
        chunks: list[dict],
        response_time: float,
    ) -> QueryLog | None:
        """记录问答日志"""
        try:
            query_log = QueryLog(
                question=request.question,
                answer=answer,
                retrieved_chunks=[c["chunk_id"] for c in chunks],
                similarity_scores=[round(c["similarity"], 4) for c in chunks],
                response_time=response_time,
                user_id=request.user_id,
            )
            self.db.add(query_log)
            self.db.commit()
            self.db.refresh(query_log)
            return query_log
        except Exception as e:
            logger.error(f"记录问答日志失败: {e}")
            self.db.rollback()
            return None

    def _log_compare_query(
        self,
        request: CompareRequest,
        answer: str,
        chunks: list[dict],
        response_time: float,
    ) -> QueryLog | None:
        """记录对比问答日志"""
        try:
            tagged_question = f"[对比 {','.join(request.regions)}] {request.question}"
            query_log = QueryLog(
                question=tagged_question,
                answer=answer,
                retrieved_chunks=[c["chunk_id"] for c in chunks],
                similarity_scores=[round(c["similarity"], 4) for c in chunks],
                response_time=response_time,
                user_id=request.user_id,
            )
            self.db.add(query_log)
            self.db.commit()
            self.db.refresh(query_log)
            return query_log
        except Exception as e:
            logger.error(f"记录对比问答日志失败: {e}")
            self.db.rollback()
            return None

    def submit_feedback(self, query_id: int, feedback: str) -> bool:
        """提交用户反馈 (good/bad)"""
        if feedback not in {"good", "bad"}:
            return False

        query_log = self.db.query(QueryLog).filter(QueryLog.id == query_id).first()
        if not query_log:
            return False

        query_log.feedback = feedback
        self.db.commit()
        return True
