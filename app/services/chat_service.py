"""
多轮对话服务 - 带记忆的 RAG 对话

【单轮问答 vs 多轮对话】
- 单轮（QAService.answer）: 每个问题独立，无上下文
- 多轮（本模块）: 记住对话历史，支持指代和省略

【核心难点: 指代消解（Coreference Resolution）】
多轮对话里用户会大量省略和指代:
    用户: 天津的落户条件是什么？
    助手: （回答天津落户条件...）
    用户: 那雄安呢？        ← "那雄安呢" 单独拿去检索毫无意义

如果直接用 "那雄安呢" 去做向量检索，根本检索不到东西。
解决方案: 先用 LLM 结合历史，把它改写成一个完整独立的问题:
    "那雄安呢" + 历史 → "雄安新区的落户条件是什么？"
然后用这个改写后的独立问题去检索，召回就准了。

这一步叫 "history-aware query rewriting / condensing"，
是 LangChain ConversationalRetrievalChain 等框架的标准做法，本模块手写实现。

【完整流程】
    用户新问题 + 对话历史
        ↓
    [指代消解改写] → 独立问题（standalone question）
        ↓
    [检索] 用独立问题检索 chunks
        ↓
    [生成] 历史 + chunks + 新问题 → 回答
        ↓
    [存储] 落库 user 消息和 assistant 消息
"""
import time
import uuid

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logger import logger
from app.core.regions import get_region_name
from app.models.database import ChatMessage, ChatSession
from app.services.llm_service import SYSTEM_PROMPT, get_llm_service
from app.services.retrieval_service import RetrievalService

# 指代消解改写 prompt: 把"依赖上下文的追问"改写成"独立完整的问题"
CONDENSE_PROMPT = """给定下面的对话历史和用户的最新提问，请把最新提问改写成一个**完整、独立、不依赖上下文**的问题。

要求：
- 补全最新提问中省略或指代的内容（如"那雄安呢"应结合历史补全为完整问题）
- 如果最新提问本身已经完整、不依赖历史，则原样返回
- 只输出改写后的问题本身，不要任何解释、前缀或引号

【对话历史】
{history}

【最新提问】
{question}

【改写后的独立问题】"""


# 多轮回答 prompt: 在标准 RAG system prompt 基础上，强调可参考历史
CHAT_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + "\n\n本次为多轮对话，你可以参考前面的对话历史理解用户意图，"
    "但回答内容仍必须严格基于本轮提供的【参考资料】，不得编造。"
)

CHAT_USER_PROMPT_TEMPLATE = """请结合对话历史，根据以下参考资料回答用户的最新问题。

【参考资料】
{context}

【最新问题】
{question}

【回答】"""


class ChatService:
    """多轮对话服务（带记忆 + 指代消解）"""

    # 改写和生成时，最多回看多少轮历史（控制 token 成本）
    MAX_HISTORY_TURNS = 6

    def __init__(self, db: Session):
        self.db = db
        self.retrieval_service = RetrievalService(db)
        self.llm_service = get_llm_service()

    # ───────────────────────── 会话管理 ─────────────────────────

    def create_session(
        self, user_id: str | None = None, region: str | None = None
    ) -> ChatSession:
        """新建一个对话会话，返回带 session_id 的记录"""
        session = ChatSession(
            session_id=uuid.uuid4().hex,
            user_id=user_id,
            region=region,
        )
        self.db.add(session)
        self.db.commit()
        self.db.refresh(session)
        logger.info(f"创建会话: {session.session_id}")
        return session

    def get_session(self, session_id: str) -> ChatSession | None:
        """按 session_id（UUID）获取会话"""
        return (
            self.db.query(ChatSession)
            .filter(ChatSession.session_id == session_id)
            .first()
        )

    def get_history(self, session: ChatSession, limit: int | None = None) -> list[dict]:
        """读取会话历史消息（按时间正序）

        返回 [{"role": "user"/"assistant", "content": "..."}]，
        limit 控制只取最近 N 条（默认全部）。
        """
        messages = session.messages  # relationship 已按 created_at 排序
        if limit:
            messages = messages[-limit:]
        return [{"role": m.role, "content": m.content} for m in messages]

    # ───────────────────────── 核心对话 ─────────────────────────

    def chat(
        self,
        question: str,
        session_id: str | None = None,
        user_id: str | None = None,
        region: str | None = None,
        top_k: int | None = None,
        use_advanced: bool = False,
    ) -> dict:
        """多轮对话主入口

        流程:
        1. 找到或新建会话
        2. 取历史 → 指代消解改写成独立问题
        3. 用独立问题检索
        4. 历史 + chunks + 问题 → 生成回答
        5. 落库 user / assistant 两条消息

        返回 dict（路由层转 schema）。
        """
        start_time = time.time()
        top_k = top_k or settings.TOP_K

        # === 1. 会话 ===
        if session_id:
            session = self.get_session(session_id)
            if not session:
                raise ValueError(f"会话不存在: {session_id}")
        else:
            session = self.create_session(user_id=user_id, region=region)

        # 会话级默认地区（单条请求可覆盖）
        effective_region = region or session.region

        # === 2. 指代消解改写 ===
        history = self.get_history(session, limit=self.MAX_HISTORY_TURNS)
        standalone_question = self._condense_question(question, history)

        # === 3. 检索（用改写后的独立问题）===
        if use_advanced:
            chunks = self.retrieval_service.advanced_search(
                question=standalone_question,
                top_k=top_k,
                region=effective_region,
            )
        else:
            chunks = self.retrieval_service.search(
                question=standalone_question,
                top_k=top_k,
                region=effective_region,
            )

        # === 4. 生成 ===
        if not chunks:
            answer = "根据现有资料，未能找到与您问题相关的内容。建议换个问法或确认所选地区。"
            sources = []
        else:
            answer = self._generate_with_history(
                standalone_question, chunks, history
            )
            sources = [
                {
                    "document_id": c["document_id"],
                    "document_title": c["document_title"],
                    "chunk_id": c["chunk_id"],
                    "similarity": round(c.get("similarity", 0), 4),
                    "rerank_score": c.get("rerank_score"),
                    "region": c.get("region"),
                    "region_name": get_region_name(c.get("region")),
                }
                for c in chunks
            ]

        response_time = time.time() - start_time

        # === 5. 落库 ===
        self._save_messages(
            session, question, answer, standalone_question, sources, response_time
        )

        logger.info(
            f"多轮对话完成: session={session.session_id}, "
            f"改写='{standalone_question[:30]}...', 耗时 {response_time:.2f}s"
        )

        return {
            "session_id": session.session_id,
            "question": question,
            "rewritten_query": standalone_question,
            "answer": answer,
            "sources": sources,
            "response_time": round(response_time, 3),
        }

    def _condense_question(self, question: str, history: list[dict]) -> str:
        """指代消解: 结合历史把追问改写成独立问题

        无历史（首轮）时直接返回原问题，省一次 LLM 调用。
        改写失败时降级返回原问题。
        """
        if not history:
            return question

        history_text = self._format_history(history)
        prompt = CONDENSE_PROMPT.format(history=history_text, question=question)

        try:
            client = self.llm_service.client
            resp = client.chat.completions.create(
                model=self.llm_service.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,  # 改写要确定，不要发挥
                max_tokens=200,
            )
            rewritten = (resp.choices[0].message.content or "").strip()
            # 去掉 LLM 偶尔加的引号
            rewritten = rewritten.strip('"""\'')
            return rewritten or question
        except Exception as e:
            logger.warning(f"指代消解改写失败，降级用原问题: {e}")
            return question

    def _generate_with_history(
        self, question: str, chunks: list[dict], history: list[dict]
    ) -> str:
        """带历史的回答生成

        messages 结构:
            [system, <历史对话...>, user(参考资料+最新问题)]
        把历史作为真实的多轮 message 传入，让模型自然理解上下文。
        """
        context = self.llm_service.build_context(chunks)
        user_prompt = CHAT_USER_PROMPT_TEMPLATE.format(
            context=context, question=question
        )

        messages = [{"role": "system", "content": CHAT_SYSTEM_PROMPT}]
        # 注入历史（限制轮数）
        messages.extend(history[-self.MAX_HISTORY_TURNS :])
        messages.append({"role": "user", "content": user_prompt})

        try:
            resp = self.llm_service.client.chat.completions.create(
                model=self.llm_service.model,
                messages=messages,
                temperature=0.3,
                max_tokens=2000,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"多轮生成失败: {e}")
            from app.core.exceptions import LLMError

            raise LLMError(f"对话生成失败: {e}")

    def _save_messages(
        self,
        session: ChatSession,
        question: str,
        answer: str,
        rewritten: str,
        sources: list[dict],
        response_time: float,
    ) -> None:
        """把本轮 user / assistant 两条消息落库"""
        try:
            user_msg = ChatMessage(
                session_pk=session.id, role="user", content=question
            )
            assistant_msg = ChatMessage(
                session_pk=session.id,
                role="assistant",
                content=answer,
                rewritten_query=rewritten,
                sources=sources,
                response_time=response_time,
            )
            self.db.add(user_msg)
            self.db.add(assistant_msg)

            # 首轮提问作为会话标题
            if not session.title:
                session.title = question[:50]

            self.db.commit()
        except Exception as e:
            logger.error(f"保存对话消息失败: {e}")
            self.db.rollback()

    @staticmethod
    def _format_history(history: list[dict]) -> str:
        """把历史消息格式化成文本（喂给改写 prompt）"""
        lines = []
        for m in history:
            role = "用户" if m["role"] == "user" else "助手"
            lines.append(f"{role}：{m['content']}")
        return "\n".join(lines)
