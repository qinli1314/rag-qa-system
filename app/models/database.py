"""
数据库 ORM 模型 - 三张核心表

【表关系】
documents (文档) ──── 1:N ──── document_chunks (文档分块)
                                      │
                                      └── embedding 字段存储 1024 维向量
query_logs (问答日志) ── 独立表，记录用户提问和检索情况

【为什么分两张表存文档】
- documents: 一份文件的元信息（标题、作者、地区等）
- document_chunks: 切分后的小块，每块独立做向量检索
- 一份长文档会切成几十个 chunk，分开存便于按 chunk 检索

【向量字段说明】
embedding 是 pgvector 扩展提供的特殊类型，存储浮点数组。
配合 ivfflat 索引可以做近似最近邻搜索（ANN），速度比逐个比对快几个数量级。
"""
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.config import settings
from app.db.database import Base


class Document(Base):
    """文档主表 - 存储原始文档的元信息"""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    title: Mapped[str] = mapped_column(String(512), nullable=False, comment="文档标题")
    file_name: Mapped[str] = mapped_column(String(512), nullable=False, comment="原始文件名")
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False, comment="服务器存储路径")
    file_type: Mapped[str] = mapped_column(String(32), nullable=False, comment="文件类型: pdf/docx/txt/md")
    file_size: Mapped[int] = mapped_column(Integer, default=0, comment="文件大小(字节)")

    # 三个分类维度: 地区 / 业务分类 / 发布部门
    category: Mapped[str | None] = mapped_column(String(128), nullable=True, comment="文档分类")
    region: Mapped[str | None] = mapped_column(
        String(32), nullable=True, comment="地区代码: beijing/tianjin/xiongan/shijiazhuang"
    )
    department: Mapped[str | None] = mapped_column(String(256), nullable=True, comment="发布部门")
    publish_date: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, comment="政策发布日期")

    content: Mapped[str | None] = mapped_column(Text, nullable=True, comment="完整原文")
    summary: Mapped[str | None] = mapped_column(Text, nullable=True, comment="文档摘要(可选,LLM 生成)")
    # JSON 类型存任意键值: 比如 {"author": "...", "version": "...", "url": "..."}
    doc_metadata: Mapped[dict | None] = mapped_column(JSON, nullable=True, comment="扩展元数据")

    # 处理状态: pending(待处理) / processing(处理中) / completed(完成) / failed(失败)
    # 用于异步处理: 上传后立刻返回 pending，后台慢慢做向量化
    status: Mapped[str] = mapped_column(String(32), default="pending", comment="处理状态")
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, comment="切分后的块数")

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    # 一对多关系: 删除文档时级联删除所有分块（cascade="all, delete-orphan"）
    chunks: Mapped[list["DocumentChunk"]] = relationship(
        "DocumentChunk", back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        # 为常用筛选字段建索引，加快 WHERE 查询
        Index("idx_documents_category", "category"),
        Index("idx_documents_region", "region"),
        Index("idx_documents_status", "status"),
        Index("idx_documents_created_at", "created_at"),
    )


class DocumentChunk(Base):
    """文档分块表 - 这是检索的最小单位

    每个 chunk 是文档切分出的一段（约 500 字），独立存储其向量。
    检索时直接对 chunk 做相似度匹配，再回链到所属 document。
    """

    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),  # 删除文档自动删除分块
        nullable=False,
    )

    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, comment="块序号 0/1/2...")
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="分块文本内容")
    content_length: Mapped[int] = mapped_column(Integer, default=0, comment="字符数")

    # 核心字段: pgvector 类型，存储 1024 维浮点向量
    # Vector(1024) 等价于 PostgreSQL 的 vector(1024) 类型
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(settings.VECTOR_DIMENSION), nullable=True, comment="1024 维向量"
    )

    chunk_metadata: Mapped[dict | None] = mapped_column(JSON, nullable=True, comment="块级元数据")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    document: Mapped["Document"] = relationship("Document", back_populates="chunks")

    __table_args__ = (
        Index("idx_chunks_document_id", "document_id"),
        # ★ 向量索引（核心性能优化）
        # ivfflat: 倒排文件 + 平面量化，是 pgvector 的近似最近邻索引
        # lists=100: 把向量分成 100 个簇，查询时只扫描相关簇，速度提升 10-100 倍
        # vector_cosine_ops: 用余弦距离（适合文本语义相似度）
        Index(
            "idx_chunks_embedding",
            "embedding",
            postgresql_using="ivfflat",
            postgresql_with={"lists": 100},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class QueryLog(Base):
    """问答日志表 - 记录每次用户提问

    用途:
    1. 数据分析: 用户最关心什么问题
    2. 效果评估: 哪些问题检索/回答不好
    3. 反馈机制: 用户标记 good/bad 后可用于后续训练
    """

    __tablename__ = "query_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(Text, nullable=False, comment="用户提问")
    answer: Mapped[str | None] = mapped_column(Text, nullable=True, comment="系统回答")

    # JSON 数组: 检索召回了哪些 chunk_id（用于复盘）
    retrieved_chunks: Mapped[list | None] = mapped_column(JSON, nullable=True)
    similarity_scores: Mapped[list | None] = mapped_column(JSON, nullable=True, comment="对应相似度")

    response_time: Mapped[float | None] = mapped_column(comment="响应耗时(秒)")
    user_id: Mapped[str | None] = mapped_column(String(128), nullable=True, comment="用户标识")
    feedback: Mapped[str | None] = mapped_column(String(32), nullable=True, comment="反馈: good/bad")

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    __table_args__ = (
        Index("idx_query_logs_user_id", "user_id"),
        Index("idx_query_logs_created_at", "created_at"),
    )


class ChatSession(Base):
    """多轮对话会话表 - 一次连续的对话

    【为什么需要会话】
    单轮问答（QueryLog）每条独立，没有上下文。
    多轮对话要把同一会话的历史串起来，支持指代消解（"那雄安呢"）。

    一个 session 下挂多条 message，按时间顺序构成对话历史。
    """

    __tablename__ = "chat_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 对外用的会话标识（UUID），前端持有它来续接对话
    session_id: Mapped[str] = mapped_column(
        String(64), nullable=False, unique=True, comment="会话 UUID"
    )
    title: Mapped[str | None] = mapped_column(
        String(256), nullable=True, comment="会话标题（取首个问题）"
    )
    user_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    region: Mapped[str | None] = mapped_column(
        String(32), nullable=True, comment="会话默认地区（可选）"
    )

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    messages: Mapped[list["ChatMessage"]] = relationship(
        "ChatMessage",
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ChatMessage.created_at",
    )

    __table_args__ = (
        Index("idx_chat_sessions_session_id", "session_id"),
        Index("idx_chat_sessions_user_id", "user_id"),
    )


class ChatMessage(Base):
    """对话消息表 - 会话中的单条消息（user 或 assistant）

    role:
    - "user":      用户提问
    - "assistant": 系统回答

    对 assistant 消息，额外存检索来源和改写后的查询，便于复盘和前端展示。
    """

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_pk: Mapped[int] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False
    )

    role: Mapped[str] = mapped_column(String(16), nullable=False, comment="user/assistant")
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="消息内容")

    # assistant 消息专用: 指代消解改写后的独立问题
    rewritten_query: Mapped[str | None] = mapped_column(Text, nullable=True)
    # 检索来源（chunk_id 列表 + 标题），JSON 存储
    sources: Mapped[list | None] = mapped_column(JSON, nullable=True)
    response_time: Mapped[float | None] = mapped_column(nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    session: Mapped["ChatSession"] = relationship(
        "ChatSession", back_populates="messages"
    )

    __table_args__ = (Index("idx_chat_messages_session_pk", "session_pk"),)


class SemanticCache(Base):
    """语义缓存表 - 用"问题向量"做缓存键

    【为什么不用普通 KV 缓存】
    传统缓存要求 key 完全相同才命中。但用户问法千变万化:
        "天津怎么落户" / "如何在天津落户" / "天津落户的方法"
    字面不同，语义相同，普通缓存全部 miss。

    语义缓存: 把问题向量化，新问题与缓存问题的向量相似度 ≥ 阈值就命中，
    直接返回历史答案，省去检索 + LLM 生成（省 token、降延迟）。

    【向量列复用 pgvector】
    和 document_chunks 一样用 Vector 类型，相似度匹配同样走 <=> 余弦距离。
    """

    __tablename__ = "semantic_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(Text, nullable=False, comment="原始问题")
    answer: Mapped[str] = mapped_column(Text, nullable=False, comment="缓存的答案")
    # 问题的向量（用于语义相似度匹配）
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(settings.VECTOR_DIMENSION), nullable=True, comment="问题向量"
    )
    # 缓存作用域: 不同 region 的同一问法答案不同，要分开缓存
    region: Mapped[str | None] = mapped_column(String(32), nullable=True)
    sources: Mapped[list | None] = mapped_column(JSON, nullable=True, comment="来源快照")

    hit_count: Mapped[int] = mapped_column(Integer, default=0, comment="命中次数")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    __table_args__ = (
        Index("idx_semantic_cache_region", "region"),
        Index(
            "idx_semantic_cache_embedding",
            "embedding",
            postgresql_using="ivfflat",
            postgresql_with={"lists": 100},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
