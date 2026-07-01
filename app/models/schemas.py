"""
API 请求/响应 Schema 定义 (Pydantic)

【为什么用 Pydantic】
- 自动校验入参（类型、必填、范围）
- 自动生成 OpenAPI 文档（Swagger UI）
- 类型不对时自动返回 422 错误，不需要手写 if 判断
- 与 ORM 模型解耦：DB 字段可以变，API 字段稳定

【ORM 模型 vs Schema 区别】
- ORM (database.py): 描述数据库表，存储用
- Schema (本文件): 描述 API 请求/响应，传输用
- 两者通过 from_attributes=True 转换
"""
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.core.regions import normalize_region


class DocumentBase(BaseModel):
    """文档基础字段，被 Create/Response 共享"""

    title: str = Field(..., description="文档标题", max_length=512)
    category: str | None = Field(None, description="文档分类")
    region: str | None = Field(None, description="地区代码: beijing/tianjin/xiongan/shijiazhuang")
    department: str | None = Field(None, description="发布部门")

    @field_validator("region", mode="before")
    @classmethod
    def _normalize_region(cls, v):
        # 统一转码: 用户传"北京市"自动变成 "beijing"
        return normalize_region(v) if v else None


class DocumentCreate(DocumentBase):
    """创建文档时的入参"""

    file_name: str
    file_path: str
    file_type: str
    file_size: int = 0
    content: str | None = None
    publish_date: datetime | None = None
    doc_metadata: dict[str, Any] | None = None


class DocumentResponse(DocumentBase):
    """文档详情响应（继承 Base 已有的字段，再加 DB 自动生成的字段）"""

    id: int
    file_name: str
    file_type: str
    file_size: int
    status: str
    chunk_count: int
    summary: str | None = None
    publish_date: datetime | None = None
    created_at: datetime
    updated_at: datetime

    class Config:
        # 允许从 ORM 对象直接构造（自动读取属性，不必逐字段赋值）
        from_attributes = True


class DocumentListResponse(BaseModel):
    """分页列表响应"""

    total: int
    items: list[DocumentResponse]
    page: int = 1
    page_size: int = 20


class ChunkResponse(BaseModel):
    """单个分块响应（用于检索结果调试）"""

    id: int
    document_id: int
    chunk_index: int
    content: str
    similarity: float | None = None

    class Config:
        from_attributes = True


class QueryRequest(BaseModel):
    """单地区问答请求"""

    question: str = Field(..., description="用户问题", min_length=1, max_length=1000)
    top_k: int = Field(5, description="检索数量", ge=1, le=20)  # ge=最小值, le=最大值
    similarity_threshold: float = Field(0.7, description="相似度阈值", ge=0.0, le=1.0)
    region: str | None = Field(None, description="筛选地区: beijing/tianjin/xiongan/shijiazhuang")
    category: str | None = Field(None, description="筛选分类")
    stream: bool = Field(False, description="是否流式返回")
    use_advanced: bool = Field(
        False, description="启用高级检索（查询改写 + HyDE + 重排序）"
    )
    use_cache: bool = Field(True, description="是否使用语义缓存")
    check_groundedness: bool = Field(
        False, description="是否做幻觉检测（答案可信度评分）"
    )
    user_id: str | None = Field(None, description="用户标识")

    @field_validator("region", mode="before")
    @classmethod
    def _normalize_region(cls, v):
        return normalize_region(v) if v else None


class CompareRequest(BaseModel):
    """跨地区对比问答请求

    至少 2 个地区，最多 4 个（即覆盖京津冀全部）
    """

    question: str = Field(..., description="对比问题", min_length=1, max_length=1000)
    regions: list[str] = Field(
        ..., description="对比地区列表，至少 2 个", min_length=2, max_length=4
    )
    top_k: int = Field(3, description="每个地区检索数量", ge=1, le=10)
    # 对比模式阈值默认调低（0.6），因为对比问题往往关键词不像单地区那么聚焦
    similarity_threshold: float = Field(0.6, description="相似度阈值", ge=0.0, le=1.0)
    user_id: str | None = Field(None, description="用户标识")

    @field_validator("regions", mode="before")
    @classmethod
    def _normalize_regions(cls, v):
        if not v:
            return v
        # 批量规范化 + 去除无效值 + 去重（保持原顺序）
        normalized = [normalize_region(r) for r in v]
        normalized = [r for r in normalized if r]
        return list(dict.fromkeys(normalized))


class SourceReference(BaseModel):
    """检索结果来源（让用户知道答案出自哪份文档）"""

    document_id: int
    document_title: str
    chunk_id: int
    chunk_content: str
    similarity: float
    rerank_score: float | None = None  # 重排序分数（高级检索时有）
    region: str | None = None
    region_name: str | None = None  # 中文名（前端展示用）
    department: str | None = None
    publish_date: datetime | None = None


class QueryResponse(BaseModel):
    """单地区问答响应"""

    question: str
    answer: str
    sources: list[SourceReference] = []  # 引用的文档片段
    response_time: float
    query_id: int | None = None  # 对应 query_logs 的主键，用于反馈
    # 高级特性的可选字段（不启用时为 None，不影响原有行为）
    cached: bool = False  # 是否命中语义缓存
    retrieval_mode: str | None = None  # basic / advanced
    groundedness: dict[str, Any] | None = None  # 幻觉检测结果 {grounded, score, reason}


class RegionAnswer(BaseModel):
    """对比响应中，单个地区的检索结果"""

    region: str
    region_name: str
    sources: list[SourceReference] = []


class CompareResponse(BaseModel):
    """跨地区对比问答响应

    answer 字段是 LLM 生成的对比分析（含表格、要点）
    region_results 字段是各地区的原始检索结果（透明可追溯）
    """

    question: str
    regions: list[str]
    answer: str
    region_results: list[RegionAnswer] = []
    response_time: float
    query_id: int | None = None


class ChatRequest(BaseModel):
    """多轮对话请求

    session_id 为空 → 自动新建会话；非空 → 续接已有会话。
    """

    question: str = Field(..., description="用户问题", min_length=1, max_length=1000)
    session_id: str | None = Field(None, description="会话 ID，为空则新建会话")
    region: str | None = Field(None, description="地区筛选（可选）")
    top_k: int = Field(5, description="检索数量", ge=1, le=20)
    use_advanced: bool = Field(
        False,
        description="是否启用高级检索（改写+HyDE+rerank）。默认关闭：多轮对话已有指代消解，"
        "基础检索更快（~1s vs ~8s）且在事实型问答上更准；需要时可显式传 true 开启",
    )
    user_id: str | None = Field(None, description="用户标识")

    @field_validator("region", mode="before")
    @classmethod
    def _normalize_region(cls, v):
        return normalize_region(v) if v else None


class ChatSource(BaseModel):
    """对话回答的检索来源（含 rerank 分数）"""

    document_id: int
    document_title: str
    chunk_id: int
    similarity: float
    rerank_score: float | None = None
    region: str | None = None
    region_name: str | None = None


class ChatResponse(BaseModel):
    """多轮对话响应

    rewritten_query 暴露指代消解的结果，让用户/前端看到追问被补全成了什么。
    """

    session_id: str
    question: str
    rewritten_query: str
    answer: str
    sources: list[ChatSource] = []
    response_time: float


class ChatMessageItem(BaseModel):
    """会话历史中的单条消息"""

    role: str
    content: str
    created_at: datetime

    class Config:
        from_attributes = True


class ChatHistoryResponse(BaseModel):
    """会话历史响应"""

    session_id: str
    title: str | None = None
    messages: list[ChatMessageItem] = []


class AgentRequest(BaseModel):
    """Agent 智能体请求"""

    question: str = Field(..., description="用户问题", min_length=1, max_length=1000)
    max_iterations: int = Field(5, description="最大工具调用轮数", ge=1, le=10)


class AgentStep(BaseModel):
    """Agent 单步工具调用记录（reasoning trace 的一项）"""

    step: int
    tool: str
    arguments: dict[str, Any] = {}
    result_summary: str


class AgentResponse(BaseModel):
    """Agent 智能体响应

    trace 暴露完整的「思考-行动」链路，让 Agent 决策过程可解释。
    """

    question: str
    answer: str
    trace: list[AgentStep] = []
    iterations: int


class HealthResponse(BaseModel):
    """健康检查响应（用于 K8s 探针、监控）"""
    status: str = "ok"
    app_name: str
    version: str
    database: str = "connected"


class ErrorResponse(BaseModel):
    """统一错误响应格式"""

    code: int
    message: str
    detail: str | None = None
