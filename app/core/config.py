"""
全局配置模块

【职责】
- 统一管理应用的所有配置项（数据库地址、API Key、RAG 参数等）
- 通过 pydantic-settings 自动从 .env 文件读取，无需手动 os.getenv

【使用方式】
from app.core.config import settings
print(settings.DATABASE_URL)

【配置优先级】
环境变量 > .env 文件 > 类中的默认值
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置类 - 所有字段都会自动从 .env 同名变量读取"""

    model_config = SettingsConfigDict(
        env_file=".env",            # 配置文件路径
        env_file_encoding="utf-8",  # 中文支持
        case_sensitive=False,       # 大小写不敏感
        extra="ignore",             # .env 中多余字段不报错
    )

    APP_NAME: str = "京津冀政务文档智能问答系统"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False             # 开发模式: 自动重载、详细日志
    LOG_LEVEL: str = "INFO"

    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # PostgreSQL 连接字符串，需提前安装 pgvector 扩展
    DATABASE_URL: str = "postgresql://postgres:password@localhost:5432/xiong_an_rag"
    DB_POOL_SIZE: int = 10          # 连接池基础大小
    DB_MAX_OVERFLOW: int = 20       # 高峰期允许的额外连接数

    # 通义千问通过 OpenAI 兼容协议调用（base_url 留空则用阿里云官方）
    DASHSCOPE_API_KEY: str = ""
    DASHSCOPE_BASE_URL: str = ""
    QWEN_MODEL: str = "qwen-plus"                # 对话模型
    QWEN_EMBEDDING_MODEL: str = "text-embedding-v3"  # 向量化模型

    # RAG 关键参数 - 调优时主要改这几个
    CHUNK_SIZE: int = 500           # 单个文档块的字符数（太大丢精度，太小丢上下文）
    CHUNK_OVERLAP: int = 50         # 块间重叠字符数（防止句子被切断）
    TOP_K: int = 5                  # 检索时返回前 K 个最相似的块
    SIMILARITY_THRESHOLD: float = 0.7  # 相似度低于此阈值的块会被过滤

    # ── 高级检索: 两阶段检索（粗召回 + 精排）─────────────────
    # 粗排阶段每路召回的候选数（远大于 TOP_K，给精排留足候选）
    RECALL_K: int = 20

    # 重排序（Reranking）: 用 Cross-Encoder 模型对召回候选精排
    RERANK_ENABLED: bool = True
    RERANK_MODEL: str = "gte-rerank-v2"   # 阿里云百炼重排序模型
    RERANK_THRESHOLD: float = 0.15        # rerank 相关性分数阈值（量纲不同于余弦相似度；gte-rerank-v2 打分偏低，过高会误杀正确文档）

    # 查询改写: 把一个问题扩展成多个等价查询，提升召回
    QUERY_REWRITE_ENABLED: bool = True
    MULTI_QUERY_COUNT: int = 3            # 改写出的额外查询数量

    # HyDE: 生成假设性答案文档再检索（缓解"问题-答案向量不对齐"）
    HYDE_ENABLED: bool = True

    # ── 语义缓存: 相似问题直接命中历史答案，省 token、降延迟 ──
    SEMANTIC_CACHE_ENABLED: bool = True
    SEMANTIC_CACHE_THRESHOLD: float = 0.92  # 缓存命中相似度阈值（高阈值避免误命中）
    SEMANTIC_CACHE_TTL: int = 86400         # 缓存有效期（秒），默认 1 天

    # ── 幻觉检测: 校验答案是否"有据可依"（grounded in context）──
    GROUNDEDNESS_CHECK_ENABLED: bool = False  # 默认关（每次问答多一次 LLM 调用）

    # ── Agent: 工具调用最大轮数（防止死循环）──
    AGENT_MAX_ITERATIONS: int = 5

    # 向量维度：必须与 embedding 模型输出一致
    # text-embedding-v3 默认 1024 维（也可指定 512/1536）
    VECTOR_DIMENSION: int = 1024


@lru_cache
def get_settings() -> Settings:
    """单例模式: 整个进程只创建一份 Settings 实例，避免重复读 .env"""
    return Settings()


settings = get_settings()
