"""
向量化服务 - 把文本转换成数学向量

【RAG 中的位置】
- 入库阶段: 文档分块 → embed_batch → 存入 PgVector
- 查询阶段: 用户问题 → embed_text → 用向量做相似度检索

【为什么用 OpenAI 兼容协议】
阿里云百炼提供两套调用方式:
- DashScope 原生协议（用 dashscope SDK）
- OpenAI 兼容协议（用 openai SDK）← 本项目选用

OpenAI 兼容更稳定，社区生态丰富，未来切换 OpenAI/其他厂商成本低。

【模型选择】
text-embedding-v3:
- 1024 维（默认，本项目用的）
- 也可选 512/1536/2048 维
- 维度越高精度越好，但存储和计算开销越大
- 1024 维是性能与精度的甜蜜点

【批处理优化】
逐条调用每条 ~200ms；批量 10 条只需 ~500ms，节省 75% 时间。
但批次太大（>25）会超出 API 单次限制，所以设 BATCH_SIZE=10 比较稳。
"""
import asyncio

from openai import OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.core.exceptions import EmbeddingError
from app.core.logger import logger


def _is_retryable(exc: BaseException) -> bool:
    """判断异常是否值得重试

    可重试: 网络抖动、临时限流、5xx 错误
    不可重试: 401(未授权)/403(无权限) → 重试也没用，立刻失败避免浪费时间
    """
    msg = str(exc)
    if any(k in msg for k in ["401", "403", "Unauthorized", "Forbidden", "invalid_api_key"]):
        return False
    return True


class EmbeddingService:
    """文本 → 向量"""

    BATCH_SIZE = 10  # 通义千问单次最多 10 条文本

    def __init__(self):
        if not settings.DASHSCOPE_API_KEY:
            raise EmbeddingError("DASHSCOPE_API_KEY 未配置")

        # base_url 留空时用阿里云官方端点；填了就用代理（如学校提供的中转）
        base_url = settings.DASHSCOPE_BASE_URL or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        self.client = OpenAI(
            api_key=settings.DASHSCOPE_API_KEY,
            base_url=base_url,
        )
        self.model = settings.QWEN_EMBEDDING_MODEL

    @retry(
        stop=stop_after_attempt(3),                       # 最多重试 3 次
        wait=wait_exponential(multiplier=1, min=2, max=10),  # 指数退避: 2s, 4s, 8s
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    def embed_text(self, text: str) -> list[float]:
        """单条文本向量化（用于查询: 把用户问题转向量）"""
        if not text or not text.strip():
            raise EmbeddingError("输入文本不能为空")

        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text,
                dimensions=settings.VECTOR_DIMENSION,  # 显式指定 1024 维
                encoding_format="float",
            )
            # response.data[0].embedding 是 list[float]，长度 = VECTOR_DIMENSION
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"向量化错误: {e}")
            raise EmbeddingError(f"向量化失败: {e}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """批量向量化（用于入库: 一次处理整个文档的所有 chunk）

        通义千问限制单次最多 10 条，所以这里循环切分批次。
        """
        if not texts:
            return []

        # 过滤空字符串
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            return []

        all_embeddings: list[list[float]] = []
        for i in range(0, len(valid_texts), self.BATCH_SIZE):
            batch = valid_texts[i : i + self.BATCH_SIZE]
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,  # 这里传 list，API 自动批处理
                    dimensions=settings.VECTOR_DIMENSION,
                    encoding_format="float",
                )
                # 注意: 返回顺序与输入顺序一致
                all_embeddings.extend(item.embedding for item in response.data)
                logger.debug(f"已处理 {i + len(batch)}/{len(valid_texts)} 条")
            except Exception as e:
                logger.error(f"批量向量化错误: {e}")
                raise EmbeddingError(f"批量向量化失败: {e}")

        return all_embeddings

    async def embed_text_async(self, text: str) -> list[float]:
        """异步包装: 在线程池里跑同步方法，避免阻塞 FastAPI 事件循环"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_text, text)

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_batch, texts)


# 单例: 整个进程共享一个 client，复用 HTTP 连接
_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    """获取 EmbeddingService 单例（懒加载: 第一次调用时才初始化）"""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
