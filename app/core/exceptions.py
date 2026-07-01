"""
自定义异常体系

【为什么自定义异常】
- 区分"业务异常"和"系统异常"
- 业务异常 → 返回友好的错误信息和具体 HTTP 状态码
- 系统异常 → 兜底返回 500，记录详细堆栈

【使用模式】
raise DocumentProcessError("文件格式不支持")  # → 400
raise LLMError("API 调用超时")                # → 502

main.py 的 exception_handler 会自动捕获这些异常并转为 JSON 响应。
"""


class RAGException(Exception):
    """所有业务异常的基类，统一携带 message 和 HTTP 状态码"""

    def __init__(self, message: str, code: int = 500):
        self.message = message
        self.code = code
        super().__init__(message)


class DocumentProcessError(RAGException):
    """文档处理异常 (格式不支持、解析失败、内容为空等) → 400"""

    def __init__(self, message: str):
        super().__init__(message, code=400)


class EmbeddingError(RAGException):
    """向量化异常 (调用 Embedding API 失败) → 500"""

    def __init__(self, message: str):
        super().__init__(message, code=500)


class LLMError(RAGException):
    """大模型调用异常 (qwen-plus 调用失败、超时、限流) → 502"""

    def __init__(self, message: str):
        super().__init__(message, code=502)


class DatabaseError(RAGException):
    """数据库异常 (连接失败、查询超时) → 500"""

    def __init__(self, message: str):
        super().__init__(message, code=500)


class RetrievalError(RAGException):
    """检索异常 (PgVector 查询失败、向量维度不匹配) → 500"""

    def __init__(self, message: str):
        super().__init__(message, code=500)
