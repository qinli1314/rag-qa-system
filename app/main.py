"""
应用入口文件 - FastAPI 启动配置

【职责】
1. 创建 FastAPI 应用实例
2. 注册中间件（CORS、日志）
3. 注册全局异常处理器
4. 挂载所有 API 路由
5. 通过 lifespan 管理应用生命周期（启动时初始化数据库，关闭时清理资源）

【启动方式】
- 开发: uvicorn app.main:app --reload
- 生产: gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import api_router
from app.core.config import settings
from app.core.exceptions import RAGException
from app.core.logger import logger
from app.db.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理器

    yield 之前的代码: 应用启动时执行（初始化资源）
    yield 之后的代码: 应用关闭时执行（清理资源）
    """
    logger.info(f"启动 {settings.APP_NAME} v{settings.APP_VERSION}")
    try:
        init_db()
        logger.info("数据库初始化完成")
    except Exception as e:
        logger.error(f"数据库初始化失败: {e}")

    yield  # 应用运行期间停留在此

    logger.info("应用关闭")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="基于 RAG 技术的京津冀（北京/天津/雄安/石家庄）政务文档智能问答系统",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RAGException)
async def rag_exception_handler(request: Request, exc: RAGException):
    """业务异常: 已知错误，按业务逻辑返回对应状态码（400/404/500 等）"""
    logger.warning(f"业务异常: {exc.message}")
    return JSONResponse(
        status_code=exc.code,
        content={"code": exc.code, "message": exc.message},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """兜底异常: 未捕获的错误统一返回 500，避免敏感堆栈泄露给前端"""
    logger.exception(f"未处理异常: {exc}")
    return JSONResponse(
        status_code=500,
        content={"code": 500, "message": "服务器内部错误", "detail": str(exc)},
    )


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """记录每个 HTTP 请求的方法、路径、状态码和耗时（性能监控基础）"""
    import time

    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time

    logger.info(
        f"{request.method} {request.url.path} - "
        f"{response.status_code} - {duration:.3f}s"
    )
    return response


app.include_router(api_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
    )
