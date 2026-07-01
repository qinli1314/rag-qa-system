"""
数据库连接管理

【职责】
- 创建 SQLAlchemy 引擎（连接池）
- 提供两种获取 Session 的方式: FastAPI 依赖注入 / 上下文管理器
- 初始化数据库（启用 pgvector 扩展、创建表）

【关于连接池】
PostgreSQL 每个连接占用 ~10MB 内存，建立成本高。
所以 SQLAlchemy 维护一个池子，用完归还，避免反复建立/断开。
"""
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings
from app.core.logger import logger


class Base(DeclarativeBase):
    """SQLAlchemy 2.0 风格的声明基类，所有 ORM 模型都继承它"""

    pass


# 引擎: 整个进程一份，管理连接池
engine = create_engine(
    settings.DATABASE_URL,
    pool_size=settings.DB_POOL_SIZE,        # 池中常驻连接数
    max_overflow=settings.DB_MAX_OVERFLOW,  # 高峰期允许临时多创建的连接数
    pool_pre_ping=True,                     # 取连接前先 ping，防止用到失效连接
    pool_recycle=3600,                      # 连接最长存活 1 小时（防数据库主动断开）
    echo=settings.DEBUG,                    # 调试模式打印所有 SQL
)

# Session 工厂: 每次请求创建独立 Session，避免线程安全问题
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI 依赖注入用

    用法:
        @router.get("/")
        def handler(db: Session = Depends(get_db)):
            db.query(...)

    yield 之前: 请求开始时创建 Session
    yield 之后: 请求结束时（无论成功失败）自动关闭 Session
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """脚本/后台任务用的上下文管理器

    用法:
        with get_db_session() as db:
            db.add(obj)
        # 退出 with 块时自动 commit；出异常时自动 rollback

    与 get_db 区别: 这个会自动 commit/rollback；get_db 让调用方自己管事务。
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"数据库操作失败: {e}")
        raise
    finally:
        db.close()


def init_db():
    """初始化数据库

    执行两步：
    1. 启用 pgvector 扩展（向量类型支持）—— 必须先做，否则建表会报错
    2. 创建所有 ORM 模型对应的表（已存在则跳过）
    """
    from sqlalchemy import text

    with engine.connect() as conn:
        # IF NOT EXISTS 让脚本可重复执行
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
        logger.info("pgvector 扩展已启用")

    Base.metadata.create_all(bind=engine)
    logger.info("数据库表已初始化")
