"""数据库初始化脚本"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.logger import logger
from app.db.database import init_db
from app import models  # noqa: F401  注册 ORM 模型到 Base.metadata


def main():
    """初始化数据库表结构"""
    logger.info("开始初始化数据库...")
    try:
        init_db()
        logger.info("数据库初始化成功")
    except Exception as e:
        logger.error(f"数据库初始化失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
