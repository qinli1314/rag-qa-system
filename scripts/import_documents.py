"""批量导入政务文档脚本

使用方法:

1. 按目录结构自动打标签（推荐）：
   data/raw/{region}/{category}/*.txt
   python scripts/import_documents.py --dir data/raw --auto-tag

2. 单地区/单分类批量导入：
   python scripts/import_documents.py --dir data/raw/beijing --region beijing --category 落户政策
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.logger import logger
from app.db.database import SessionLocal
from app.services.document_service import DocumentService


def main():
    parser = argparse.ArgumentParser(description="批量导入政务文档")
    parser.add_argument("--dir", required=True, help="文档目录")
    parser.add_argument(
        "--auto-tag",
        action="store_true",
        help="按 {region}/{category}/*.txt 子目录结构自动打标签",
    )
    parser.add_argument("--region", default=None, help="地区代码（非 auto-tag 模式生效）")
    parser.add_argument("--category", default=None, help="文档分类（非 auto-tag 模式生效）")
    parser.add_argument("--department", default=None, help="发布部门")
    args = parser.parse_args()

    dir_path = Path(args.dir)
    if not dir_path.is_dir():
        logger.error(f"目录不存在: {args.dir}")
        sys.exit(1)

    db = SessionLocal()
    try:
        service = DocumentService(db)
        if args.auto_tag:
            logger.info(f"按目录结构自动导入: {args.dir}")
            documents = service.process_directory_tree(args.dir)
        else:
            logger.info(
                f"批量导入: {args.dir} (region={args.region}, category={args.category})"
            )
            documents = service.process_directory(
                args.dir, category=args.category, region=args.region
            )
        logger.info(f"导入完成: 共处理 {len(documents)} 个文档")
    except Exception as e:
        logger.error(f"批量导入失败: {e}")
        sys.exit(1)
    finally:
        db.close()


if __name__ == "__main__":
    main()
