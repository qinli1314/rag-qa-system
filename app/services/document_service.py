"""
文档处理服务 - RAG 入库流水线总控

【RAG 入库完整流程】
文件 → [DocumentLoader 加载] → 纯文本
     → [TextSplitter 分块]   → 文本块列表
     → [EmbeddingService]    → 向量列表
     → [PgVector 入库]       → 完成

【为什么编排在这一层】
单独的加载/分块/向量化都是无状态的工具，
DocumentService 把它们串起来，并管理事务、状态机（pending → processing → completed/failed）。

【容错策略】
- 任一步失败 → status 设为 failed，错误信息存到 metadata
- 数据库已存在的文档保留 pending 记录，便于排查
- 批量导入时单文档失败不影响其他文档
"""
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import DocumentProcessError
from app.core.logger import logger
from app.core.regions import normalize_region
from app.models.database import Document, DocumentChunk
from app.services.document_loader import DocumentLoader
from app.services.embedding_service import get_embedding_service
from app.services.text_splitter import TextSplitter


class DocumentService:
    """文档处理服务 - 协调多个工具完成入库流程"""

    def __init__(self, db: Session):
        self.db = db
        self.loader = DocumentLoader()
        self.splitter = TextSplitter()
        self.embedding_service = get_embedding_service()

    def process_file(
        self,
        file_path: str | Path,
        title: str | None = None,
        category: str | None = None,
        region: str | None = None,
        department: str | None = None,
        publish_date: datetime | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Document:
        """处理单个文档 - 完整入库流程

        步骤:
        1. 创建 Document 记录（status=processing）
        2. 加载文件内容
        3. 切分成 chunks
        4. 批量向量化
        5. 创建 DocumentChunk 记录（带向量）
        6. 更新 status=completed

        任何步骤失败 → status=failed，错误信息存 metadata。
        """
        path = Path(file_path)
        logger.info(f"开始处理文档: {path.name}")

        # === 第 1 步: 先入库元信息（让前端能立刻看到 pending 文档）===
        file_info = DocumentLoader.get_file_info(path)
        document = Document(
            title=title or path.stem,  # 没传标题就用文件名（不含扩展名）
            file_name=file_info["file_name"],
            file_path=file_info["file_path"],
            file_type=file_info["file_type"],
            file_size=file_info["file_size"],
            category=category,
            region=normalize_region(region),  # 中文名也能识别
            department=department,
            publish_date=publish_date,
            doc_metadata=metadata,
            status="processing",
        )
        self.db.add(document)
        self.db.commit()
        self.db.refresh(document)  # 拿到自增 id

        try:
            # === 第 2 步: 加载文件内容 ===
            content = self.loader.load(path)
            if not content.strip():
                raise DocumentProcessError("文档内容为空")

            document.content = content

            # === 第 3 步: 切分 ===
            chunks = self.splitter.split(content)
            if not chunks:
                raise DocumentProcessError("文档分块结果为空")

            logger.info(f"文档 {document.title} 切分为 {len(chunks)} 块")

            # === 第 4 步: 批量向量化（最耗时的步骤）===
            embeddings = self.embedding_service.embed_batch(chunks)
            # 健壮性检查: 防止部分块向量化失败导致数据不一致
            if len(embeddings) != len(chunks):
                raise DocumentProcessError(
                    f"向量数量不匹配: chunks={len(chunks)}, embeddings={len(embeddings)}"
                )

            # === 第 5 步: 入库 chunks ===
            for idx, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
                chunk = DocumentChunk(
                    document_id=document.id,
                    chunk_index=idx,
                    content=chunk_text,
                    content_length=len(chunk_text),
                    embedding=embedding,
                )
                self.db.add(chunk)

            # === 第 6 步: 标记完成 ===
            document.status = "completed"
            document.chunk_count = len(chunks)
            self.db.commit()

            logger.info(f"文档处理完成: {document.title}, 共 {len(chunks)} 块")
            return document

        except Exception as e:
            # 失败时也提交 status=failed，便于前端显示和后续重试
            document.status = "failed"
            document.doc_metadata = {**(document.doc_metadata or {}), "error": str(e)}
            self.db.commit()
            logger.error(f"文档处理失败 {path.name}: {e}")
            raise DocumentProcessError(f"文档处理失败: {e}")

    def process_directory(
        self, directory: str | Path, category: str | None = None, region: str | None = None
    ) -> list[Document]:
        """批量处理目录下所有支持格式的文档（统一打同一个 region/category 标签）

        rglob 会递归扫描子目录，所以传 data/raw/beijing 也能拿到所有 PDF/TXT。
        单文档失败不影响其他文档。
        """
        dir_path = Path(directory)
        if not dir_path.is_dir():
            raise DocumentProcessError(f"目录不存在: {directory}")

        documents = []
        files = []
        # 遍历所有支持的扩展名
        for ext in DocumentLoader.SUPPORTED_FORMATS:
            files.extend(dir_path.rglob(f"*{ext}"))

        logger.info(f"找到 {len(files)} 个文档待处理")

        for idx, file_path in enumerate(files, 1):
            try:
                logger.info(f"[{idx}/{len(files)}] 处理: {file_path.name}")
                doc = self.process_file(file_path, category=category, region=region)
                documents.append(doc)
            except Exception as e:
                # 单文档失败 continue，不阻塞批量任务
                logger.error(f"处理失败 {file_path.name}: {e}")
                continue

        logger.info(f"批量处理完成: 成功 {len(documents)}/{len(files)}")
        return documents

    def process_directory_tree(self, root_dir: str | Path) -> list[Document]:
        """按目录树结构自动打标签

        约定:
            data/raw/{region}/{category}/*.txt
        例如:
            data/raw/beijing/落户政策/北京市积分落户管理办法.txt
            → region=beijing, category=落户政策

        这是 import_documents.py --auto-tag 的实现。
        """
        root = Path(root_dir)
        if not root.is_dir():
            raise DocumentProcessError(f"目录不存在: {root_dir}")

        documents: list[Document] = []
        # 第一层目录: 地区
        for region_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            region_code = normalize_region(region_dir.name)
            if not region_code:
                # 不在 4 地区列表的目录跳过（防止误识别）
                logger.warning(f"跳过未识别的地区目录: {region_dir.name}")
                continue

            # 第二层目录: 分类
            for category_dir in sorted(p for p in region_dir.iterdir() if p.is_dir()):
                category_name = category_dir.name
                logger.info(f"导入 [{region_dir.name} / {category_name}]")
                docs = self.process_directory(
                    category_dir, category=category_name, region=region_code
                )
                documents.extend(docs)

            # 兼容: 直接放在 region 根目录的文档（无 category）
            for file_path in sorted(p for p in region_dir.iterdir() if p.is_file()):
                if file_path.suffix.lower() not in DocumentLoader.SUPPORTED_FORMATS:
                    continue
                try:
                    doc = self.process_file(file_path, region=region_code)
                    documents.append(doc)
                except Exception as e:
                    logger.error(f"处理失败 {file_path.name}: {e}")

        logger.info(f"目录树导入完成: 共 {len(documents)} 个文档")
        return documents

    def delete_document(self, document_id: int) -> bool:
        """删除文档（级联删除其所有 chunks 和向量）

        因为 DocumentChunk 设了 ondelete='CASCADE'，
        删 document 自动删所有关联 chunk。
        """
        document = self.db.query(Document).filter(Document.id == document_id).first()
        if not document:
            return False

        self.db.delete(document)
        self.db.commit()
        logger.info(f"已删除文档: {document.title}")
        return True

    def get_document(self, document_id: int) -> Document | None:
        """按 ID 获取文档详情"""
        return self.db.query(Document).filter(Document.id == document_id).first()

    def list_documents(
        self,
        page: int = 1,
        page_size: int = 20,
        category: str | None = None,
        region: str | None = None,
        status: str | None = None,
    ) -> tuple[list[Document], int]:
        """分页查询文档列表，支持多维度筛选

        返回: (当前页文档列表, 总数)
        """
        query = self.db.query(Document)

        # 动态拼 WHERE 条件
        if category:
            query = query.filter(Document.category == category)
        if region:
            normalized = normalize_region(region)
            if normalized:
                query = query.filter(Document.region == normalized)
        if status:
            query = query.filter(Document.status == status)

        total = query.count()
        items = (
            query.order_by(Document.created_at.desc())  # 最新创建的排前面
            .offset((page - 1) * page_size)
            .limit(page_size)
            .all()
        )

        return items, total
