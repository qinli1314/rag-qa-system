"""文档管理 API 路由"""
import shutil
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import RAGException
from app.core.logger import logger
from app.core.regions import normalize_region
from app.db.database import get_db
from app.models.schemas import DocumentListResponse, DocumentResponse
from app.services.document_loader import DocumentLoader
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["文档管理"])

UPLOAD_DIR = Path("data/raw")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _process_uploaded_file(
    file_path: str,
    title: str,
    category: str | None,
    region: str | None,
    department: str | None,
):
    """后台处理上传的文档"""
    from app.db.database import SessionLocal

    db = SessionLocal()
    try:
        service = DocumentService(db)
        service.process_file(
            file_path=file_path,
            title=title,
            category=category,
            region=region,
            department=department,
        )
    except Exception as e:
        logger.exception(f"后台处理文档失败: {e}")
    finally:
        db.close()


@router.post("/upload", response_model=DocumentResponse, summary="上传文档")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="文档文件"),
    title: str | None = Form(None, description="文档标题"),
    category: str | None = Form(None, description="文档分类"),
    region: str | None = Form(None, description="地区: beijing/tianjin/xiongan/shijiazhuang"),
    department: str | None = Form(None, description="发布部门"),
    db: Session = Depends(get_db),
):
    """上传政务文档（支持 TXT/PDF/DOCX/MD）

    上传后自动进行：文档解析 → 文本分块 → 向量化 → 入库
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix not in DocumentLoader.SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {suffix}，支持: {DocumentLoader.SUPPORTED_FORMATS}",
        )

    normalized_region = normalize_region(region) if region else None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_filename = f"{timestamp}_{file.filename}"
    file_path = UPLOAD_DIR / safe_filename

    try:
        with file_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        logger.info(f"文件已保存: {file_path}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文件保存失败: {e}")

    from app.models.database import Document

    file_info = DocumentLoader.get_file_info(file_path)
    document = Document(
        title=title or Path(file.filename).stem,
        file_name=file_info["file_name"],
        file_path=file_info["file_path"],
        file_type=file_info["file_type"],
        file_size=file_info["file_size"],
        category=category,
        region=normalized_region,
        department=department,
        status="pending",
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    background_tasks.add_task(
        _process_uploaded_file,
        str(file_path),
        document.title,
        category,
        normalized_region,
        department,
    )

    return document


@router.get("/", response_model=DocumentListResponse, summary="文档列表")
def list_documents(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    region: str | None = Query(None, description="地区筛选"),
    category: str | None = Query(None, description="分类筛选"),
    status: str | None = Query(None, description="状态筛选"),
    db: Session = Depends(get_db),
):
    """分页获取文档列表"""
    service = DocumentService(db)
    items, total = service.list_documents(
        page=page,
        page_size=page_size,
        category=category,
        region=region,
        status=status,
    )
    return DocumentListResponse(
        total=total, items=items, page=page, page_size=page_size
    )


@router.get("/{document_id}", response_model=DocumentResponse, summary="文档详情")
def get_document(document_id: int, db: Session = Depends(get_db)):
    """获取单个文档详情"""
    service = DocumentService(db)
    document = service.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="文档不存在")
    return document


@router.delete("/{document_id}", summary="删除文档")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    """删除文档及其所有分块、向量"""
    service = DocumentService(db)
    success = service.delete_document(document_id)
    if not success:
        raise HTTPException(status_code=404, detail="文档不存在")
    return {"success": True, "message": "文档已删除"}


@router.post("/batch-import", summary="批量导入目录")
def batch_import(
    background_tasks: BackgroundTasks,
    directory: str = Form(..., description="目录路径"),
    region: str | None = Form(None, description="地区"),
    category: str | None = Form(None, description="文档分类"),
    auto_tag: bool = Form(False, description="按 {region}/{category}/ 子目录结构自动打标签"),
):
    """从指定目录批量导入文档（异步执行）

    - **auto_tag=False**：所有文档统一打 region/category 标签
    - **auto_tag=True**：按 `data/raw/北京市/政策法规/*.pdf` 这样的目录结构自动识别地区和分类
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise HTTPException(status_code=400, detail=f"目录不存在: {directory}")

    normalized_region = normalize_region(region) if region else None

    def _import_directory():
        from app.db.database import SessionLocal

        db = SessionLocal()
        try:
            service = DocumentService(db)
            if auto_tag:
                service.process_directory_tree(directory)
            else:
                service.process_directory(
                    directory, category=category, region=normalized_region
                )
        except Exception as e:
            logger.exception(f"批量导入失败: {e}")
        finally:
            db.close()

    background_tasks.add_task(_import_directory)
    return {"success": True, "message": f"已开始批量导入: {directory}"}
