"""统计分析 API"""
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.regions import get_region_name, list_regions
from app.db.database import get_db
from app.models.database import Document, DocumentChunk, QueryLog

router = APIRouter(prefix="/stats", tags=["统计"])


@router.get("/regions", summary="支持的地区列表")
def get_supported_regions():
    """返回系统支持的所有地区（前端可用于下拉选择）"""
    return {"items": list_regions()}


@router.get("/regions/distribution", summary="各地区文档分布")
def get_region_distribution(db: Session = Depends(get_db)):
    """按地区统计文档和分块数量"""
    doc_results = (
        db.query(Document.region, func.count(Document.id).label("doc_count"))
        .group_by(Document.region)
        .all()
    )

    chunk_results = (
        db.query(Document.region, func.count(DocumentChunk.id).label("chunk_count"))
        .join(DocumentChunk, DocumentChunk.document_id == Document.id)
        .group_by(Document.region)
        .all()
    )

    chunk_map = {r.region: r.chunk_count for r in chunk_results}

    items = []
    for r in doc_results:
        items.append(
            {
                "region": r.region or "未分类",
                "region_name": get_region_name(r.region) or "未分类",
                "doc_count": r.doc_count,
                "chunk_count": chunk_map.get(r.region, 0),
            }
        )
    return {"items": items}


@router.get("/overview", summary="系统概览")
def get_overview(db: Session = Depends(get_db)):
    """系统数据概览"""
    total_docs = db.query(func.count(Document.id)).scalar() or 0
    completed_docs = (
        db.query(func.count(Document.id)).filter(Document.status == "completed").scalar() or 0
    )
    total_chunks = db.query(func.count(DocumentChunk.id)).scalar() or 0
    total_queries = db.query(func.count(QueryLog.id)).scalar() or 0

    avg_response_time = (
        db.query(func.avg(QueryLog.response_time))
        .filter(QueryLog.response_time.isnot(None))
        .scalar()
        or 0
    )

    today = datetime.now().date()
    today_queries = (
        db.query(func.count(QueryLog.id))
        .filter(func.date(QueryLog.created_at) == today)
        .scalar()
        or 0
    )

    region_count = (
        db.query(func.count(func.distinct(Document.region)))
        .filter(Document.region.isnot(None))
        .scalar()
        or 0
    )

    return {
        "documents": {
            "total": total_docs,
            "completed": completed_docs,
            "processing": total_docs - completed_docs,
        },
        "chunks": {"total": total_chunks},
        "regions": {"covered": region_count, "supported": len(list_regions())},
        "queries": {
            "total": total_queries,
            "today": today_queries,
            "avg_response_time": round(float(avg_response_time), 3),
        },
    }


@router.get("/categories", summary="分类统计")
def get_categories_stats(db: Session = Depends(get_db)):
    """按分类统计文档数量"""
    results = (
        db.query(Document.category, func.count(Document.id).label("count"))
        .filter(Document.category.isnot(None))
        .group_by(Document.category)
        .all()
    )
    return {
        "items": [
            {"category": r.category or "未分类", "count": r.count} for r in results
        ]
    }


@router.get("/queries/recent", summary="最近问答记录")
def get_recent_queries(
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """获取最近的问答记录"""
    queries = (
        db.query(QueryLog)
        .order_by(QueryLog.created_at.desc())
        .limit(limit)
        .all()
    )
    return {
        "items": [
            {
                "id": q.id,
                "question": q.question,
                "answer": (q.answer or "")[:200],
                "response_time": q.response_time,
                "feedback": q.feedback,
                "created_at": q.created_at,
            }
            for q in queries
        ]
    }


@router.get("/queries/trend", summary="问答趋势")
def get_query_trend(
    days: int = Query(7, ge=1, le=90),
    db: Session = Depends(get_db),
):
    """最近 N 天的问答数量趋势"""
    start_date = datetime.now() - timedelta(days=days)
    results = (
        db.query(
            func.date(QueryLog.created_at).label("date"),
            func.count(QueryLog.id).label("count"),
        )
        .filter(QueryLog.created_at >= start_date)
        .group_by(func.date(QueryLog.created_at))
        .order_by(func.date(QueryLog.created_at))
        .all()
    )
    return {
        "items": [
            {"date": str(r.date), "count": r.count} for r in results
        ]
    }
