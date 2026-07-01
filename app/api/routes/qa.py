"""
问答 API 路由 - HTTP 入口层

【职责边界】
- 接收 HTTP 请求 → 解析参数 → 调用 service 层 → 返回响应
- 不写任何业务逻辑（业务都在 services/qa_service.py）
- 处理两类异常:
  · RAGException: 业务异常 (404/400/500)
  · Exception:    系统异常 (统一 500)

【三个核心接口】
- POST /qa/ask         单地区/全局问答（同步）
- POST /qa/compare     跨地区对比问答（同步）
- POST /qa/ask/stream  流式问答（SSE）
- POST /qa/feedback/{id}  用户反馈
"""
import json
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.core.exceptions import RAGException
from app.core.logger import logger
from app.db.database import get_db
from app.models.schemas import CompareRequest, CompareResponse, QueryRequest, QueryResponse
from app.services.qa_service import QAService

# prefix=/qa 让所有路由自动加上 /qa 前缀
# tags=["问答"] 在 Swagger UI 里分组显示
router = APIRouter(prefix="/qa", tags=["问答"])


@router.post("/ask", response_model=QueryResponse, summary="智能问答")
def ask_question(
    request: QueryRequest,                       # 自动从 JSON body 解析并校验
    db: Session = Depends(get_db),               # 依赖注入数据库 Session
):
    """基于政策文档进行智能问答

    - **question**: 用户问题
    - **top_k**: 检索文档数量 (1-20)
    - **similarity_threshold**: 相似度阈值 (0.0-1.0)
    - **region**: 地区筛选（可选）：beijing/tianjin/xiongan/shijiazhuang
    - **category**: 文档分类筛选（可选）
    """
    try:
        service = QAService(db)
        return service.answer(request)
    except RAGException as e:
        # 业务异常 → 用对应业务状态码（如 502 表示 LLM 不可用）
        raise HTTPException(status_code=e.code, detail=e.message)
    except Exception as e:
        # 兜底未知异常 → 500
        logger.exception(f"问答失败: {e}")
        raise HTTPException(status_code=500, detail=f"问答服务异常: {e}")


@router.post("/compare", response_model=CompareResponse, summary="跨地区对比问答")
def compare_question(
    request: CompareRequest,
    db: Session = Depends(get_db),
):
    """跨地区对比问答 - 同时分析多个地区的政策异同

    示例场景：
    - "对比北京和天津的落户难度"
    - "雄安和石家庄的人才补贴政策有什么区别"
    - "京津冀四地的创业扶持政策对比"

    Body:
    ```json
    {
      "question": "对比落户政策",
      "regions": ["beijing", "tianjin", "xiongan", "shijiazhuang"],
      "top_k": 3
    }
    ```
    """
    try:
        if len(request.regions) < 2:
            raise HTTPException(status_code=400, detail="对比问答需要至少 2 个有效地区")
        service = QAService(db)
        return service.compare(request)
    except RAGException as e:
        raise HTTPException(status_code=e.code, detail=e.message)
    except Exception as e:
        logger.exception(f"对比问答失败: {e}")
        raise HTTPException(status_code=500, detail=f"对比问答服务异常: {e}")


@router.post("/ask/stream", summary="流式智能问答")
async def ask_question_stream(
    request: QueryRequest,
    db: Session = Depends(get_db),
):
    """流式返回回答内容（SSE 格式）

    【SSE 协议】
    Content-Type: text/event-stream
    每个事件: `data: {json}\\n\\n`

    【事件类型】
    - sources: 检索到的来源（最先返回）
    - answer:  增量文本（逐 token 推送）
    - done:    完成事件
    - error:   错误事件
    """
    service = QAService(db)

    async def event_generator() -> AsyncGenerator[str, None]:
        """SSE 事件生成器"""
        try:
            async for event in service.answer_stream(request):
                # SSE 格式: 每个事件以 "data: " 开头，"\n\n" 结尾
                # ensure_ascii=False 让中文不转义；default=str 处理 datetime 等不可序列化对象
                yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
        except RAGException as e:
            error_event = {"type": "error", "data": {"code": e.code, "message": e.message}}
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
        except Exception as e:
            logger.exception(f"流式问答异常: {e}")
            error_event = {"type": "error", "data": {"message": str(e)}}
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            # X-Accel-Buffering: no 让 Nginx 不缓冲，立即推送给浏览器
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/feedback/{query_id}", summary="提交问答反馈")
def submit_feedback(
    query_id: int,
    feedback: str,
    db: Session = Depends(get_db),
):
    """对问答结果进行反馈 (good/bad)"""
    if feedback not in {"good", "bad"}:
        raise HTTPException(status_code=400, detail="feedback 必须为 good 或 bad")

    service = QAService(db)
    success = service.submit_feedback(query_id, feedback)
    if not success:
        raise HTTPException(status_code=404, detail="未找到对应的问答记录")

    return {"success": True, "message": "反馈已记录"}
