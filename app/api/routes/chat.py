"""
多轮对话 API 路由

【与 /qa 的区别】
- /qa/ask:   单轮，无记忆，每次独立
- /chat/ask: 多轮，有会话记忆，支持指代消解（"那雄安呢"自动补全）

【接口】
- POST /chat/ask                   多轮对话（自动建/续会话）
- GET  /chat/sessions/{session_id} 查看会话历史
- POST /chat/sessions              显式新建会话
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.exceptions import RAGException
from app.core.logger import logger
from app.db.database import get_db
from app.models.schemas import (
    ChatHistoryResponse,
    ChatMessageItem,
    ChatRequest,
    ChatResponse,
)
from app.services.chat_service import ChatService

router = APIRouter(prefix="/chat", tags=["多轮对话"])


@router.post("/ask", response_model=ChatResponse, summary="多轮对话问答")
def chat_ask(request: ChatRequest, db: Session = Depends(get_db)):
    """带记忆的多轮对话

    特性：
    - **会话记忆**: 同一 session_id 下的历史被串联，理解上下文
    - **指代消解**: "那雄安呢" 会结合历史自动改写成完整问题再检索
    - **检索模式**: 默认走基础检索（快且准），可传 use_advanced=true 启用查询改写+重排序

    首次请求不传 session_id，响应里会返回新建的 session_id，
    后续请求带上它即可续接对话。
    """
    try:
        service = ChatService(db)
        result = service.chat(
            question=request.question,
            session_id=request.session_id,
            user_id=request.user_id,
            region=request.region,
            top_k=request.top_k,
            use_advanced=request.use_advanced,
        )
        return ChatResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RAGException as e:
        raise HTTPException(status_code=e.code, detail=e.message)
    except Exception as e:
        logger.exception(f"多轮对话失败: {e}")
        raise HTTPException(status_code=500, detail=f"对话服务异常: {e}")


@router.get(
    "/sessions/{session_id}",
    response_model=ChatHistoryResponse,
    summary="获取会话历史",
)
def get_chat_history(session_id: str, db: Session = Depends(get_db)):
    """查看某个会话的完整历史消息"""
    service = ChatService(db)
    session = service.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")

    return ChatHistoryResponse(
        session_id=session.session_id,
        title=session.title,
        messages=[
            ChatMessageItem(
                role=m.role, content=m.content, created_at=m.created_at
            )
            for m in session.messages
        ],
    )


@router.post("/sessions", summary="新建会话")
def create_session(
    user_id: str | None = None,
    region: str | None = None,
    db: Session = Depends(get_db),
):
    """显式新建一个空会话，返回 session_id"""
    service = ChatService(db)
    session = service.create_session(user_id=user_id, region=region)
    return {"session_id": session.session_id}
