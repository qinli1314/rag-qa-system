"""
Agent 智能体 API 路由

【与 /qa、/chat 的区别】
- /qa/ask:   固定流程，直接检索+生成
- /chat/ask: 多轮对话，带记忆
- /agent/ask: LLM 自主决定调用哪些工具（检索/对比/统计），并返回思考过程

【接口】
- POST /agent/ask  智能体问答（Function Calling 工具路由）
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.exceptions import RAGException
from app.core.logger import logger
from app.db.database import get_db
from app.models.schemas import AgentRequest, AgentResponse
from app.services.agent_service import AgentService

router = APIRouter(prefix="/agent", tags=["智能体"])


@router.post("/ask", response_model=AgentResponse, summary="Agent 智能体问答")
def agent_ask(request: AgentRequest, db: Session = Depends(get_db)):
    """基于 Function Calling 的智能体问答

    与普通问答不同，Agent 会自主判断意图并选择工具：
    - 单地区问题 → 调用 search_policy
    - 对比类问题 → 调用 compare_regions
    - 数据统计问题 → 调用 get_statistics

    响应中的 **trace** 字段展示完整的「思考-工具调用」过程，决策可解释。

    示例问题：
    - "天津本科生怎么落户？"（自动选单地区检索）
    - "对比北京和雄安的人才引进政策"（自动选跨地区对比）
    - "系统里现在有多少篇政策文档？"（自动选统计查询）
    """
    try:
        service = AgentService(db)
        result = service.run(request.question, max_iterations=request.max_iterations)
        return AgentResponse(
            question=request.question,
            answer=result["answer"],
            trace=result["trace"],
            iterations=result["iterations"],
        )
    except RAGException as e:
        raise HTTPException(status_code=e.code, detail=e.message)
    except Exception as e:
        logger.exception(f"Agent 问答失败: {e}")
        raise HTTPException(status_code=500, detail=f"智能体服务异常: {e}")
