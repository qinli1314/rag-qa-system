"""
Agent 智能体服务 - 基于 Function Calling 的工具路由

【从 RAG 到 Agent 的演进】
- 普通 RAG: 固定流程「检索 → 生成」，不管什么问题都走一遍向量检索
- Agent:   让 LLM 自己决定「要不要检索、检索哪个地区、要不要对比、
           要不要查统计数据」，自主选择并调用工具

【核心机制: Function Calling（工具调用）】
OpenAI / 通义千问兼容协议支持 tools 参数:
1. 我们把可用工具的「名字 + 描述 + 参数 schema」告诉 LLM
2. LLM 读懂用户问题后，返回它想调用哪个工具、传什么参数（结构化 JSON）
3. 我们在本地执行该工具，把结果回填给 LLM
4. LLM 拿到工具结果，决定「再调一个工具」还是「直接回答」
5. 循环直到 LLM 给出最终答案

这就是 ReAct（Reasoning + Acting）范式: 推理与行动交替进行。

【本 Agent 的工具集】
- search_policy:    检索单个地区/全局的政策（封装向量检索）
- compare_regions:  跨地区对比检索
- get_statistics:   查询系统统计（文档数、地区分布等）
- list_regions:     列出支持的地区

Function Calling + 工具编排是当前大模型应用最核心的能力，
ChatGPT plugins、各类 AI Agent 框架（LangChain Agent、AutoGPT）都基于此。
本实现不依赖任何 Agent 框架，纯手写工具循环，能讲清底层原理。

【可观测性】
返回完整的 reasoning trace（每一步调了什么工具、传了什么参数、拿到什么），
让 Agent 的决策过程透明可解释，便于调试和前端展示「思考过程」。
"""
import json

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import LLMError
from app.core.logger import logger
from app.core.regions import get_region_name, list_regions, normalize_region
from app.models.database import Document, DocumentChunk, QueryLog
from app.services.llm_service import get_llm_service
from app.services.retrieval_service import RetrievalService

# Agent 的系统设定: 说明角色、可用工具、行为准则
AGENT_SYSTEM_PROMPT = """你是京津冀政务政策智能助手，可以调用工具来帮助回答用户关于北京、天津、雄安新区、石家庄政务政策的问题。

你可以使用以下工具：
- search_policy: 检索某个地区（或全部地区）的政策文档，用于回答具体政策问题
- compare_regions: 同时检索多个地区的政策，用于对比类问题
- get_statistics: 查询系统的数据统计（文档数量、地区覆盖、问答量等）
- list_regions: 列出系统支持的所有地区

行为准则：
1. 先判断用户意图，再决定调用哪个工具（对比类问题用 compare_regions，单地区问题用 search_policy）
2. 回答必须严格基于工具返回的检索资料，不得编造政策细节
3. 如果工具没有返回相关资料，如实告知用户
4. 涉及具体地区时明确标注地区名称
5. 拿到足够信息后，给出清晰、结构化的最终回答"""


# 工具定义（OpenAI tools 格式）: 告诉 LLM 有哪些工具、参数是什么
TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "检索政务政策文档，回答关于某个地区或全部地区的具体政策问题，"
            "如落户条件、人才补贴、创业扶持等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索的问题或关键词",
                    },
                    "region": {
                        "type": "string",
                        "description": "地区，可选值: beijing/tianjin/xiongan/shijiazhuang。"
                        "不指定则检索所有地区。",
                        "enum": ["beijing", "tianjin", "xiongan", "shijiazhuang"],
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_regions",
            "description": "同时检索多个地区的政策，用于对比类问题，"
            "如'对比北京和天津的落户政策'。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "对比的主题/问题"},
                    "regions": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "beijing",
                                "tianjin",
                                "xiongan",
                                "shijiazhuang",
                            ],
                        },
                        "description": "要对比的地区列表，至少 2 个",
                    },
                },
                "required": ["query", "regions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_statistics",
            "description": "查询系统数据统计，如文档总数、各地区文档分布、问答总量等。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_regions",
            "description": "列出系统当前支持的所有地区及其名称。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class AgentService:
    """Function Calling 智能体服务"""

    def __init__(self, db: Session):
        self.db = db
        self.retrieval_service = RetrievalService(db)
        self.llm_service = get_llm_service()

    def run(self, question: str, max_iterations: int | None = None) -> dict:
        """运行 Agent 主循环（ReAct: 推理 → 行动 → 观察 → ...）

        返回:
        {
            "answer": "最终回答",
            "trace": [ {step, tool, arguments, result_summary}, ... ],  # 思考过程
            "iterations": 实际轮数,
        }
        """
        max_iterations = max_iterations or settings.AGENT_MAX_ITERATIONS

        messages = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        trace: list[dict] = []

        client = self.llm_service.client

        for iteration in range(1, max_iterations + 1):
            try:
                response = client.chat.completions.create(
                    model=self.llm_service.model,
                    messages=messages,
                    tools=TOOLS_SPEC,
                    tool_choice="auto",  # 让模型自主决定是否调工具
                    temperature=0.2,
                )
            except Exception as e:
                logger.error(f"Agent LLM 调用失败: {e}")
                raise LLMError(f"Agent 调用失败: {e}")

            msg = response.choices[0].message

            # 没有工具调用 → LLM 给出最终答案，结束循环
            if not msg.tool_calls:
                answer = msg.content or ""
                logger.info(f"Agent 完成: {iteration} 轮, {len(trace)} 次工具调用")
                return {
                    "answer": answer,
                    "trace": trace,
                    "iterations": iteration,
                }

            # 有工具调用 → 把 assistant 的工具调用消息加入历史
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )

            # 逐个执行工具调用
            for tc in msg.tool_calls:
                tool_name = tc.function.name
                try:
                    arguments = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}

                logger.info(f"Agent 第{iteration}轮 调用工具: {tool_name}({arguments})")
                tool_result = self._execute_tool(tool_name, arguments)

                trace.append(
                    {
                        "step": len(trace) + 1,
                        "tool": tool_name,
                        "arguments": arguments,
                        "result_summary": self._summarize_result(tool_result),
                    }
                )

                # 工具结果回填给 LLM（role=tool）
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

        # 达到最大轮数仍未收敛 → 让 LLM 基于已有信息强制总结
        logger.warning(f"Agent 达到最大轮数 {max_iterations}，强制总结")
        final = self._force_summary(messages)
        return {"answer": final, "trace": trace, "iterations": max_iterations}

    # ───────────────────────── 工具实现 ─────────────────────────

    def _execute_tool(self, name: str, args: dict) -> dict:
        """工具分发器: 按名字执行对应工具，返回结构化结果"""
        try:
            if name == "search_policy":
                return self._tool_search_policy(args)
            if name == "compare_regions":
                return self._tool_compare_regions(args)
            if name == "get_statistics":
                return self._tool_get_statistics()
            if name == "list_regions":
                return self._tool_list_regions()
            return {"error": f"未知工具: {name}"}
        except Exception as e:
            logger.error(f"工具 {name} 执行失败: {e}")
            return {"error": f"工具执行失败: {e}"}

    def _tool_search_policy(self, args: dict) -> dict:
        """工具: 单地区/全局政策检索"""
        query = args.get("query", "")
        region = normalize_region(args.get("region"))
        chunks = self.retrieval_service.search(
            question=query, top_k=settings.TOP_K, region=region
        )
        return {
            "region": region,
            "region_name": get_region_name(region) or "全部地区",
            "found": len(chunks),
            "passages": [
                {
                    "title": c["document_title"],
                    "region": get_region_name(c.get("region")),
                    "content": c["content"][:300],
                    "similarity": round(c.get("similarity", 0), 3),
                }
                for c in chunks
            ],
        }

    def _tool_compare_regions(self, args: dict) -> dict:
        """工具: 跨地区对比检索"""
        query = args.get("query", "")
        regions = [normalize_region(r) for r in args.get("regions", [])]
        regions = [r for r in regions if r]
        region_chunks = self.retrieval_service.search_by_regions(
            question=query, regions=regions, top_k_per_region=3
        )
        return {
            "query": query,
            "regions": {
                get_region_name(r): [
                    {"title": c["document_title"], "content": c["content"][:250]}
                    for c in chunks
                ]
                for r, chunks in region_chunks.items()
            },
        }

    def _tool_get_statistics(self) -> dict:
        """工具: 系统统计查询"""
        total_docs = self.db.query(func.count(Document.id)).scalar() or 0
        total_chunks = self.db.query(func.count(DocumentChunk.id)).scalar() or 0
        total_queries = self.db.query(func.count(QueryLog.id)).scalar() or 0

        dist = (
            self.db.query(Document.region, func.count(Document.id))
            .group_by(Document.region)
            .all()
        )
        return {
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "total_queries": total_queries,
            "region_distribution": {
                get_region_name(r) or "未分类": cnt for r, cnt in dist
            },
        }

    def _tool_list_regions(self) -> dict:
        """工具: 列出支持的地区"""
        return {"regions": list_regions()}

    # ───────────────────────── 辅助 ─────────────────────────

    def _force_summary(self, messages: list[dict]) -> str:
        """达到最大轮数时，强制 LLM 基于已收集信息给出回答（不再给工具）"""
        messages.append(
            {
                "role": "user",
                "content": "请基于以上已经获取的信息，直接给出最终回答，不要再调用工具。",
            }
        )
        try:
            resp = self.llm_service.client.chat.completions.create(
                model=self.llm_service.model,
                messages=messages,
                temperature=0.3,
            )
            return resp.choices[0].message.content or "抱歉，未能完成本次查询。"
        except Exception as e:
            logger.error(f"Agent 强制总结失败: {e}")
            return "抱歉，处理超时，请简化问题后重试。"

    @staticmethod
    def _summarize_result(result: dict) -> str:
        """把工具结果压成一句话摘要（用于 trace 展示，避免 trace 太长）"""
        if "error" in result:
            return f"错误: {result['error']}"
        if "found" in result:
            return f"检索到 {result['found']} 条相关资料"
        if "regions" in result and isinstance(result["regions"], dict):
            return f"对比 {len(result['regions'])} 个地区"
        if "total_documents" in result:
            return f"文档 {result['total_documents']} 篇 / 问答 {result['total_queries']} 次"
        if "regions" in result:
            return f"支持 {len(result['regions'])} 个地区"
        return "完成"
