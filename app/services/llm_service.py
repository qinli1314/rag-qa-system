"""
通义千问 LLM 服务 - RAG 中的 G (Generation)

【RAG 流程中的位置】
检索到的相关 chunk → [本模块] → 生成最终回答给用户

【两种生成模式】
1. generate(): 普通问答 - 检索 chunks 拼接成 context，让 LLM 基于 context 回答
2. generate_compare(): 对比问答 - 多地区 chunks 分组 context，让 LLM 做横向对比

【为什么要 SYSTEM_PROMPT】
- 给 LLM 一个"角色设定"和"行为准则"
- 强约束: "不得编造"、"必须基于参考资料"、"标明来源"
- 防止幻觉是 RAG 的核心痛点，全靠 Prompt 工程压制

【流式输出（SSE）】
generate_stream() 返回异步生成器，逐 token 吐字。
前端用 SSE 实时显示，体验类似 ChatGPT 打字效果。

【为什么用 OpenAI 兼容协议】
和 embedding_service.py 同样的考虑: 通用、稳定、易切换。
"""
import asyncio
from typing import AsyncGenerator

from openai import OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.core.exceptions import LLMError
from app.core.logger import logger
from app.core.regions import get_region_name


# ══════════════════════════════════════════════
# 系统 Prompt: 给 LLM 的角色定位（普通问答用）
# 关键约束: 严格基于参考资料、不编造、标明来源
# ══════════════════════════════════════════════
SYSTEM_PROMPT = """你是京津冀政务文档智能问答助手，专门为政府工作人员、求职者和企业提供准确、专业的政策文档解答服务。

服务范围：北京市、天津市、雄安新区、石家庄市的政务政策。

你的职责：
1. 严格基于提供的"参考资料"回答用户问题
2. 回答必须准确、客观、专业，符合政务表达规范
3. 引用具体的政策条款时，请标明来源文档及所属地区
4. 如果参考资料中没有相关信息，请直接说明"根据现有资料无法回答该问题"，不要编造内容
5. 对于跨地区政策差异，应明确指出差异点

回答要求：
- 使用规范的书面语，避免口语化表达
- 结构清晰，可使用条目化的方式呈现
- 必要时引用文档中的关键原文
- 控制回答长度，避免冗余
- 涉及具体地区时明确标注（如"在北京市"、"在雄安新区"）
"""


# ══════════════════════════════════════════════
# 对比 Prompt: 引导 LLM 做横向对比（对比问答用）
# 强调: 客观、表格化、不做主观推荐
# ══════════════════════════════════════════════
COMPARE_SYSTEM_PROMPT = """你是京津冀政务政策对比分析助手，擅长分析比较北京、天津、雄安、石家庄等地的政策差异。

你的职责：
1. 严格基于"各地区参考资料"进行对比分析，不编造未列明的政策细节
2. 客观呈现各地区的政策异同，不主观评价孰优孰劣
3. 对比结构清晰，建议采用"分点 + 表格 + 总结"的方式
4. 如某地区资料缺失，直接说明"暂无该地区相关资料"

回答要求：
- 先分别列出各地区的政策要点
- 再总结关键差异点（落户门槛、补贴金额、申请条件等）
- 最后可给出适用人群建议（基于政策本身，不做主观推荐）
"""


# 普通问答用的 user prompt 模板（context 由检索结果拼接而来）
USER_PROMPT_TEMPLATE = """请根据以下参考资料回答用户问题。

【参考资料】
{context}

【用户问题】
{question}

【回答】
"""


# 对比问答用的 user prompt 模板（regions_context 按地区分块组织）
COMPARE_USER_PROMPT_TEMPLATE = """请对比以下各地区的政策资料，回答用户的对比问题。

{regions_context}

【对比问题】
{question}

【对比分析】
"""


def _is_retryable(exc: BaseException) -> bool:
    """认证类错误（401/403）不重试，避免浪费时间和配额"""
    msg = str(exc)
    if any(k in msg for k in ["401", "403", "Unauthorized", "Forbidden", "invalid_api_key"]):
        return False
    return True


class LLMService:
    """通义千问大模型服务（OpenAI 兼容模式）"""

    def __init__(self):
        if not settings.DASHSCOPE_API_KEY:
            raise LLMError("DASHSCOPE_API_KEY 未配置")

        # 与 embedding_service 复用同一套 base_url 逻辑
        base_url = settings.DASHSCOPE_BASE_URL or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        self.client = OpenAI(
            api_key=settings.DASHSCOPE_API_KEY,
            base_url=base_url,
        )
        self.model = settings.QWEN_MODEL

    @staticmethod
    def build_context(chunks: list[dict]) -> str:
        """把检索到的 chunks 拼成一段 context 文本

        格式: 【资料1】[北京市] 文档标题（部门）\n 内容...
        在每段标注地区，让 LLM 知道每条资料属于哪个地方。
        """
        if not chunks:
            return "（无相关参考资料）"

        context_parts = []
        for idx, chunk in enumerate(chunks, 1):
            doc_title = chunk.get("document_title", "未知文档")
            content = chunk.get("content", "")
            department = chunk.get("department", "")
            region_name = get_region_name(chunk.get("region")) or ""

            header = f"【资料{idx}】"
            if region_name:
                header += f"[{region_name}] "
            header += doc_title
            if department:
                header += f"（{department}）"

            context_parts.append(f"{header}\n{content}")

        return "\n\n".join(context_parts)

    @staticmethod
    def build_compare_context(region_chunks: dict[str, list[dict]]) -> str:
        """把多地区检索结果按地区分组拼接

        与 build_context 区别: 这里按地区分大段，每段下面是该地区的资料。
        让 LLM 看到每个地区有什么资料，便于做对比。
        """
        sections = []
        for region_code, chunks in region_chunks.items():
            region_name = get_region_name(region_code) or region_code
            if not chunks:
                # 关键: 显式告诉 LLM 该地区无资料，避免它编造
                sections.append(f"【{region_name}】\n（暂无该地区相关资料）")
                continue

            chunk_texts = []
            for idx, chunk in enumerate(chunks, 1):
                title = chunk.get("document_title", "未知文档")
                content = chunk.get("content", "")
                chunk_texts.append(f"  资料{idx} - {title}：\n  {content}")

            sections.append(f"【{region_name}】\n" + "\n\n".join(chunk_texts))

        # 用一行等号分隔不同地区，视觉边界清晰
        return "\n\n" + ("\n\n" + "=" * 40 + "\n\n").join(sections)

    def _build_messages(self, question: str, context_chunks: list[dict]) -> list[dict]:
        """构建 ChatCompletion 标准消息格式

        OpenAI 协议: messages = [{"role": "system|user|assistant", "content": "..."}]
        """
        context = self.build_context(context_chunks)
        user_prompt = USER_PROMPT_TEMPLATE.format(context=context, question=question)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    def generate(
        self,
        question: str,
        context_chunks: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 2000,
    ) -> str:
        """普通问答生成

        参数解读:
        - temperature=0.3: 低温度让回答更稳定、确定（政务场景需要严肃）
                          高温度（>0.7）适合创意写作
        - max_tokens=2000: 限制回答长度，约 1500 中文字符
        """
        messages = self._build_messages(question, context_chunks)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            answer = response.choices[0].message.content or ""
            usage = response.usage
            logger.info(
                f"LLM 生成完成, tokens={usage.total_tokens if usage else 'N/A'}"
            )
            return answer
        except Exception as e:
            logger.error(f"LLM 调用错误: {e}")
            raise LLMError(f"生成回答失败: {e}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    def generate_compare(
        self,
        question: str,
        region_chunks: dict[str, list[dict]],
        temperature: float = 0.3,
        max_tokens: int = 3000,  # 对比回答更长，需要更大配额
    ) -> str:
        """跨地区对比生成

        与 generate 的区别:
        - 用 COMPARE_SYSTEM_PROMPT（强调对比分析）
        - context 按地区分组（让 LLM 知道每段属于哪个地区）
        - max_tokens 更大（对比通常包含表格 + 总结，比单地区回答长）
        """
        regions_context = self.build_compare_context(region_chunks)
        user_prompt = COMPARE_USER_PROMPT_TEMPLATE.format(
            regions_context=regions_context, question=question
        )
        messages = [
            {"role": "system", "content": COMPARE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            answer = response.choices[0].message.content or ""
            usage = response.usage
            logger.info(
                f"LLM 对比生成完成, regions={list(region_chunks.keys())}, "
                f"tokens={usage.total_tokens if usage else 'N/A'}"
            )
            return answer
        except Exception as e:
            logger.error(f"LLM 对比生成错误: {e}")
            raise LLMError(f"对比生成失败: {e}")

    async def generate_stream(
        self,
        question: str,
        context_chunks: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 2000,
    ) -> AsyncGenerator[str, None]:
        """流式生成 - 逐 token 返回（前端 SSE 实时打字效果）

        与同步版本区别:
        - stream=True 让 API 返回 ServerSentEvents
        - 用 async generator 逐块吐出 token，前端边收边显示
        - 体感响应快得多（首 token 延迟 < 1s）
        """
        messages = self._build_messages(question, context_chunks)

        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )

            for chunk in stream:
                if not chunk.choices:
                    continue
                # 流式返回中，每个 chunk 的 delta 是新增 token
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield content
                # 让出事件循环，避免阻塞
                await asyncio.sleep(0)
        except Exception as e:
            logger.error(f"流式生成错误: {e}")
            raise LLMError(f"流式生成失败: {e}")

    async def generate_async(
        self,
        question: str,
        context_chunks: list[dict],
        temperature: float = 0.3,
    ) -> str:
        """异步生成"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.generate, question, context_chunks, temperature
        )


_llm_service: LLMService | None = None


def get_llm_service() -> LLMService:
    """获取 LLM 服务单例"""
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
