"""
文本分块器 - RAG 中最影响检索质量的环节之一

【为什么要分块】
- 长文档（几千字）整体向量化会丢失局部细节
- LLM 的 context window 有限，不能把整本书都塞进去
- 检索时按"段落级别"返回更精准

【分块策略对比】
- 固定字符切: 简单粗暴，会切断句子
- 按段落切: 段落长度差异大，不可控
- 本实现: 句子级切分 + 大小约束 + 重叠 ← 综合最优

【关键参数】
- chunk_size=500: 单块约 500 字（约 200-300 个 token）
- chunk_overlap=50: 相邻块重叠 50 字（防止跨块信息丢失）

【中文分句难点】
中文没有空格，必须按 "。！？" 这种标点切分。
英文的 NLTK/spaCy 分句工具对中文效果不好，所以这里手写。
"""
import re

from app.core.config import settings
from app.core.logger import logger


class TextSplitter:
    """中文友好的文本分块器"""

    # 句子结束符（中英文都包含）
    SENTENCE_ENDS = ["。", "！", "？", "\n\n", ".", "!", "?"]

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

        if self.chunk_overlap >= self.chunk_size:
            # 重叠超过块大小会导致死循环
            raise ValueError("chunk_overlap 必须小于 chunk_size")

    def split(self, text: str) -> list[str]:
        """主入口: 把长文本切成 chunk 列表"""
        if not text or not text.strip():
            return []

        text = self._clean_text(text)

        # 短文本直接整体返回，没必要切
        if len(text) <= self.chunk_size:
            return [text]

        # 三步: 清洗 → 按句切分 → 按大小聚合
        sentences = self._split_into_sentences(text)
        chunks = self._merge_sentences(sentences)

        logger.debug(f"文本切分完成: {len(text)} 字符 -> {len(chunks)} 块")
        return chunks

    @staticmethod
    def _clean_text(text: str) -> str:
        """文本清洗

        - 多余空行合并: \n\n\n\n → \n\n
        - 多余空格合并: 多个空格 → 单个空格
        - 行首行尾去空白
        """
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"^\s+|\s+$", "", text, flags=re.MULTILINE)
        return text.strip()

    def _split_into_sentences(self, text: str) -> list[str]:
        """按句子切分，保留分隔符

        re.split + 捕获组让分隔符也保留下来:
        "你好。我是。" → ["你好", "。", "我是", "。", ""]
        然后两两合并成: ["你好。", "我是。"]
        """
        pattern = r"([。！？\.!?])"
        parts = re.split(pattern, text)

        sentences = []
        i = 0
        while i < len(parts):
            sentence = parts[i]
            if i + 1 < len(parts) and parts[i + 1] in "。！？.!?":
                sentence += parts[i + 1]
                i += 2
            else:
                i += 1

            # 段落分隔符 \n\n 当作硬边界处理
            if "\n\n" in sentence:
                paragraphs = sentence.split("\n\n")
                sentences.extend(p for p in paragraphs if p.strip())
            elif sentence.strip():
                sentences.append(sentence.strip())

        return sentences

    def _merge_sentences(self, sentences: list[str]) -> list[str]:
        """把句子聚合成 chunk

        贪心策略: 不断累加句子，直到接近 chunk_size 就开始新块
        新块开头加入前一块末尾的 overlap 字符，保留上下文
        """
        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            # 单句超长（罕见，比如没标点的整段），强制硬切
            if sentence_len > self.chunk_size:
                if current_chunk:
                    chunks.append("".join(current_chunk))
                    current_chunk = []
                    current_length = 0

                sub_chunks = self._split_long_sentence(sentence)
                chunks.extend(sub_chunks)
                continue

            # 当前块还能装下，继续累加
            if current_length + sentence_len <= self.chunk_size:
                current_chunk.append(sentence)
                current_length += sentence_len
            else:
                # 装不下了，封存当前块，开始新块
                if current_chunk:
                    chunks.append("".join(current_chunk))

                # 新块以 overlap 开头，保留上下文连贯性
                overlap_text = self._get_overlap(current_chunk)
                current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                current_length = len(overlap_text) + sentence_len

        # 收尾: 最后一个块也要加入
        if current_chunk:
            chunks.append("".join(current_chunk))

        return [c for c in chunks if c.strip()]

    def _split_long_sentence(self, sentence: str) -> list[str]:
        """切超长句（无标点的极端情况），按字符硬切"""
        chunks = []
        for i in range(0, len(sentence), self.chunk_size - self.chunk_overlap):
            chunk = sentence[i : i + self.chunk_size]
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def _get_overlap(self, current_chunk: list[str]) -> str:
        """从当前块末尾取 overlap_size 字符，作为下一块的开头"""
        if not current_chunk or self.chunk_overlap <= 0:
            return ""

        full_text = "".join(current_chunk)
        if len(full_text) <= self.chunk_overlap:
            return full_text

        return full_text[-self.chunk_overlap :]
