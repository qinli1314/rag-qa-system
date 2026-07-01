"""文本分块测试"""
import pytest

from app.services.text_splitter import TextSplitter


class TestTextSplitter:
    """文本分块器测试"""

    def test_short_text_not_split(self):
        """短文本不切分"""
        splitter = TextSplitter(chunk_size=500, chunk_overlap=50)
        text = "这是一段短文本。"
        chunks = splitter.split(text)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_empty_text(self):
        """空文本"""
        splitter = TextSplitter()
        assert splitter.split("") == []
        assert splitter.split("   ") == []

    def test_long_text_split(self):
        """长文本切分"""
        splitter = TextSplitter(chunk_size=50, chunk_overlap=10)
        text = "第一句话。第二句话。第三句话。第四句话。第五句话。" * 5
        chunks = splitter.split(text)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 50 + 10

    def test_chinese_sentence_split(self):
        """中文句子切分"""
        splitter = TextSplitter(chunk_size=30, chunk_overlap=5)
        text = "雄安新区规划。第一章总则。第二章规划。"
        chunks = splitter.split(text)
        assert len(chunks) >= 1

    def test_invalid_overlap(self):
        """无效重叠参数"""
        with pytest.raises(ValueError):
            TextSplitter(chunk_size=100, chunk_overlap=100)

    def test_clean_text(self):
        """文本清洗"""
        splitter = TextSplitter()
        text = "多余\n\n\n\n空行\t\t\t制表符   多空格"
        chunks = splitter.split(text)
        assert len(chunks) == 1
        assert "\n\n\n" not in chunks[0]
