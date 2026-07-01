"""文档加载器测试"""
import tempfile
from pathlib import Path

import pytest

from app.core.exceptions import DocumentProcessError
from app.services.document_loader import DocumentLoader


class TestDocumentLoader:
    """文档加载器测试"""

    def test_load_txt(self):
        """加载 TXT 文件"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write("测试文档内容")
            temp_path = f.name

        try:
            content = DocumentLoader.load(temp_path)
            assert content == "测试文档内容"
        finally:
            Path(temp_path).unlink()

    def test_load_md(self):
        """加载 Markdown 文件"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as f:
            f.write("# 标题\n\n内容段落")
            temp_path = f.name

        try:
            content = DocumentLoader.load(temp_path)
            assert "# 标题" in content
            assert "内容段落" in content
        finally:
            Path(temp_path).unlink()

    def test_file_not_exists(self):
        """文件不存在"""
        with pytest.raises(DocumentProcessError, match="文件不存在"):
            DocumentLoader.load("/path/not/exists.txt")

    def test_unsupported_format(self):
        """不支持的格式"""
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            temp_path = f.name

        try:
            with pytest.raises(DocumentProcessError, match="不支持的文件格式"):
                DocumentLoader.load(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_get_file_info(self):
        """获取文件信息"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write("内容")
            temp_path = f.name

        try:
            info = DocumentLoader.get_file_info(temp_path)
            assert info["file_type"] == "txt"
            assert info["file_size"] > 0
            assert "file_name" in info
            assert "file_path" in info
        finally:
            Path(temp_path).unlink()
