"""
文档加载器 - 把不同格式的文件读成纯文本

【职责】
处理 RAG 流程的第 1 步: 把文件内容提取成字符串，供后续分块用。

【支持格式】
- TXT/MD: 纯文本（自动识别 UTF-8/GBK 编码）
- PDF:    pypdf 提取文字（按页码标注）
- DOCX:   python-docx 提取段落和表格

【为什么是 staticmethod】
加载逻辑无状态，不依赖实例属性，直接当工具函数用。
"""
from pathlib import Path

from app.core.exceptions import DocumentProcessError
from app.core.logger import logger


class DocumentLoader:
    """统一的文档加载器入口"""

    SUPPORTED_FORMATS = {".txt", ".md", ".pdf", ".docx", ".doc"}

    @classmethod
    def load(cls, file_path: str | Path) -> str:
        """根据文件扩展名分发到对应的加载方法"""
        path = Path(file_path)
        if not path.exists():
            raise DocumentProcessError(f"文件不存在: {file_path}")

        suffix = path.suffix.lower()
        if suffix not in cls.SUPPORTED_FORMATS:
            raise DocumentProcessError(f"不支持的文件格式: {suffix}")

        logger.info(f"加载文档: {path.name} ({suffix})")

        try:
            if suffix in {".txt", ".md"}:
                return cls._load_text(path)
            elif suffix == ".pdf":
                return cls._load_pdf(path)
            elif suffix in {".docx", ".doc"}:
                return cls._load_docx(path)
        except Exception as e:
            raise DocumentProcessError(f"加载文档失败 {path.name}: {e}")

        return ""

    @staticmethod
    def _load_text(path: Path) -> str:
        """加载纯文本文件，自动尝试多种编码

        中文文件常见编码:
        - utf-8: 现代标准
        - gbk/gb18030: Windows 中文系统默认
        - latin-1: 兜底（任何字节都能解码，作为最后一道防线）
        """
        encodings = ["utf-8", "gbk", "gb18030", "latin-1"]
        for encoding in encodings:
            try:
                return path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise DocumentProcessError(f"无法识别文件编码: {path.name}")

    @staticmethod
    def _load_pdf(path: Path) -> str:
        """加载 PDF 文件，逐页提取文字

        注意:
        - 扫描版 PDF（图片）提取不到文字，需要 OCR
        - 加 [第N页] 标记，便于定位来源
        """
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        texts = []
        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text and text.strip():
                texts.append(f"[第{page_num}页]\n{text}")

        return "\n\n".join(texts)

    @staticmethod
    def _load_docx(path: Path) -> str:
        """加载 Word 文档，包括正文段落和表格"""
        from docx import Document as DocxDocument

        doc = DocxDocument(str(path))
        # 提取段落（过滤空行）
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

        # 提取表格内容（用 | 分隔单元格，保持可读性）
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)

        return "\n".join(paragraphs)

    @staticmethod
    def get_file_info(file_path: str | Path) -> dict:
        """提取文件元信息，写入 Document 表用"""
        path = Path(file_path)
        return {
            "file_name": path.name,
            "file_path": str(path.absolute()),
            "file_type": path.suffix.lower().lstrip("."),
            "file_size": path.stat().st_size if path.exists() else 0,
        }
