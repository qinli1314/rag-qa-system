"""评估服务测试 - 测 LLM 输出 JSON 的解析容错（不依赖 API）"""
from app.services.evaluation_service import EvaluationService


class TestEvaluationJsonParsing:
    """评估裁判返回 JSON 的解析测试"""

    def test_plain_json(self):
        result = EvaluationService._parse_json('{"score": 0.9, "reason": "充分"}')
        assert result["score"] == 0.9
        assert result["reason"] == "充分"

    def test_json_with_code_fence(self):
        raw = '```json\n{"score": 0.75, "reason": "部分支持"}\n```'
        result = EvaluationService._parse_json(raw)
        assert result["score"] == 0.75

    def test_json_with_surrounding_text(self):
        raw = '评估结果如下：{"score": 1.0, "grounded": true} 完毕'
        result = EvaluationService._parse_json(raw)
        assert result["score"] == 1.0
        assert result["grounded"] is True

    def test_unparseable_returns_zero(self):
        """无法解析时返回 score=0，不抛异常"""
        result = EvaluationService._parse_json("这根本不是 JSON")
        assert result["score"] == 0

    def test_nested_arrays(self):
        raw = '{"score": 0.5, "unsupported_claims": ["论断1", "论断2"]}'
        result = EvaluationService._parse_json(raw)
        assert result["score"] == 0.5
        assert len(result["unsupported_claims"]) == 2
