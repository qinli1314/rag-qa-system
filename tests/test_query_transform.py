"""查询改写服务测试 - 主要测纯算法部分（RRF 融合、查询解析）

这些逻辑不依赖外部 API，可离线测试。
"""
from app.services.query_transform_service import QueryTransformService


class TestReciprocalRankFusion:
    """RRF 倒数排名融合测试"""

    def test_single_list_passthrough(self):
        """单列表融合后顺序不变"""
        lst = [{"chunk_id": 1}, {"chunk_id": 2}, {"chunk_id": 3}]
        fused = QueryTransformService.reciprocal_rank_fusion([lst])
        assert [d["chunk_id"] for d in fused] == [1, 2, 3]

    def test_consensus_ranks_first(self):
        """在多个列表里都靠前的文档，融合后应排最前"""
        list_a = [{"chunk_id": 1}, {"chunk_id": 2}, {"chunk_id": 3}]
        list_b = [{"chunk_id": 2}, {"chunk_id": 1}, {"chunk_id": 4}]
        fused = QueryTransformService.reciprocal_rank_fusion([list_a, list_b])
        # 1 和 2 都在两个列表里靠前，应排在只出现一次的 3、4 前面
        top_two = {fused[0]["chunk_id"], fused[1]["chunk_id"]}
        assert top_two == {1, 2}

    def test_all_docs_present(self):
        """融合结果包含所有去重后的文档"""
        list_a = [{"chunk_id": 1}, {"chunk_id": 2}]
        list_b = [{"chunk_id": 2}, {"chunk_id": 3}]
        fused = QueryTransformService.reciprocal_rank_fusion([list_a, list_b])
        ids = {d["chunk_id"] for d in fused}
        assert ids == {1, 2, 3}

    def test_rrf_score_attached(self):
        """每个融合结果都带 rrf_score"""
        lst = [{"chunk_id": 1}, {"chunk_id": 2}]
        fused = QueryTransformService.reciprocal_rank_fusion([lst])
        assert all("rrf_score" in d for d in fused)
        # 分数应降序
        scores = [d["rrf_score"] for d in fused]
        assert scores == sorted(scores, reverse=True)

    def test_empty_lists(self):
        """空输入返回空"""
        assert QueryTransformService.reciprocal_rank_fusion([]) == []
        assert QueryTransformService.reciprocal_rank_fusion([[]]) == []

    def test_higher_rank_scores_higher(self):
        """排名靠前的贡献分更高（验证 1/(k+rank) 公式方向）"""
        list_a = [{"chunk_id": 1}, {"chunk_id": 2}]
        fused = QueryTransformService.reciprocal_rank_fusion([list_a], k=60)
        score_map = {d["chunk_id"]: d["rrf_score"] for d in fused}
        assert score_map[1] > score_map[2]


class TestQueryListParsing:
    """LLM 输出 → 查询列表 的解析容错测试"""

    def test_plain_json_array(self):
        result = QueryTransformService._parse_query_list('["问题一", "问题二", "问题三"]')
        assert result == ["问题一", "问题二", "问题三"]

    def test_json_with_code_fence(self):
        """带 ```json 代码块围栏"""
        raw = '```json\n["查询A", "查询B"]\n```'
        result = QueryTransformService._parse_query_list(raw)
        assert result == ["查询A", "查询B"]

    def test_json_with_extra_text(self):
        """JSON 前后有多余说明文字"""
        raw = '这是改写结果：["查询X", "查询Y"] 以上。'
        result = QueryTransformService._parse_query_list(raw)
        assert "查询X" in result and "查询Y" in result

    def test_fallback_to_lines(self):
        """非 JSON 时按行解析兜底"""
        raw = "- 第一个查询问题\n- 第二个查询问题"
        result = QueryTransformService._parse_query_list(raw)
        assert len(result) >= 1

    def test_empty_strings_filtered(self):
        """空字符串被过滤"""
        result = QueryTransformService._parse_query_list('["有效查询", "", "  "]')
        assert "有效查询" in result
        assert "" not in result
