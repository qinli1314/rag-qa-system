"""Agent 工具定义测试 - 校验 Function Calling 工具 schema 结构正确"""
from app.services.agent_service import TOOLS_SPEC, AgentService


class TestAgentToolsSpec:
    """工具 schema 结构校验（确保符合 OpenAI tools 格式）"""

    def test_all_tools_have_required_fields(self):
        """每个工具都有 type=function 和 function.name/description"""
        for tool in TOOLS_SPEC:
            assert tool["type"] == "function"
            fn = tool["function"]
            assert "name" in fn
            assert "description" in fn
            assert "parameters" in fn

    def test_expected_tools_present(self):
        """四个预期工具都存在"""
        names = {t["function"]["name"] for t in TOOLS_SPEC}
        assert names == {
            "search_policy",
            "compare_regions",
            "get_statistics",
            "list_regions",
        }

    def test_region_enum_consistent(self):
        """search_policy 的 region enum 与系统支持的地区一致"""
        search_tool = next(
            t for t in TOOLS_SPEC if t["function"]["name"] == "search_policy"
        )
        region_enum = search_tool["function"]["parameters"]["properties"]["region"][
            "enum"
        ]
        assert set(region_enum) == {"beijing", "tianjin", "xiongan", "shijiazhuang"}

    def test_compare_requires_regions(self):
        """compare_regions 把 regions 列为必填"""
        compare_tool = next(
            t for t in TOOLS_SPEC if t["function"]["name"] == "compare_regions"
        )
        required = compare_tool["function"]["parameters"]["required"]
        assert "regions" in required


class TestResultSummary:
    """工具结果摘要测试（用于 trace 展示）"""

    def test_error_summary(self):
        assert "错误" in AgentService._summarize_result({"error": "失败了"})

    def test_search_summary(self):
        s = AgentService._summarize_result({"found": 3, "passages": []})
        assert "3" in s

    def test_statistics_summary(self):
        s = AgentService._summarize_result(
            {"total_documents": 12, "total_queries": 5}
        )
        assert "12" in s
