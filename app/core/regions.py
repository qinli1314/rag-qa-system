"""
京津冀地区常量定义

【为什么独立成模块】
- 4 地区相关的代码会散落在各处（DB 模型、Schema 校验、SQL 过滤、Prompt 构建）
- 集中定义避免硬编码字符串，未来扩展（廊坊、保定）只需改这一个文件

【设计要点】
- 用 enum 统一地区代码（避免拼写错误）
- 提供"中文名→代码"和"代码→中文名"双向映射
- normalize_region 接受多种输入（代码/中文名/简称），统一转为标准代码
"""
from enum import Enum


class Region(str, Enum):
    """支持的地区代码枚举

    继承 str 后可以直接当字符串使用：Region.BEIJING == "beijing"
    """

    BEIJING = "beijing"
    TIANJIN = "tianjin"
    XIONGAN = "xiongan"
    SHIJIAZHUANG = "shijiazhuang"


REGION_NAMES: dict[str, str] = {
    Region.BEIJING.value: "北京市",
    Region.TIANJIN.value: "天津市",
    Region.XIONGAN.value: "雄安新区",
    Region.SHIJIAZHUANG.value: "石家庄市",
}

REGION_SHORT: dict[str, str] = {
    Region.BEIJING.value: "京",
    Region.TIANJIN.value: "津",
    Region.XIONGAN.value: "雄安",
    Region.SHIJIAZHUANG.value: "石",
}

# 反向索引: 中文名/简称 → 标准代码
# 用户传 "北京市" / "京" / "beijing" 都能正确识别
_NAME_TO_CODE: dict[str, str] = {
    name: code for code, name in REGION_NAMES.items()
}
_NAME_TO_CODE.update({short: code for code, short in REGION_SHORT.items()})


def normalize_region(value: str | None) -> str | None:
    """规范化地区输入为标准代码

    支持以下输入形式（统一返回 "beijing" 这样的代码）:
      - "beijing" / "Beijing" / "BEIJING"  (代码，大小写不敏感)
      - "北京市"                            (中文全称)
      - "京"                                (简称)

    无法识别时返回 None，调用方可据此判断是否做过滤。
    """
    if not value:
        return None
    value = value.strip().lower()
    if value in REGION_NAMES:  # 已是标准代码
        return value
    return _NAME_TO_CODE.get(value) or _NAME_TO_CODE.get(value.capitalize())


def get_region_name(code: str | None) -> str | None:
    """代码 → 中文名 (展示给用户用)"""
    if not code:
        return None
    return REGION_NAMES.get(code, code)


def list_regions() -> list[dict]:
    """返回完整地区列表，前端下拉框直接用"""
    return [
        {"code": code, "name": REGION_NAMES[code], "short": REGION_SHORT[code]}
        for code in REGION_NAMES
    ]
