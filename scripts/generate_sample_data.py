"""检查 4 地区示例数据是否就绪"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

REGIONS = ["beijing", "tianjin", "xiongan", "shijiazhuang"]
REGION_NAMES = {
    "beijing": "北京市",
    "tianjin": "天津市",
    "xiongan": "雄安新区",
    "shijiazhuang": "石家庄市",
}


def main():
    """检查 data/raw 下的示例数据"""
    data_dir = Path(__file__).parent.parent / "data" / "raw"

    print(f"检查目录: {data_dir}\n")
    total = 0

    for region in REGIONS:
        region_dir = data_dir / region
        if not region_dir.exists():
            print(f"  {REGION_NAMES[region]}: 目录不存在")
            continue

        files = list(region_dir.rglob("*.txt"))
        total += len(files)
        print(f"  {REGION_NAMES[region]} ({region}): {len(files)} 个文档")
        for f in files:
            rel = f.relative_to(region_dir)
            size_kb = f.stat().st_size / 1024
            print(f"    - {rel} ({size_kb:.1f} KB)")

    print(f"\n共 {total} 个示例文档")
    print(f"\n下一步: python scripts/import_documents.py --dir data/raw --auto-tag")


if __name__ == "__main__":
    main()
