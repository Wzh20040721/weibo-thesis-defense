from pathlib import Path
import traceback
import pymupdf4llm

# 你的 PDF 目录
INPUT_DIRS = [
    Path(r"D:\IntrestingProgrem\clawbot\workspace\wzh毕业论文\参考文献\papers_score_0.5-0.8"),
    Path(r"D:\IntrestingProgrem\clawbot\workspace\wzh毕业论文\参考文献\papers_score_0.8-0.9"),
    Path(r"D:\IntrestingProgrem\clawbot\workspace\wzh毕业论文\参考文献\papers_score_0.9+"),
    Path(r"D:\IntrestingProgrem\clawbot\workspace\wzh毕业论文\参考文献\papers_score_below_0.5"),
]


def convert_one_pdf(pdf_path: Path, output_dir: Path) -> bool:
    """
    将单个 PDF 转成 Markdown，输出到指定目录。
    成功返回 True，失败返回 False。
    """
    md_path = output_dir / f"{pdf_path.stem}.md"

    try:
        markdown_text = pymupdf4llm.to_markdown(str(pdf_path))

        with open(md_path, "w", encoding="utf-8") as f:
            f.write(markdown_text)

        print(f"✅ 成功: {pdf_path.name} -> {md_path}")
        return True

    except Exception as e:
        print(f"❌ 失败: {pdf_path}")
        print(f"   错误: {e}")
        return False


def process_folder(folder: Path):
    """
    处理一个文件夹内的所有 PDF，导出到该文件夹下的 md 子目录。
    """
    if not folder.exists():
        print(f"⚠️ 文件夹不存在: {folder}")
        return

    output_dir = folder / "md"
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        print(f"⚠️ 未找到 PDF: {folder}")
        return

    print(f"\n📁 开始处理文件夹: {folder}")
    print(f"📄 共找到 {len(pdf_files)} 个 PDF")
    print(f"📂 输出目录: {output_dir}\n")

    success_count = 0
    fail_count = 0

    for index, pdf_path in enumerate(pdf_files, start=1):
        print(f"[{index}/{len(pdf_files)}] 正在处理: {pdf_path.name}")
        ok = convert_one_pdf(pdf_path, output_dir)
        if ok:
            success_count += 1
        else:
            fail_count += 1

    print(f"\n✅ 文件夹处理完成: {folder}")
    print(f"   成功: {success_count}")
    print(f"   失败: {fail_count}")


def main():
    print("🚀 开始批量 PDF -> Markdown")
    for folder in INPUT_DIRS:
        process_folder(folder)
    print("\n🎉 全部完成")


if __name__ == "__main__":
    main()