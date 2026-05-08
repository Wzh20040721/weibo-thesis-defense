"""Clean up describe directory."""
import shutil
from pathlib import Path

describe_dir = Path(r"D:\LearningResources\毕业论文\data\describe")

if describe_dir.exists():
    for item in describe_dir.iterdir():
        if item.is_file():
            item.unlink()
            print(f"Deleted file: {item}")
        elif item.is_dir():
            shutil.rmtree(item)
            print(f"Deleted directory: {item}")
    print(f"\nCleaned up describe directory: {describe_dir}")
else:
    print(f"Describe directory does not exist: {describe_dir}")
