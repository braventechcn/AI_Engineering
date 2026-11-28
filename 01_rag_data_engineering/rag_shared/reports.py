"""实验报告的原子写入。"""

import os
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def save_json(path, value):
    """先在同目录完成序列化，再替换目标，避免留下部分写入的结果。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        try:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, path)
