"""用临时 CSV/XLSX 调用课程的上传函数，检查转换后的物理行是否仍对应记录。"""

import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from docx import Document
from llama_index.core import SimpleDirectoryReader

from src.config import PROJECT
from src.loaders import DirectoryLoader


def check():
    """
    在临时文件上运行课程表格转换器，并对比普通记录与多行单元格的切分结果

    Returns:
        按表格格式和单元格类型分组的实际读取结果
    """
    source = PROJECT / 'references/week03代码合集/week03-local-rag/upload_file.py'
    spec = importlib.util.spec_from_file_location('course_upload', source)
    upload = importlib.util.module_from_spec(spec)
    # 仅替换界面消息。文件读取和转换执行课程源码。
    with patch.dict('sys.modules', gradio=SimpleNamespace(Info=lambda message: None)):
        spec.loader.exec_module(upload)
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        upload.STRUCTURED_FILE_PATH = root / 'structured'
        upload.STRUCTURED_FILE_PATH.mkdir()
        for ext in ['csv', 'xlsx']:
            for label, note in [('plain', '需要联网'), ('multiline', '需要联网\n仅部分机型')]:
                path = root / f'input.{ext}'
                frame = pd.DataFrame({'功能': ['翻译', '摘要'], '条件': [note, '需要授权']})
                if ext == 'csv':
                    frame.to_csv(path, index=False)
                else:
                    frame.to_excel(path, index=False)
                case = f'{ext}_{label}'
                upload.upload_structured_file([SimpleNamespace(name=str(path))], case)
                docs = SimpleDirectoryReader(upload.STRUCTURED_FILE_PATH / case).load_data()
                # create_structured_db 对转换后的文本逐行构造 TextNode。
                result[case] = [line for d in docs for line in d.get_content().split('\n') if line.strip()]
        word_dir = root / 'word'
        word_dir.mkdir()
        doc = Document()
        table = doc.add_table(rows=0, cols=2)
        for name, condition in [('功能', '条件'), ('翻译', '需要联网\n仅部分机型'), ('摘要', '需要授权')]:
            cells = table.add_row().cells
            cells[0].text, cells[1].text = name, condition
        doc.save(word_dir / '示例.docx')
        result['docx_multiline_explicit'] = [d.text for d in DirectoryLoader().load_data(word_dir)]
    return result


if __name__ == '__main__':
    print(json.dumps(check(), indent=2, ensure_ascii=False))
