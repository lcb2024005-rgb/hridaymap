"""Pack the code for Kaggle: python kaggle/make_code_zip.py writes hridaymap-code.zip.

Holds only the hridaymap package, never scans or models.
"""
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
with zipfile.ZipFile(root / "hridaymap-code.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((root / "hridaymap").rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            z.write(f, f.relative_to(root).as_posix())
print("wrote", root / "hridaymap-code.zip")
