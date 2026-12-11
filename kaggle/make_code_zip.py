"""Pack the code for Kaggle: python kaggle/make_code_zip.py writes hridaymap-code.zip.

Holds only the hridaymap package, never scans or models.
"""
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
with zipfile.ZipFile(root / "hridaymap-code.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((root / "hridaymap").rglob("*")):
        if not f.is_file() or f.is_symlink() or "__pycache__" in f.parts:
            continue
        # Bundle only Python source and the workstation's public assets.
        relative = f.relative_to(root)
        static = relative.parent.as_posix() == "hridaymap/web/static"
        if f.suffix == ".py" or (static and f.name in {
            "index.html", "style.css", "app.js", "viewer-lib.js", "three-LICENSE.txt",
        }):
            z.write(f, relative.as_posix())
print("wrote", root / "hridaymap-code.zip")
