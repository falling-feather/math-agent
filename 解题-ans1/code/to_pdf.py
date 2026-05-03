"""Convert paper.md -> paper.html -> paper.pdf (via msedge --headless)."""
from pathlib import Path
import markdown
import subprocess
import shutil
import os

ROOT = Path(__file__).resolve().parent.parent
MD = ROOT / "paper.md"
HTML = ROOT / "paper.html"
PDF = ROOT / "paper.pdf"

text = MD.read_text(encoding="utf-8")
body = markdown.markdown(
    text,
    extensions=["tables", "fenced_code", "toc", "codehilite"],
)

css = """
@page { size: A4; margin: 18mm 16mm; }
html, body {
  font-family: "Microsoft YaHei", "微软雅黑", "Segoe UI", sans-serif;
  font-size: 10.5pt; line-height: 1.55; color: #1f1f1f;
}
h1 { font-size: 20pt; border-bottom: 2px solid #444; padding-bottom: 4px; }
h2 { font-size: 15pt; margin-top: 1.4em; border-bottom: 1px solid #aaa; padding-bottom: 3px; }
h3 { font-size: 12.5pt; margin-top: 1.2em; }
h4 { font-size: 11pt; }
code, pre { font-family: "Cascadia Mono", "Consolas", monospace; font-size: 9.5pt; }
pre { background: #f5f5f5; padding: 8px 10px; border-radius: 4px; overflow-x: auto;
      border: 1px solid #ddd; white-space: pre-wrap; word-break: break-word; }
code { background: #f0f0f0; padding: 1px 4px; border-radius: 3px; }
pre code { background: transparent; padding: 0; }
table { border-collapse: collapse; margin: 8px 0; width: 100%; font-size: 10pt; }
th, td { border: 1px solid #888; padding: 4px 8px; text-align: left; }
th { background: #efefef; }
img { max-width: 100%; height: auto; display: block; margin: 8px auto; }
blockquote { border-left: 3px solid #888; margin: 8px 0; padding: 4px 12px; color: #444;
             background: #fafafa; }
a { color: #0a58a4; text-decoration: none; }
hr { border: 0; border-top: 1px solid #bbb; margin: 16px 0; }
"""

html = f"""<!DOCTYPE html>
<html lang="zh-cn"><head><meta charset="utf-8">
<title>多层建筑紧急疏散清扫路径优化模型</title>
<style>{css}</style></head>
<body>{body}</body></html>"""

HTML.write_text(html, encoding="utf-8")
print(f"[1/2] HTML 写入: {HTML}")

# 找 msedge.exe
candidates = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
edge = next((p for p in candidates if Path(p).exists()), None)
if edge is None:
    edge = shutil.which("msedge") or shutil.which("chrome")
if edge is None:
    raise SystemExit("未找到 msedge.exe / chrome.exe")

print(f"[2/2] 调用浏览器: {edge}")
url = HTML.resolve().as_uri()
subprocess.run([
    edge, "--headless=new", "--disable-gpu", "--no-sandbox",
    f"--print-to-pdf={PDF}", "--print-to-pdf-no-header",
    "--no-pdf-header-footer", url,
], check=True)
print(f"PDF 已生成: {PDF}  ({PDF.stat().st_size/1024:.1f} KB)")
