#!/usr/bin/env python3
"""마크다운 보고서 원고를 파일 하나짜리 HTML 로 만든다.

  python tools/md2html.py reports/candidates_src.md reports/candidates_1204.html --title "…"

- `{{include 경로}}` 한 줄은 그 파일 내용으로 바뀐다 (원고 파일 기준 상대 경로).
  `{{include 경로 +1 notitle}}` 처럼 쓰면 제목 단계를 한 칸 내리고 첫 줄의 문서 제목을 뺀다.
- 그림(png·jpg)은 base64 로 넣어 파일 하나로 열린다. 영상(mp4)은 상대 경로 링크로 둔다.
- 색은 파랑·녹색·회색만 쓴다.
"""
import argparse
import base64
import mimetypes
import re
from pathlib import Path

import markdown

CSS = """
:root{--blue:#2f6fb5;--green:#2e8b57;--gray:#6b6b6b;--line:#d9dde3;--bg:#f6f8fa}
*{box-sizing:border-box}
body{font-family:"Noto Sans KR","Noto Sans CJK KR","Apple SD Gothic Neo","Malgun Gothic",sans-serif;color:#1f2328;
     line-height:1.65;max-width:1040px;margin:0 auto;padding:28px 22px 80px;font-size:15.5px;word-break:keep-all}
h1{font-size:1.75em;border-bottom:3px solid var(--blue);padding-bottom:.3em;margin-top:0}
h2{font-size:1.32em;margin-top:2.2em;padding:.35em .6em;background:var(--bg);border-left:5px solid var(--blue)}
h3{font-size:1.1em;margin-top:1.7em;color:var(--blue)}
h4{font-size:1em;margin-top:1.3em;color:var(--green)}
table{border-collapse:collapse;margin:.8em 0 1.1em;font-size:.93em;display:block;overflow-x:auto;max-width:100%}
th,td{border:1px solid var(--line);padding:.38em .65em;text-align:left;vertical-align:top}
th{background:var(--bg);font-weight:600;white-space:nowrap}
tr:nth-child(even) td{background:#fbfcfd}
img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:4px;margin:.4em 0}
code{background:var(--bg);padding:.08em .35em;border-radius:3px;font-size:.9em}
pre{background:var(--bg);padding:.8em 1em;border-radius:5px;overflow-x:auto;font-size:.86em}
pre code{padding:0;background:none}
blockquote{margin:1em 0;padding:.6em 1em;border-left:5px solid var(--green);background:#f1f8f4;color:#1f2328}
blockquote p{margin:.3em 0}
ul,ol{padding-left:1.4em}
li{margin:.18em 0}
a{color:var(--blue)}
hr{border:0;border-top:1px solid var(--line);margin:2em 0}
.meta{color:var(--gray);font-size:.9em}
"""


def expand(text, base):
    def sub(m):
        parts = m.group(1).split()
        p = (base / parts[0]).resolve()
        body = expand(p.read_text(encoding="utf-8"), p.parent)
        if "notitle" in parts:  # 첫 줄의 문서 제목(# …)을 뺀다
            body = re.sub(r"\A# .*\n", "", body)
        for o in parts[1:]:
            if re.fullmatch(r"\+\d", o):  # 제목 단계를 그만큼 내린다
                body = re.sub(r"^(#+ )", "#" * int(o[1]) + r"\1", body, flags=re.M)
        return body
    return re.sub(r"^\{\{include (.+?)\}\}\s*$", sub, text, flags=re.M)


def embed(html, base):
    def sub(m):
        src = m.group(1)
        if src.startswith(("http:", "https:", "data:")):
            return m.group(0)
        p = (base / src).resolve()
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        return f'src="data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"'
    return re.sub(r'(?<=<img )([^>]*?)src="([^"]+)"', lambda m: m.group(1) + sub(re.match(r'src="([^"]+)"', 'src="' + m.group(2) + '"')), html)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--title", default="보고서")
    a = ap.parse_args()
    src = Path(a.src)
    text = expand(src.read_text(encoding="utf-8"), src.parent)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    body = embed(body, src.parent)
    Path(a.out).write_text(
        f'<!DOCTYPE html>\n<html lang="ko"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{a.title}</title>'
        f"<style>{CSS}</style></head><body>\n{body}\n</body></html>\n", encoding="utf-8")
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
