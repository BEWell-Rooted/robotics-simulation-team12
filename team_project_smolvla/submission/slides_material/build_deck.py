"""12조 10분 발표 PPT 생성기 (python-pptx).

    python build_deck.py [출력.pptx]

디자인은 과제 2 발표 덱(Toy2Box, Slides 아티팩트)과 같은 템플릿이다:
크림 배경 · 적갈색 강조 · 세리프 제목 위 5px 막대 · 아래 출처 줄과 "NN / TT" 쪽 번호.
좌표는 템플릿과 같은 1920x1080 px 로 쓰고, 글자 크기도 px (pt = px / 2) 로 쓴다.

숫자는 numbers.json 에서 읽는다. W·P 의 dell05 공식 1회차 결과는 results_final.json 이 있으면 읽는다:
    {"W": {"total": int, "per_task": {"T1": int, ...}, "stages": {"approach","grasp","transport","place_manipulate","timeout"}},
     "P": {...같은 모양...}, "final": "W" · "P" · "K" (K = 경한 10만 step; "K": {...} 로 다시 잰 값을 줄 수 있다),
     "summary_lines": [문장, ...], "success_video": "최종 모델 T3 seed 100000 성공 mp4 경로", "conclusion": [문장, ...]}
선택 키: K_label, final_where, success_video_caption, success_video_poster_sec, base_video, base_video_caption, pair_msg.
파일이 없으면 W·P 자리는 "평가 중" 으로 남는다. 결과가 나오면 파일만 채우고 다시 돌린다.
영상 사본과 그림은 make_clips.py 가 만든다 (먼저 돌려 둔다).
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from lxml import etree
from PIL import ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
TP = HERE.parents[1]
ASSETS = TP / "reports" / "assets"
N = json.load(open(HERE / "numbers.json", encoding="utf-8"))
RES_P = Path(os.environ.get("DECK_RESULTS", HERE / "results_final.json"))
RES = json.load(open(RES_P, encoding="utf-8")) if RES_P.exists() else {}
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else TP / "submission" / "12조_3_발표.pptx"

SANS, SERIF, MONO = "Noto Sans KR", "Noto Serif KR", "JetBrains Mono"


def rgb(h):
    return RGBColor.from_string(h)


BG, COVER, CARD, LINE, BAND = rgb("FAF6F0"), rgb("F3EDE4"), rgb("FFFDF9"), rgb("E9E1D6"), rgb("F3EDE4")
INK, INK2, MUTED, FAINT = rgb("241E19"), rgb("55493F"), rgb("756558"), rgb("9A8877")
ACC, ACC_T, RED2 = rgb("7A2E2E"), rgb("F7E9E8"), rgb("B36A67")
BAR, BAR2, BAR_L = rgb("B9AC9E"), rgb("9A8877"), rgb("E3D9CD")
C_P, C_K = rgb("E0862A"), rgb("9C3F3C")  # P 주황 · 10만 step 적색 (W 는 BLUE, Baseline 은 BAR)
BLUE, BLUE_T, SLATE, AMBER, AMBER_T = rgb("1F7FB8"), rgb("E6F0F6"), rgb("2E5163"), rgb("C98A3F"), rgb("FBF1E2")

prs = Presentation()
prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)  # 13.333 x 7.5 in = 1920 x 1080 px
BLANK = prs.slide_layouts[6]
L, R, CW = 112, 1808, 1696       # 왼쪽·오른쪽 여백, 본문 너비 (px)
TOP, BOTTOM = 270, 940           # 본문 영역 위·아래 (px)


def E(px):
    return Emu(int(round(px * 6350)))  # 1 px = 1/144 in = 6350 EMU


def _font(run, size, color, bold, font):
    f = run.font
    f.size = Pt(size / 2)
    f.bold = bold
    f.color.rgb = color
    f.name = font
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", font)


# ---- 글자 폭 재기 (줄바꿈을 직접 정하기 위해). 글꼴 파일이 없으면 어림값을 쓴다.
_FONT_FILES = {(SANS, False): "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
               (SANS, True): "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
               (SERIF, False): "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
               (SERIF, True): "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
               (MONO, False): str(Path.home() / ".local/share/fonts/JetBrainsMono[wght].ttf"),
               (MONO, True): str(Path.home() / ".local/share/fonts/JetBrainsMono[wght].ttf")}
_PIL = {}
_KR_INDEX = {}


def _pil(font, bold, size):
    key = (font, bool(bold), int(size))
    if key not in _PIL:
        path = _FONT_FILES.get((font, bool(bold)))
        f = None
        if path and Path(path).exists():
            if path.endswith(".ttc"):
                if path not in _KR_INDEX:
                    _KR_INDEX[path] = next((k for k in range(8) if "KR" in " ".join(
                        ImageFont.truetype(path, 10, index=k).getname())), 0)
                f = ImageFont.truetype(path, int(size), index=_KR_INDEX[path])
            else:
                f = ImageFont.truetype(path, int(size))
        _PIL[key] = f
    return _PIL[key]


def _tw(text, st):
    size, _, bold, font = st
    f = _pil(font, bold, size)
    if f is None:
        return sum(1.0 if ord(c) > 0x2E80 else (0.6 if font == MONO else 0.56) for c in text) * size
    return f.getlength(text)


SLACK = 0.96      # 줄 폭 여유 (발표 PC 글꼴이 달라도 미리 나눈 줄이 다시 넘어가지 않게)
LINE_H = 1.45     # 줄 높이 / 글자 크기 (Noto Sans KR 기준)
CHECKS = []       # (slide, 글, 필요한 높이, 상자 높이, 가장 긴 줄, 상자 폭)
NB_BEFORE = {"→", "·", "—", "±", "/", "=", "+", "−", "×", "~", "vs"}   # 이 기호 앞에서는 줄을 나누지 않는다
NB_AFTER = {"→", "±", "/", "=", "+", "−", "×", "~", "약", "vs"}        # 이 기호·낱말 뒤에서도 나누지 않는다
UNIT_RE = re.compile(r"^(cm|mm|step|GB|MiB|rad|task)[가-힣]*$")  # 숫자 뒤 단위 (조사가 붙어도)


def _words(runs):
    """런 [(글, 스타일)] → 낱말 묶음. 숫자와 단위, 화살표 양쪽처럼 떨어지면 안 되는 낱말은 한 묶음으로 붙인다."""
    raw, cur, sp, sp_st = [], None, 0, None
    for text, st in runs:
        for ch in text:
            if ch == " ":
                if cur:
                    raw.append(cur)
                    cur = None
                sp, sp_st = sp + 1, st
            else:
                if cur is None:
                    cur = {"segs": [], "sp": sp, "sp_st": sp_st or st}
                    sp = 0
                if cur["segs"] and cur["segs"][-1][1] == st:
                    cur["segs"][-1][0] += ch
                else:
                    cur["segs"].append([ch, st])
    if cur:
        raw.append(cur)
    out = []
    texts = ["".join(t for t, _ in wd["segs"]) for wd in raw]
    in_paren = set()  # 짧은 괄호 안에서는 줄을 나누지 않는다
    for a, txt in enumerate(texts):
        if "(" in txt and ")" not in txt[txt.index("("):]:
            for b in range(a + 1, min(a + 7, len(texts))):
                if ")" in texts[b]:
                    if sum(len(t) for t in texts[a:b + 1]) <= 26:
                        in_paren.update(range(a + 1, b + 1))
                    break
    for a, wd in enumerate(raw):
        txt = texts[a]
        wd["last"], wd["toks"] = txt, [txt]
        if out:
            prev = out[-1]["last"]
            bare = txt.strip("().,")
            glue = (txt in NB_BEFORE or prev in NB_AFTER or a in in_paren
                    or (UNIT_RE.match(bare) and (prev[-1:].isdigit() or prev.endswith("만")))
                    or (prev == "seed" and txt[:1].isdigit()))
            if glue and wd["sp"]:
                out[-1]["segs"] += [[" " * wd["sp"], wd["sp_st"]]] + wd["segs"]
                out[-1]["last"] = txt
                out[-1]["toks"].append(txt)
                continue
        out.append(wd)
    for wd in out:
        wd["w"] = sum(_tw(t, st) for t, st in wd["segs"])
        wd["gap"] = _tw(" " * wd["sp"], wd["sp_st"]) if wd["sp"] else 0
        wd["end"] = wd["last"][-1:] in ".?!"
    return out


def _wsum(ws):
    return sum(w["w"] for w in ws) + sum(w["gap"] for w in ws[1:])


def _greedy(ws, width):
    lines, line = [], []
    for w in ws:
        if line and _wsum(line + [w]) > width:
            lines.append(line)
            line = []
        line.append(w)
    if line:
        lines.append(line)
    return lines


def _break_cost(ws, j):
    """j번째 낱말 앞에서 줄을 나눌 때의 벌점: 구절 끝(· — , :)이면 0, 괄호 앞뒤면 조금, 그 밖의 낱말 사이는 1."""
    last, nxt = ws[j - 1]["last"], ws[j]["last"]
    if last == "·":  # "W · P", "데모 쪽 · 학습 쪽" 처럼 짧은 낱말을 잇는 가운뎃점에서는 나누지 않는다
        before = ws[j - 1]["toks"][-2] if len(ws[j - 1]["toks"]) > 1 else ""
        return 2.0 if min(len(before), len(ws[j]["toks"][0])) <= 2 else 0.0
    if last == "—" or last[-1:] in ",:;":
        return 0.0
    if nxt[:1] == "(" or last[-1:] == ")":
        return 0.3
    return 1.0


def _balanced(ws, width):
    """한 문장을 여러 줄로: 줄 수는 최소로 두고, 구절 끝에서 나누기를 먼저 고르며, 줄 길이를 고르게 한다."""
    n, lines_n = len(ws), len(_greedy(ws, width))
    if any(w["w"] > width for w in ws):
        return _greedy(ws, width)
    INF = float("inf")
    dp = [[INF] * (n + 1) for _ in range(lines_n + 1)]
    back = [[0] * (n + 1) for _ in range(lines_n + 1)]
    dp[0][0] = 0.0
    for k in range(1, lines_n + 1):
        for j in range(1, n + 1):
            for i in range(j - 1, -1, -1):
                lw = _wsum(ws[i:j])
                if lw > width:
                    break
                if dp[k - 1][i] == INF:
                    continue
                c = dp[k - 1][i] + 3.0 * ((width - lw) / width) ** 2 + (_break_cost(ws, j) if j < n else 0.0)
                if c < dp[k][j]:
                    dp[k][j], back[k][j] = c, i
    if dp[lines_n][n] == INF:
        return _greedy(ws, width)
    out, j = [], n
    for k in range(lines_n, 0, -1):
        i = back[k][j]
        out.append(ws[i:j])
        j = i
    return out[::-1]


def _layout(runs, width):
    """줄바꿈 순서: 먼저 문장 끝에서, 한 문장이 한 줄에 안 들어가면 낱말 사이에서. 낱말 중간에서는 나누지 않는다."""
    ws = _words(runs)
    if not ws:
        return [[]]
    sents, cur = [], []
    for w in ws:
        cur.append(w)
        if w["end"]:
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    lines, line = [], []
    for sn in sents:
        if line and _wsum(line + sn) <= width:
            line = line + sn
            continue
        if line:
            lines.append(line)
            line = []
        if _wsum(sn) <= width:
            line = sn
        else:
            lines += _balanced(sn, width)
    if line:
        lines.append(line)
    return lines


def T(slide, x, y, w, h, text, size=24, color=INK, bold=False, font=SANS, align=PP_ALIGN.LEFT,
      anchor=MSO_ANCHOR.TOP, name=None, gap=0, wrap=True):
    """text: 문자열 또는 문단 리스트. 문단: 문자열 또는 [(글, {size,color,bold,font})] 런 리스트. gap: 문단 사이 px.
    줄은 여기서 미리 나눠 넣는다 (문장 → 낱말 순). wrap=False 면 한 줄 그대로."""
    tb = slide.shapes.add_textbox(E(x), E(y), E(w), E(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = text if isinstance(text, list) else [text]
    need_h, max_w = 0.0, 0.0
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para._p.get_or_add_pPr().set("latinLnBrk", "0")  # PowerPoint 가 다시 나누더라도 낱말 단위로
        if i and gap:
            para.space_before = Pt(gap / 2)
            need_h += gap
        runs = [(t, (o.get("size", size), o.get("color", color), o.get("bold", bold), o.get("font", font)))
                for t, o in (p if isinstance(p, list) else [(p, {})])]
        if wrap:
            lines = _layout(runs, w * SLACK)
            pieces = []
            for ln in lines:
                segs = []
                for k, wd in enumerate(ln):
                    for t, st in ([[" " * wd["sp"], wd["sp_st"]]] if k and wd["sp"] else []) + wd["segs"]:
                        if segs and segs[-1][1] == st:
                            segs[-1][0] += t
                        else:
                            segs.append([t, st])
                pieces.append(segs)
        else:
            pieces = [[[t, st] for t, st in runs]]
        for k, segs in enumerate(pieces):
            if k:
                br = para._p.add_br()
                etree.SubElement(br, qn("a:rPr")).set("sz", str(int((segs[0][1][0] if segs else size) * 50)))
            for t, st in segs:
                r = para.add_run()
                r.text = t
                _font(r, *st)
            need_h += max([st[0] * (1.32 if st[3] == MONO else LINE_H) for _, st in segs] or [size * LINE_H])
            max_w = max(max_w, sum(_tw(t, st) for t, st in segs))
    snippet = "".join(t for t, _ in (paras[0] if isinstance(paras[0], list) else [(paras[0], {})]))[:28]
    CHECKS.append((slide, name or snippet, need_h, h, max_w, w))
    return tb


def rect(slide, x, y, w, h, fill, line=None, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, E(x), E(y), E(w), E(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    st_el = shp._element.find(qn("p:style"))
    if st_el is not None:  # 테마 그림자·테두리 스타일을 떼어 낸다 (템플릿은 평평한 사각형)
        shp._element.remove(st_el)
    if name:
        shp.name = name
    return shp


def card(slide, x, y, w, h, name=None):
    return rect(slide, x, y, w, h, CARD, line=LINE, name=name)


def callout(slide, x, y, w, h, name=None, color=ACC, tint=ACC_T):
    rect(slide, x, y, w, h, tint, name=name)
    rect(slide, x, y, 5, h, color)


def rule(slide, x, y, w, color=INK, weight=3):
    rect(slide, x, y, w, weight, color)


SECTIONS = [("01", "Baseline과 실패 분석", "Baseline이 어디서, 왜 실패하는가"),
            ("02", "가설과 설계", "가설마다 한 요인만 바꾸는 실험"),
            ("03", "결과 1 · 데모 개입", "데모를 바꾼 네 시도와 그 이유"),
            ("04", "결과 2 · 학습 개입", "W · P · FP32 · 10만 step과 최종 결과"),
            ("05", "결론과 한계", "확인한 것과 남은 것")]
CUR = {"sec": None}     # 지금 만들고 있는 섹션 번호 (0부터)
SEC_OF = {}             # slide id → 섹션 번호 (본문 장만)
SEC_TITLES = {}         # 섹션 번호 → 그 섹션의 장 제목들
DIVIDERS = {}           # 섹션 번호 → 구분 장
NUMBERED = []           # 쪽 번호를 적는 장


def _bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def nav(slide, x, y, w, cur, size=22, align=PP_ALIGN.LEFT):
    """목차 한 줄: 지금 섹션만 적갈색 굵게, 나머지는 흐리게."""
    runs = []
    for k, (num, nm, _) in enumerate(SECTIONS):
        on = k == cur
        runs.append((f"{num} {nm}", {"color": ACC if on else FAINT, "bold": on}))
        if k < len(SECTIONS) - 1:
            runs.append(("        ", {"color": FAINT}))
    T(slide, x, y, w, 34, [runs], size=size, align=align, wrap=False, name="목차 줄")


def new_slide(title, msg, source, notes=None):
    """본문 장: 배경 · 목차 줄 · 제목 위 막대 · 세리프 제목 · 적갈색 한 줄 메시지 · 아래 출처와 쪽 번호."""
    s = prs.slides.add_slide(BLANK)
    _bg(s, BG)
    nav(s, L, 50, CW, CUR["sec"])
    rect(s, L, 96, CW, 5, ACC, name="제목 막대")
    T(s, L, 110, CW, 82, title, size=56, bold=True, font=SERIF, name="제목")
    T(s, L, 196, CW, 46, msg, size=30, color=ACC, name="한 줄 메시지")
    rect(s, L, 972, CW, 1, LINE)
    # 출처는 장에 싣지 않고 발표자 노트 끝에 적는다 (형근 12/15)
    NUMBERED.append(s)
    if CUR["sec"] is not None:
        SEC_OF[s.slide_id] = CUR["sec"]
        SEC_TITLES.setdefault(CUR["sec"], []).append(title)
    if notes or source:
        s.notes_slide.notes_text_frame.text = (notes or "") + (f"\n출처: {source}" if source else "")
    return s


def section(k):
    """섹션 구분 장 (표지와 같은 카드). 오른쪽의 '이 섹션의 장' 목록은 끝에서 채운다."""
    CUR["sec"] = k
    num, nm, desc = SECTIONS[k]
    s = prs.slides.add_slide(BLANK)
    _bg(s, COVER)
    card(s, 128, 112, 1664, 856, name="섹션 카드")
    nav(s, 224, 176, 1472, k)
    rect(s, 224, 226, 1472, 1, LINE)
    T(s, 224, 290, 760, 210, num, size=150, color=ACC, font=MONO, anchor=MSO_ANCHOR.MIDDLE, name="섹션 번호")
    T(s, 224, 510, 800, 110, nm, size=72, bold=True, font=SERIF, name="섹션 제목")
    T(s, 224, 640, 800, 120, desc, size=36, bold=True, color=ACC, font=SERIF, name="섹션 설명")
    s.notes_slide.notes_text_frame.text = f"[~3초] 섹션 전환: {nm}."
    DIVIDERS[k] = s
    return s


def poster(mp4, at_sec):
    out = HERE / "posters" / f"{Path(mp4).stem}_{int(at_sec * 10):04d}.jpg"
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{at_sec:.2f}", "-i", str(mp4),
                        "-frames:v", "1", "-q:v", "3", str(out)], check=True)
    return out


MOVIES = []  # (slide, 도형 id, 길이 ms)


def movie(slide, mp4, x, y, w, name, at_sec=2.6):
    """16:9 영상. 장이 뜨면 자동으로 재생되고 끝나면 반복한다 (끝에서 autoplay_loop 가 설정). 포스터는 at_sec 초 프레임."""
    h = w * 9 / 16
    m = slide.shapes.add_movie(str(mp4), E(x), E(y), E(w), E(h), poster_frame_image=str(poster(mp4, at_sec)),
                               mime_type="video/mp4")
    m.name = name
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                         str(mp4)]).decode())
    MOVIES.append((slide, m.shape_id, int(dur * 1000)))
    return h


def autoplay_loop():
    """영상이 있는 장의 타이밍을 PowerPoint 의 '자동 실행 + 반복 재생' 구조로 바꾼다 (클릭하면 일시정지)."""
    P = "http://schemas.openxmlformats.org/presentationml/2006/main"
    by_slide = {}
    for sl, spid, ms in MOVIES:
        by_slide.setdefault(sl.slide_id, (sl, []))[1].append((spid, ms))
    for sl, items in by_slide.values():
        n = iter(range(3, 100000))
        plays = ""
        for k, (spid, ms) in enumerate(items):
            plays += (f'<p:par><p:cTn id="{next(n) + 2}" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" '
                      f'nodeType="{"afterEffect" if k == 0 else "withEffect"}"><p:stCondLst><p:cond delay="0"/></p:stCondLst>'
                      f'<p:childTnLst><p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="{next(n) + 2}" dur="{ms}" '
                      f'fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd></p:childTnLst></p:cTn></p:par>')
        base = 5 + 2 * len(items)
        media = ""
        for k, (spid, ms) in enumerate(items):
            b = base + 6 * k
            media += (f'<p:video><p:cMediaNode vol="80000"><p:cTn id="{b}" repeatCount="indefinite" fill="hold" display="0">'
                      f'<p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{spid}"/>'
                      f'</p:tgtEl></p:cMediaNode></p:video>'
                      f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="{b + 1}" restart="whenNotActive" fill="hold" '
                      f'evtFilter="cancelBubble" nodeType="interactiveSeq"><p:stCondLst><p:cond evt="onClick" delay="0">'
                      f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cond></p:stCondLst><p:endSync evt="end" delay="0">'
                      f'<p:rtn val="all"/></p:endSync><p:childTnLst><p:par><p:cTn id="{b + 2}" fill="hold"><p:stCondLst>'
                      f'<p:cond delay="0"/></p:stCondLst><p:childTnLst><p:par><p:cTn id="{b + 3}" fill="hold"><p:stCondLst>'
                      f'<p:cond delay="0"/></p:stCondLst><p:childTnLst><p:par><p:cTn id="{b + 4}" presetID="2" '
                      f'presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="clickEffect"><p:stCondLst>'
                      f'<p:cond delay="0"/></p:stCondLst><p:childTnLst><p:cmd type="call" cmd="togglePause"><p:cBhvr>'
                      f'<p:cTn id="{b + 5}" dur="1" fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd>'
                      f'</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'
                      f'</p:childTnLst></p:cTn><p:nextCondLst><p:cond evt="onClick" delay="0"><p:tgtEl><p:spTgt spid="{spid}"/>'
                      f'</p:tgtEl></p:cond></p:nextCondLst></p:seq>')
        xml = (f'<p:timing xmlns:p="{P}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">'
               f'<p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq">'
               f'<p:childTnLst><p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/>'
               f'<p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst><p:par>'
               f'<p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>{plays}</p:childTnLst>'
               f'</p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn><p:prevCondLst>'
               f'<p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst><p:nextCondLst>'
               f'<p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>{media}'
               f'</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')
        old = sl._element.find(qn("p:timing"))
        sl._element.replace(old, etree.fromstring(xml))


def hbars(slide, x, y, rows, label_w, max_w, vmax, bar_h=38, gap=12, value_w=260, size=24):
    """템플릿식 가로 막대: 오른쪽 정렬 이름 · 막대 · 고정폭 숫자. rows: dict(label, value, color, text, bold, pending)."""
    for i, r in enumerate(rows):
        yy = y + i * (bar_h + gap)
        bold = r.get("bold", False)
        T(slide, x, yy, label_w, bar_h, r["label"], size=size, color=INK if bold else INK2, bold=bold,
          align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        bx = x + label_w + 16
        if r.get("pending"):
            shp = rect(slide, bx, yy, max_w * 0.5, bar_h, AMBER_T, line=AMBER, name=f"평가 중 자리 {i}")
            shp.line.dash_style = 4  # 파선
            T(slide, bx + max_w * 0.5 + 16, yy, value_w, bar_h, r.get("text", "평가 중"), size=size, color=AMBER, bold=True,
              anchor=MSO_ANCHOR.MIDDLE)
            continue
        bw = max(2, max_w * r["value"] / vmax)
        rect(slide, bx, yy, bw, bar_h, r.get("color", BAR), name=f"막대 {r['label']}")
        T(slide, bx + bw + 16, yy, value_w, bar_h, r.get("text", f"{r['value']:g}"), size=size, font=MONO,
          color=r.get("vcolor", INK), bold=bold, anchor=MSO_ANCHOR.MIDDLE)
    return y + len(rows) * (bar_h + gap) - gap


def style_chart(ch, legend=False):
    """네이티브 차트를 템플릿 색·글꼴로: 제목 없음, 배경 투명, 옅은 격자."""
    ch.has_title = False
    ch.font.name = SANS
    ch.font.size = Pt(12)
    ch.font.color.rgb = MUTED
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
        ch.legend.font.name = SANS
        ch.legend.font.color.rgb = INK2
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(12)
    ca = ch.category_axis
    ca.format.line.color.rgb = BAR
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = INK
    cs = ch._chartSpace
    A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    for rpr in cs.iter("{%s}defRPr" % A, "{%s}rPr" % A):  # 한글(ea)에도 같은 글꼴을 지정한다
        lat = rpr.find(qn("a:latin"))
        if lat is not None and rpr.find(qn("a:ea")) is None:
            ea = etree.Element(qn("a:ea"))
            ea.set("typeface", lat.get("typeface"))
            lat.addnext(ea)
    for parent, after in ((cs, cs.find(qn("c:chart"))), (cs.find(qn("c:chart")).find(qn("c:plotArea")), None)):
        sp = etree.fromstring('<c:spPr xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
                              'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                              '<a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>')
        if after is not None:
            after.addnext(sp)
        else:
            parent.append(sp)


def labels(series, fmt="0", color=INK, size=24):
    dl = series.data_labels
    dl.show_value = True
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(size / 2)
    dl.font.name = MONO
    dl.font.color.rgb = color


def color_points(series, colors):
    for i, c in enumerate(colors):
        pt = series.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c


C = N["conditions"]
B = C["baseline"]
JS, KH = C["Junsung_FP32_25k"], C["Kyunghan_100k"]
TASKS = [f"T{i}" for i in range(1, 11)]
st = N["failure_stages_mean_of_3"]["baseline"]
tot_fail = sum(st.values())
W_RES, P_RES = RES.get("W"), RES.get("P")
K_RES = RES.get("K")  # 경한 10만 step 을 같은 머신에서 다시 잰 값 (있으면, W·P 와 같은 모양)
FINAL = RES.get("final")  # "W" · "P" · "K" (경한 10만 step)
# 중간값 (12/15 17:50 규칙): tools/spark/select_final_2200.py 의 출력을 results_final.json 의 "interim" 에 그대로 넣는다.
#   {"n_common": N, "score": {"K","W","P"}, "per_task": {"T3": {"n","K","W","P"}, ...}, "final": "K"|"W"|"P", "at": 시각}
# W · P 의 500회 전체 값("W","P")이 들어오면 그쪽이 우선이고 중간값은 쓰지 않는다.
INT = RES.get("interim") if not (W_RES and P_RES) else None
if INT and FINAL not in ("W", "P", "K"):
    FINAL = INT.get("final")
FIN = None
if W_RES and P_RES and FINAL in ("W", "P", "K"):
    FIN = {"W": W_RES, "P": P_RES,
           "K": K_RES or {"total": KH["runs"][0], "per_task": KH["per_task"], "stages": None}}[FINAL]
FIN_ST = FIN.get("stages") if FIN else None  # 최종 모델의 실패 단계 (없을 수 있다)
FIN_NAME = {"W": "W 파지 프레임 가중 학습", "P": "P 파지 자세 예측 보조 학습", "K": "경한 10만 step"}.get(FINAL, "")
FIN_TAG = {"W": "W", "P": "P", "K": "10만 step"}.get(FINAL, "")
STAGES = [("approach", "접근"), ("grasp", "파지"), ("transport", "운반"), ("place_manipulate", "배치·조작"),
          ("timeout", "시간 초과")]


def stage_of(d, k):
    return d.get(k, d.get("place")) if k == "place_manipulate" else d.get(k)


# ================================================================ 1 표지
s = prs.slides.add_slide(BLANK)
_bg(s, COVER)
card(s, 128, 112, 1664, 856, name="표지 카드")
T(s, 224, 214, 1472, 40, "ROBOTICS SIMULATION · 팀 프로젝트 · 팀 12", size=24, color=ACC, name="표지 머리글")
T(s, 224, 268, 1472, 116, "RB-Y1 SmolVLA 성공률 향상 연구", size=80, bold=True, font=SERIF, name="발표 제목")
T(s, 224, 400, 1472, 120, ["Baseline이 어디서, 왜 물체를 놓치는지 분석하고", "데모 쪽 · 학습 쪽 개입을 한 요인씩 검증했다"],
  size=38, bold=True, color=ACC, font=SERIF, name="표지 부제")
roles = [("김경한", ["학습량 확장 (2.5만 → 10만 step)", "재계획 · 관절 상태 입력 분석", "관절 상태 잡음 실험"]),
         ("박형근", ["실패 단계 분석", "데모 개입 실험 · 학습 개입 (W · P)", "평가 환경"]),
         ("오준성", ["학습 정밀도 (FP32) 실험", "전체 평가와 실패 원인 집계"])]
for i, (nm, rl) in enumerate(roles):
    x = 224 + i * (469 + 32)
    T(s, x, 644, 469, 180, [[(nm, {"bold": True, "color": INK, "size": 28})]] + rl, size=24, color=INK2, gap=2,
      name=f"역할 {nm}")
rect(s, 224, 838, 1472, 1, LINE)
for i, (k, v) in enumerate([("팀 12", "로보틱스 시뮬레이션"), ("발표", "2026.12.17"),
                            ("환경", "Isaac Sim RB-Y1 · LeRobot SmolVLA")]):
    T(s, 224 + [0, 420, 760][i], 866, 700, 40, [[(k, {"bold": True}), ("  " + v, {})]], size=26, color=MUTED)
s.notes_slide.notes_text_frame.text = ("[~15초] 팀 소개와 역할. RB-Y1 양팔 로봇이 탁자 위 조작 task 10개를 하는 SmolVLA 정책의 성공률을 높이는 "
                                       "프로젝트. 어디서 실패하는지 먼저 분석하고, 개입을 한 요인씩 검증한 순서로 말한다.")

# ================================================================ 목차 (내용은 끝에서 채운다)
TOC = new_slide("목차", "실패 분석(진단) → 가설 → 설계 → 결과 → 결론 순서로 말한다", "쪽 번호는 각 섹션의 본문 장",
                "[~10초] 순서만 짚는다: Baseline이 어디서 왜 실패하는지 분석하고, 가설과 실험 설계, 데모 쪽 결과, 학습 쪽 결과, 결론과 한계.")

section(0)
# ================================================================ 2 Baseline 성능
s = new_slide("Baseline — 500회 중 281회 성공",
              "smolvla_base에서 데모 500개로 2.5만 step 학습 · T3 · T7 · T10은 50회 중 10~14회뿐",
              "Baseline 공식 평가 3회 (eval_smolvla_t1_t10 · r2 · r3) · numbers.json",
              "[~35초] 과제가 준 Baseline 파이프라인 그대로: smolvla_base, task당 데모 50개, 2.5만 step. 공개 seed 100000~100049, task당 50회. "
              "같은 모델을 세 번 평가해 281.3 ± 5.0. 오른쪽이 task 10개 장면. 낮은 task는 작은 물체 집기(T3 · T10)와 서랍+그릇(T7).")
T(s, L, TOP, 880, 36, "task별 성공 수 / 50 · 공식 평가 3회 평균", size=24, color=MUTED)
cd = CategoryChartData()
cd.categories = TASKS
cd.add_series("Baseline 3회 평균", [B["per_task_mean"][t] for t in TASKS])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, E(L), E(TOP + 44), E(880), E(420), cd)
gf.name = "Baseline task별 차트"
ch = gf.chart
style_chart(ch)
ch.value_axis.maximum_scale, ch.value_axis.minimum_scale, ch.value_axis.major_unit = 55, 0, 10
ch.plots[0].gap_width = 60
ser = ch.plots[0].series[0]
color_points(ser, [ACC if B["per_task_mean"][t] < 15 else (RED2 if B["per_task_mean"][t] < 20 else BAR) for t in TASKS])
labels(ser, fmt="0.0")
callout(s, L, 762, 880, 170, name="Baseline 합계")
T(s, L + 32, 780, 440, 84, "281.3 ± 5.0", size=60, color=ACC, font=MONO, anchor=MSO_ANCHOR.MIDDLE)
T(s, L + 32, 872, 440, 40, "10 task 합계 / 500회", size=24, color=INK2)
T(s, L + 490, 772, 366, 150, "공식 평가 3회 평균 ± 표준편차. 같은 모델도 다시 평가하면 task마다 최대 5회 달라져, 모든 비교를 3회 평균으로 했다",
  size=24, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
T(s, 1052, TOP, 756, 36, "task 10개 장면 (Baseline 평가 영상의 한 장면)", size=24, color=MUTED)
pic = s.shapes.add_picture(str(ASSETS / "tasks_grid_3x4b.jpg"), E(1052), E(TOP + 44), height=E(618))
pic.name = "task 10개 장면 모음"

# ================================================================ 3 실패 분석 1 — 실패 단계
s = new_slide("실패 분석 1 — 어디서 실패하나",
              f"실패 {tot_fail:.1f}회 중 파지 {st['grasp']:.0f} · 배치·조작 {st['place_manipulate']:.0f} — "
              f"{100 * (st['grasp'] + st['place_manipulate']) / tot_fail:.0f}%가 이 두 단계",
              "failure_analysis.json (Baseline 평가 3회 평균) · tools/diag_baseline.py",
              "[~35초] 실패 218.7회를 단계로 나누면 파지가 103회로 가장 많다. 오른쪽: 그리퍼를 닫으라는 명령이 나온 순간 손끝과 물체 중심의 "
              "어긋남. 작은 물체는 2 cm 안이어야 잡히는데 놓친 시도는 4~5 cm 벗어나 있다. 다음 두 장에서 실제 장면을 본다.")
T(s, L, TOP, 600, 36, "실패 단계 (공식 평가 3회 평균, 회)", size=24, color=MUTED)
y = hbars(s, L, TOP + 56, [
    {"label": "접근", "value": st["approach"], "text": f"{st['approach']:.1f}"},
    {"label": "파지", "value": st["grasp"], "text": f"{st['grasp']:.1f}", "color": ACC, "bold": True, "vcolor": ACC},
    {"label": "운반", "value": st["transport"], "text": f"{st['transport']:.1f}"},
    {"label": "배치·조작", "value": st["place_manipulate"], "text": f"{st['place_manipulate']:.1f}", "color": RED2, "bold": True},
    {"label": "시간 초과", "value": st["timeout"], "text": f"{st['timeout']:.1f}"}],
    label_w=150, max_w=300, vmax=110, bar_h=44, gap=16, value_w=110)
callout(s, L, y + 40, 600, 150, name="단계 요약")
T(s, L + 32, y + 40, 544, 150,
  [[(f"파지 {st['grasp']:.0f} + 배치·조작 {st['place_manipulate']:.0f} = 실패의 "
     f"{100 * (st['grasp'] + st['place_manipulate']) / tot_fail:.0f}%", {"bold": True, "color": ACC, "size": 26})],
   "파지 = 물체를 들지 못함", "배치·조작 = 서랍 · 문 · 손잡이를 다 못 움직임"], size=24, color=INK2,
  anchor=MSO_ANCHOR.MIDDLE, gap=4)
T(s, L, y + 216, 600, 110, "단계 판정은 failure_analysis.py의 자동 규칙 (물체가 들린 높이 · 관절 위치)", size=24, color=MUTED)
T(s, 760, TOP, 1048, 36, "닫기 명령 순간의 손끝(점)과 물체 중심(+) · task별", size=24, color=MUTED)
card(s, 760, TOP + 44, 1048, 540, name="손끝 위치 그림 배경")
pic = s.shapes.add_picture(str(ASSETS / "diag_baseline_B_grasp_offset.png"), E(768), E(TOP + 52), width=E(1032))
pic.name = "닫기 순간 손끝 위치 그림"
T(s, 760, TOP + 600, 1048, 80, [[("작은 물체는 2 cm 안이어야 잡힌다. ", {"bold": True}),
                                 ("놓친 시도(회색)는 4~5 cm 어긋난 채 닫혔다", {})]], size=24, color=INK2)


# ================================================================ 4·5 실패 장면 영상 (Baseline, 2배 확대)
def gallery(title, msg, source, clips, note, notes):
    s = new_slide(title, msg, source, notes)
    W = 544
    for i, (mp4, task, stage, fact, at) in enumerate(clips):
        x = L + i * (W + 32)
        h = movie(s, ASSETS / mp4, x, TOP, W, f"Baseline {task} 실패 영상", at_sec=at)
        T(s, x, TOP + h + 14, W, 40, [[(task, {"bold": True}), ("   " + stage, {"color": ACC, "bold": True})]], size=26)
        T(s, x, TOP + h + 58, W, 110, fact, size=24, color=INK2)
    callout(s, L, 790, CW, 130, name="장면 요약")
    T(s, L + 32, 790, CW - 64, 130, note, size=26, anchor=MSO_ANCHOR.MIDDLE)
    return s


gallery("파지 실패 — 손이 물체를 밀기만 하고 들지 못한다",
        f"Baseline의 실제 실패 장면 · 파지 실패 {st['grasp']:.0f}회 = 전체 실패의 {100 * st['grasp'] / tot_fail:.0f}%",
        "Baseline 평가 영상 (공개 seed) · 파지 순간 앞뒤만 잘라 2배 확대한 사본 · failure_analysis.json",
        [("zoom_base_T1_grasp_seed100001.mp4", "T1 그릇 → 접시", "파지 실패",
          "그릇을 6 cm 밀었고 1.6 cm밖에 들리지 않았다 · seed 100001", 2.6),
         ("zoom_base_T10_grasp_seed100000.mp4", "T10 캔 2개 → 바구니", "파지 실패",
          "토마토 소스를 7 cm 밀었고 0.9 cm만 들렸다 · seed 100000", 2.6),
         ("zoom_base_T9_grasp_seed100001.mp4", "T9 그릇 → 아래 서랍", "파지 실패",
          "그릇을 4 cm 밀었고 1.4 cm만 들렸다 · seed 100001", 2.6)],
        [[("세 장면 모두 손이 물체 옆에서 닫혀 물체를 민다. ", {"bold": True, "color": ACC}),
          ("닫은 뒤에도 다시 잡지 않고 빈손으로 다음 동작(운반 · 놓기)을 이어 간다", {})]],
        "[~40초] 영상 세 개를 차례로 재생(각 13~16초, 클릭). 숫자는 failure_analysis의 측정값: 물체가 밀린 거리와 최대로 들린 높이. "
        "공통점: 손이 물체 옆에서 닫히고, 그 뒤에도 빈손으로 운반·놓기 동작을 계속한다.")
gallery("운반 · 조작 실패 — 들거나 열기는 하지만 끝까지 못 간다",
        f"Baseline의 실제 실패 장면 · 운반 {st['transport']:.0f}회 · 배치·조작 {st['place_manipulate']:.0f}회",
        "Baseline 평가 영상 (공개 seed) · 2배 확대한 사본 · failure_analysis.json",
        [("zoom_base_T8_transport_seed100002.mp4", "T8 그릇 쌓기", "운반 실패",
          "가운데 그릇을 들었지만 목표에서 28.7 cm 떨어진 곳에 놓았다 · seed 100002", 5.0),
         ("zoom_base_T4_drawer_seed100000.mp4", "T4 위 서랍 열기", "조작 실패",
          "서랍을 11.3 cm 열고 멈췄다 (성공 기준 11.5 cm) · seed 100000", 5.5),
         ("zoom_base_T6_stove_seed100000.mp4", "T6 스토브 켜기", "조작 실패",
          "손잡이를 0.04 rad만 돌렸다 (성공 기준 0.35 rad) · seed 100000", 3.0)],
        [[("조작 실패는 방향은 맞지만 마지막 몇 cm · 각도가 모자란다. ", {"bold": True, "color": ACC}),
          ("이 발표는 실패가 가장 많은 파지 단계에 집중한다", {})]],
        "[~20초] 나머지 단계의 대표 장면. T8은 들었지만 엉뚱한 곳에 놓음, T4는 서랍이 2 mm 모자람, T6은 손잡이를 거의 못 돌림. "
        "여기서는 짧게 보고, 가장 많은 파지 실패로 돌아간다.")

# ================================================================ 6 실패 분석 2 — 다시 잡지 않는다
s = new_slide("실패 분석 2 — 놓쳐도 다시 잡지 않는다",
              "첫 닫기의 38%가 빗나가고, 빗나간 뒤 성공으로 끝난 것은 3%뿐",
              "Baseline 평가 3회의 첫 닫기 1,189건 전수 · tools/diag_grasp_recover.py · T3 seed 100000 영상 (2배 확대)",
              "[~35초] 영상: Baseline T3 seed 100000. 케첩 옆에서 닫고, 빈손으로 바구니까지 가서 놓는 동작을 끝까지 한다. "
              "Baseline 평가 3회의 첫 닫기 1,189건을 모두 세면 38%가 빗나가고, 그중 손이 물체 5 cm 안으로 돌아오는 것은 21%, 결국 성공은 3%.")
h = movie(s, ASSETS / "zoom_base_T3_grasp_seed100000.mp4", L, TOP, 1000, "Baseline T3 실패 영상 (확대)", at_sec=2.6)
T(s, L, TOP + h + 14, 1000, 80, [[("T3 케첩 → 바구니 · seed 100000. ", {"bold": True}),
                                  ("케첩 옆에서 닫은 뒤 빈손으로 바구니까지 가서 놓는 동작을 끝까지 한다", {})]],
  size=24, color=INK2)
for i, (big, head, sub) in enumerate([("38%", "첫 닫기에서 물체를 놓침", "447 / 1,189건"),
                                      ("21%", "놓친 뒤 손이 물체 5 cm 안으로 돌아옴", "447건 중"),
                                      ("3%", "놓친 뒤 결국 성공", "13 / 447건")]):
    y = TOP + i * 216
    rule(s, 1160, y, 648)
    T(s, 1160, y + 22, 250, 110, big, size=80, color=ACC, font=MONO, anchor=MSO_ANCHOR.MIDDLE)
    T(s, 1420, y + 12, 388, 130, [[(head, {"bold": True, "size": 26})], [(sub, {"color": MUTED})]], size=24,
      anchor=MSO_ANCHOR.MIDDLE, gap=4)

# ================================================================ 7 실패 분석 3 — 관절 상태를 따른다
s = new_slide("실패 분석 3 — 왜 빗나가고, 왜 고치지 못하나",
              "정책은 카메라 영상보다 자기 관절 상태를 따라 손을 뻗는다",
              "박형근 측정 (물체 이동 실험, T1 · T2 · T9 · T10) · 김경한 보고서 12/14 (재계획 시점 8개, 이미지 토큰 선형 회귀)",
              "[~40초] 같은 장면에서 물체만 1 cm 옮기면 손끝은 0~0.5 cm만 따라간다. 재계획 순간의 예측은 영상보다 관절 상태를 따른다(경한 측정). "
              "그런데 이미지 토큰에서 물체 위치는 0.7~0.8 cm 오차로 읽힌다 — 정보가 없는 게 아니라 쓰지 않는다. 아래는 추정: 데모에서는 팔이 "
              "움직이기 시작하면 관절 상태만으로 목표를 알 수 있어 그 쉬운 단서를 배웠다.")
blocks = [("물체를 1 cm 옮기면", "0.0~0.5 cm", "손끝이 따라간 거리 (1 cm면 완전히 따라감)", "박형근 측정"),
          ("재계획 순간 예측이 따르는 정도", "영상 0.07~0.32", "관절 상태는 0.67~0.96 (팔 출발 뒤 8개 시점)", "김경한 측정"),
          ("이미지 토큰 9개로 물체 위치를 읽으면", "오차 0.7~0.8 cm", "정보는 영상에 있지만 정책이 쓰지 않는다", "김경한 측정 · 선형 회귀")]
for i, (head, big, sub, who) in enumerate(blocks):
    x = L + i * (544 + 32)
    rule(s, x, TOP, 544)
    T(s, x, TOP + 16, 544, 40, head, size=26, bold=True)
    T(s, x, TOP + 60, 544, 70, big, size=48, color=ACC, font=MONO)
    T(s, x, TOP + 136, 544, 80, [sub, [(who, {"color": MUTED})]], size=24, color=INK2)
T(s, L, 506, 800, 36, "정책이 보는 카메라 3대 (머리 · 왼손목 · 오른손목) — T3 데모의 파지 순간", size=24, color=MUTED)
pic = s.shapes.add_picture(str(ASSETS / "cams_T3_grasp_demo_row.jpg"), E(L), E(550), width=E(800))
pic.name = "정책 입력 카메라 3대"
callout(s, 960, 550, 848, 282, name="실패 분석 결론")
T(s, 992, 550, 784, 282,
  [[("이유 (추정)", {"bold": True, "color": ACC, "size": 28})],
   "데모에서는 팔이 움직이기 시작하면, 손 위치와 물체 위치의 상관이 1.00이다. 관절 상태만 봐도 목표가 보이므로, 정책은 이 쉬운 단서를 배웠다.",
   "첫 예측이 어긋나면 관절 상태가 틀린 목표를 가리키고, 재계획은 그것을 믿는다."],
  size=26, anchor=MSO_ANCHOR.MIDDLE, gap=10)
rect(s, L, 858, CW, 76, BAND, name="가설 띠")
T(s, L + 24, 858, CW - 48, 76, [[("가설  ", {"bold": True, "color": ACC}),
                                 ("놓친 뒤 복구를 가르치거나 (데모 쪽), 파지 순간에 영상을 쓰게 만들면 (학습 쪽) 파지 실패가 준다", {})]],
  size=26, anchor=MSO_ANCHOR.MIDDLE)

section(1)
# ================================================================ 8 실험 설계
s = new_slide("가설과 실험 설계",
              "가설마다 한 요인만 바꾸고, 판정 규칙을 결과를 보기 전에 고정했다",
              "docs/prereg.md · docs/log_1214.md (최종 모델 결정 12/15 20:20)",
              "[~30초] 과제 고정 조건은 맨 위 한 줄. 겨냥한 원인마다 조건 하나, 바꾼 것 하나. 위 네 줄은 데모(데이터) 쪽, 아래 네 줄은 학습 쪽. "
              "판정은 Baseline 3회 평균 ± 표준편차와 비교하고, 예측과 지지 · 기각 조건은 결과 전에 적어 두었다.")
rect(s, L, TOP, CW, 88, BAND, name="고정 조건")
T(s, L + 24, TOP, CW - 48, 88,
  ["모든 조건 고정 · smolvla_base 시작 · 데모 500개 (task당 50, 과제 상한 1,000 · task당 100) · 데모 seed 0~9999 · 학습 seed 1000",
   "VRAM 16 GB 이하 · 공식 평가 스크립트 그대로 · 공개 seed 100000~100049 · task당 50회"],
  size=24, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
cols = [(0, 400), (400, 420), (820, 676), (1496, 200)]
rows = [("겨냥한 원인", "조건", "바꾼 것 하나", "담당"),
        ("놓친 뒤 복구가 없다", "G 재파지 데모", "데모의 40%를 일부러 비켜 닫고 다시 잡게 녹화", "박형근"),
        ("놓친 걸 확인하지 않는다", "N 확인 구간", "닫은 뒤 들어 올려 확인하는 구간을 데모에 넣음", "박형근"),
        ("잡는 위치가 어긋난다", "R 잔차 RL · R′ 보정 궤적", "잡기 직전 손 위치를 RL 또는 참값으로 보정", "박형근"),
        ("학습이 덜 됐다", "학습량 10만 step", "2.5만 → 10만 step (학습률 감쇠 구간도 맞춤)", "김경한"),
        ("가중치 갱신이 반올림된다", "FP32", "학습 파라미터 · 옵티마이저 상태 BF16 → FP32", "오준성"),
        ("파지 순간 학습이 약하다", "W 파지 프레임 가중 학습", "닫기 전후 프레임의 손실 ×3 (10만 step)", "박형근"),
        ("영상을 쓰지 않는다", "P 파지 자세 예측 보조 학습", "다음 파지 시점의 관절 상태를 예측하는 보조 과제 (10만 step)", "박형근")]
y0, rh = TOP + 108, 62
for i, r in enumerate(rows):
    y = y0 + i * rh
    for j, ((cx, cw), v) in enumerate(zip(cols, r)):
        T(s, L + cx + 12, y, cw - 24, rh, v, size=24, anchor=MSO_ANCHOR.MIDDLE,
          color=MUTED if i == 0 else INK, bold=(i > 0 and j == 1))
    rect(s, L, y + rh - 1, CW, 1, BAR if i == 0 else LINE)
T(s, L, y0 + 8 * rh + 14, CW, 40, [[("판정  ", {"bold": True}),
                                    ("Baseline 3회 평균 ± 표준편차와 비교. 예측과 지지 · 기각 조건은 결과 전에 문서로 고정", {})]],
  size=24, color=INK2)

section(2)
# ================================================================ 9 데모 개입 결과
dem = [("R′ 보정 궤적", C["R_scripted"]), ("N 확인 구간", C["N_check"]), ("G 재파지", C["G_regrasp_check"])]
s = new_slide("결과 1 — 데모를 바꾼 네 시도는 모두 기각",
              "어느 조건도 Baseline 281.3 ± 5.0을 넘지 못했다 — G는 193.0으로 오히려 떨어졌다",
              "공식 평가 3회씩 (eval_exp_R_scripted · N_check · G_regrasp_check) · numbers.json · docs/log_1210.md",
              "[~30초] 10 task 합계, 모두 2.5만 step, 공식 평가 3회 평균 ± 표준편차. R 잔차 RL은 구현 단계에서 기각. R′, N은 Baseline과 같거나 낮고, "
              "G는 193으로 크게 떨어졌다. 기각된 결과도 그대로 보고한다. 왜 G가 떨어졌는지 다음 장.")
T(s, L, TOP, 760, 36, "10 task 합계 / 500 · 공식 평가 3회 평균 ± 표준편차 · 모두 2.5만 step", size=24, color=MUTED)
rows = [{"label": "Baseline", "value": B["mean"], "text": f"{B['mean']:.1f} ± {B['sd']:.1f}", "color": BAR, "bold": True}]
for nm, c in dem:
    rows.append({"label": nm, "value": c["mean"], "text": f"{c['mean']:.1f} ± {c['sd']:.1f}", "color": MUTED})
y = hbars(s, L, TOP + 64, rows, label_w=200, max_w=330, vmax=300, bar_h=64, gap=30, value_w=230, size=26)
callout(s, L, y + 56, 760, 170, name="데모 개입 요약")
T(s, L + 32, y + 56, 704, 170, [[("데이터(데모)만 바꿔서는 파지 실패가 줄지 않았다", {"bold": True, "color": ACC, "size": 26})],
                                "R 잔차 RL은 합계 평가 전에 기각 (T3 들어 올림 8% → 2~8%)"], size=24, color=INK2,
  anchor=MSO_ANCHOR.MIDDLE, gap=8)
verd = [("R 잔차 RL — 구현 단계 기각", "T3 들어 올림 8% → 2~8%. 스크립트 보정(29%)보다 못함"),
        (f"R′ 보정 궤적 — 기각", "T2 · T10이 떨어졌다. 보정 궤적이 데모 분포와 어긋남"),
        (f"N 확인 구간 — 기각", "놓친 뒤 행동이 Baseline과 같다"),
        (f"G 재파지 — 기각", "재파지는 배웠지만 첫 닫기가 더 빗나감 → 다음 장")]
for i, (hd, why) in enumerate(verd):
    y = TOP + i * 168
    rule(s, 960, y, 848, color=MUTED)
    T(s, 960, y + 16, 848, 44, hd, size=28, bold=True, color=MUTED)
    T(s, 960, y + 66, 848, 80, why, size=26, color=INK)

# ================================================================ 10 왜 데모로는 안 됐나
s = new_slide("왜 데모로는 안 됐나 — G 모델의 행동",
              "다시 닫기는 배웠다 (37 → 82%) · 그러나 첫 닫기가 더 빗나갔다 (38 → 64%)",
              "G 평가 영상 (eval_exp_G_regrasp_check_r2, T3) 2배 확대 · 첫 닫기 전수 집계 · tools/diag_grasp_recover.py",
              "[~40초] 왼쪽 영상: G 모델이 두 번 놓치고 세 번째에 케첩을 잡는다 — 재파지를 배웠다. 가운데 영상: 같은 모델이 Baseline 실패와 같은 "
              "seed 100000에서 13번 닫지만 매번 케첩에서 11~15 cm 떨어진 곳이다. 오른쪽 숫자: 다시 닫는 비율은 37 → 82%로 올랐지만, 첫 닫기에서 "
              "놓치는 비율이 38 → 64%로 늘어 합계는 281 → 193. 아래는 추정.")
VW = 520
for i, (mp4, hd, fact, at) in enumerate([
        ("zoom_G_T3_regrasp_success_seed100025.mp4", "다시 잡아 성공 · seed 100025",
         "두 번 놓치고 (6 cm · 5 cm 옆) 세 번째에 잡아 들어 올렸다", 13.5),
        ("zoom_G_T3_reclose_miss_seed100000.mp4", "다시 닫지만 계속 빗나감 · seed 100000",
         "13번 닫았지만 매번 케첩에서 11~15 cm 떨어진 곳 (영상은 앞 18초)", 9.0)]):
    x = L + i * (VW + 28)
    h = movie(s, ASSETS / mp4, x, TOP, VW, f"G 모델 T3 영상 {i + 1}", at_sec=at)
    T(s, x, TOP + h + 12, VW, 40, hd, size=24, bold=True)
    T(s, x, TOP + h + 52, VW, 80, fact, size=24, color=INK2)
bx = L + 2 * VW + 28 + 44
bw = R - bx
T(s, bx, TOP, bw, 36, "첫 닫기 전수 · 공식 평가 3회 평균", size=24, color=MUTED)
T(s, bx, TOP + 50, bw, 36, "놓친 뒤 다시 닫음", size=24, bold=True)
hbars(s, bx, TOP + 92, [{"label": "Baseline", "value": 37, "text": "37%", "color": BAR},
                        {"label": "G", "value": 82, "text": "82%", "color": SLATE, "bold": True}],
      label_w=110, max_w=280, vmax=100, bar_h=40, gap=10, value_w=110)
T(s, bx, TOP + 212, bw, 36, "첫 닫기에서 놓침", size=24, bold=True)
hbars(s, bx, TOP + 254, [{"label": "Baseline", "value": 38, "text": "38%", "color": BAR},
                         {"label": "G", "value": 64, "text": "64%", "color": ACC, "bold": True, "vcolor": ACC}],
      label_w=110, max_w=280, vmax=100, bar_h=40, gap=10, value_w=110)
T(s, bx, TOP + 366, bw, 40, [[("합계 281.3 → 193.0", {"font": MONO, "color": ACC, "bold": True})]], size=26)
callout(s, L, 716, CW, 214, name="G 해석")
T(s, L + 32, 716, CW - 64, 214,
  [[("왜 (추정)", {"bold": True, "color": ACC, "size": 26})],
   "G 데모의 40%는 일부러 비켜 닫는다. 정책은 접근 중에 영상보다 관절 상태를 따르므로, 이번 접근이 '비켜 닫는 데모'인지 '제대로 닫는 데모'인지 "
   "구별할 단서가 없다. 그래서 두 동작이 섞여 비켜 닫는 쪽으로 갔다.",
   [("→ 데이터가 아니라 학습 쪽에서, 정책이 파지 순간에 영상을 쓰게 만들어야 한다", {"bold": True, "color": ACC})]],
  size=24, anchor=MSO_ANCHOR.MIDDLE, gap=8)

section(3)
# ================================================================ 11 학습 쪽 개입 ① — W · P
s = new_slide("학습 쪽 개입 ① — W · P: 파지 순간에 영상을 쓰게",
              "데모 500개와 학습 설정은 그대로 · 손실만 바꿨다 — 실패 분석 2 · 3에서 나온 두 조건",
              "tools/train_variants.py · docs/run_logs/W_graspweight3_100k_train.log · P_foresight01_100k_train.log",
              "[~40초] 둘 다 데모는 Baseline과 같은 500개, 바꾼 것은 손실뿐. W: 그리퍼가 닫히기 전 50 step부터 닫힌 뒤 10 step까지의 프레임(전체의 21.8%) "
              "손실을 3배로 센다 — 실패의 절반이 파지이고 첫 닫기의 38%가 빗나가기 때문. P: 다음에 그리퍼가 닫힐 때의 팔 관절을 예측하는 "
              "작은 보조 헤드를 붙인다 — 물체 위치가 무작위라 지금 관절 상태만으로는 답이 없어서 영상을 써야 한다(실패 분석 3). 보조 헤드는 학습 때만 쓰고 "
              "저장 가중치에는 없어서 공식 평가는 그대로다. 공통 설정은 아래 띠.")
CWD = 832


def rows3(x, y, items, lab_w=124):
    """왼쪽에 흐린 이름표, 오른쪽에 본문이 오는 줄들. items: (이름표, 본문, 높이)."""
    for lab, body, hgt in items:
        T(s, x, y, lab_w, hgt, lab, size=24, color=MUTED, bold=True)
        T(s, x + lab_w, y, CWD - lab_w, hgt, body, size=24)
        y += hgt + 8
    return y


# ---- W
x = L
rule(s, x, TOP, CWD)
T(s, x, TOP + 16, CWD, 44, [[("W 파지 프레임 가중 학습", {"bold": True, "size": 30}), ("    박형근", {"color": MUTED})]], size=24)
rows3(x, TOP + 76, [("근거", "실패의 47%가 파지, 첫 닫기의 38%가 빗나간다 (분석 1 · 2). 성패가 갈리는 파지 순간의 손실 비중을 높인다", 72),
                    ("바꾼 것", "그리퍼가 닫히기 전 50 step(action chunk 길이)부터 닫힌 뒤 10 step까지, 그 구간 프레임의 손실 ×3", 72)])
yb = TOP + 326
T(s, x, yb - 46, 300, 36, "데모 하나 (모식도)", size=24, color=MUTED)
T(s, x + 440, yb - 46, 210, 36, "그리퍼 닫힘", size=24, bold=True, align=PP_ALIGN.CENTER)
rect(s, x, yb, CWD, 64, BAR_L, name="W 시간축")
rect(s, x + 330, yb, 260, 64, ACC, name="W 가중 구간")
rect(s, x + 544, yb - 8, 3, 80, INK, name="W 닫힘 표시")
T(s, x, yb, 330, 64, "손실 ×1", size=24, color=INK2, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
T(s, x + 330, yb, 214, 64, "손실 ×3", size=26, color=CARD, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
T(s, x + 590, yb, CWD - 590, 64, "손실 ×1", size=24, color=INK2, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
T(s, x + 30, yb + 74, 300, 36, "닫기 50 step 전부터", size=24, color=ACC, align=PP_ALIGN.RIGHT)
T(s, x + 590, yb + 74, 242, 36, "닫은 뒤 10 step까지", size=24, color=ACC)
rows3(x, TOP + 476, [("규모", "가중 프레임은 전체 188,352개의 21.8% (닫힘 700번). 가중 평균이라 전체 손실 크기는 그대로다", 72)])

# ---- P
x = L + CWD + 32
rule(s, x, TOP, CWD)
T(s, x, TOP + 16, CWD, 44, [[("P 파지 자세 예측 보조 학습", {"bold": True, "size": 30}), ("    박형근", {"color": MUTED})]], size=24)
rows3(x, TOP + 76, [("근거", "정책은 영상보다 관절 상태를 따른다 (분석 3). 관절 상태만으로는 풀 수 없는 보조 과제를 주어 영상을 쓰게 한다", 72),
                    ("바꾼 것", "다음 파지 시점까지의 팔 관절 변화를 예측하는 보조 헤드를 붙이고, 그 오차 ×0.1을 손실에 더한다", 72)])
# 모식도 1 — 무엇을 예측하나: 현재 프레임에서 다음 그리퍼 닫힘까지의 팔 관절 변화
yb = TOP + 286
NOW, CLS = 320, 650
T(s, x, yb - 46, 230, 36, "데모 하나 (모식도)", size=24, color=MUTED)
T(s, x + NOW - 90, yb - 46, 180, 36, "현재", size=24, bold=True, align=PP_ALIGN.CENTER)
T(s, x + CLS - 130, yb - 46, 260, 36, "다음 그리퍼 닫힘", size=24, bold=True, align=PP_ALIGN.CENTER)
rect(s, x, yb, CWD, 56, BAR_L, name="P 시간축")
rect(s, x + NOW, yb, CLS - NOW, 56, ACC_T, line=ACC, name="P 예측 구간")
rect(s, x + NOW - 1, yb - 8, 3, 72, INK, name="P 현재 표시")
rect(s, x + CLS - 1, yb - 8, 3, 72, INK, name="P 닫힘 표시")
T(s, x + NOW, yb, CLS - NOW, 56, "팔 관절 14개의 변화", size=24, color=ACC, bold=True, align=PP_ALIGN.CENTER,
  anchor=MSO_ANCHOR.MIDDLE)
T(s, x, yb + 74, CWD, 36, "보조 과제의 정답 · 뒤에 닫힘이 남은 프레임 (38.3%)에서만 계산", size=24, color=MUTED)
# 모식도 2 — 어디에 붙나: action expert 출력에서 갈라져 나온 보조 헤드
y2 = TOP + 414
for (bx, bw, l1, l2) in [(0, 160, "영상 3대", "관절 상태"), (196, 196, "action expert", "출력 720차원")]:
    rect(s, x + bx, y2, bw, 100, CARD, line=LINE, name=f"P 흐름 {l1}")
    T(s, x + bx, y2, bw, 100, [l1, l2], size=24, color=INK2, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, gap=0)
for ax in (160, 392):
    T(s, x + ax, y2, 36, 100, "→", size=30, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
rect(s, x + 428, y2, 404, 48, CARD, line=LINE, name="P 흐름 원래 손실")
T(s, x + 428, y2, 404, 48, "행동 50 step · 원래 손실", size=24, color=INK2, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
rect(s, x + 428, y2 + 52, 404, 48, ACC_T, line=ACC, name="P 흐름 보조 헤드")
T(s, x + 428, y2 + 52, 404, 48, "보조 헤드 → 관절 변화 · 손실 ×0.1", size=24, color=ACC, bold=True, align=PP_ALIGN.CENTER,
  anchor=MSO_ANCHOR.MIDDLE, wrap=False)
T(s, x, y2 + 112, CWD, 36, "보조 헤드 188,174 파라미터 · 학습 때만 쓴다 (공식 평가는 그대로)", size=24, color=MUTED)
rect(s, L, 852, CW, 96, BAND, name="W P 공통 설정")
T(s, L + 24, 852, CW - 48, 96,
  [[("W · P 공통  ", {"bold": True, "color": INK}),
    ("smolvla_base에서 시작 · 10만 step · batch 16 · 학습 seed 1000 · cosine 학습률 감쇠 (감쇠 구간도 10만 step)", {})],
   "학습 VRAM 최대 6.1 GB (상한 7.5 GB) · 평가 VRAM 약 4.9 GB · RTX 6000에서 동시에 약 16시간 · Baseline과 다른 것은 step 수와 손실뿐"],
  size=24, color=INK2, anchor=MSO_ANCHOR.MIDDLE, gap=4)

# ================================================================ 12 학습 쪽 개입 ② — FP32 · 10만 step
s = new_slide("학습 쪽 개입 ② — FP32 정밀도 · 학습량 10만 step",
              f"FP32 (준성): {JS['runs'][0]} / 500, 변경 로더 측정 · 공식 평가 아님 — 10만 step (경한): {KH['runs'][0]} / 500",
              "오준성 README (제출 레포 models/junsung_fp32) · 김경한 보고서 12/14 · docs/log_1214.md · numbers.json",
              "[~40초] FP32(준성): 전체 모델이 아니라 학습되는 약 1억 개(action expert · state projection)와 Adam 상태만 FP32로 바꿨다. 동결 VLM 약 3.5억 개는 "
              "BF16 그대로이고 AMP는 껐다. BF16은 유효 비트가 8개뿐이라 작은 갱신이 반올림으로 사라질 수 있다는 가설. RTX 3080 12 GB에서 3시간 4분, 학습 VRAM 최대 7,370 MiB. "
              "321/500은 저장한 정밀도를 복원하는 변경 로더로 잰 값이고, 원본 로더로 잰 공식 평가 점수는 없다. 그래서 공식 평가 값과 나란히 비교하지 않는다. "
              "10만 step(경한): 2.5만 → 5만 → 10만으로 303 → 339 → 402. 경한이 같은 방법(수업 레포 원본 수집 코드, task당 50개)으로 데모를 따로 모아 학습하고 따로 평가한 값(환경 B)이다. 데모 프레임 수는 환경 A 188,352, 환경 B 188,315로 거의 같다. "
              "W · P와 같은 10만 step 설정이라 학습 길이 효과를 보여 주는 대조군이지만, 환경이 달라 그대로 견줄 수는 없다.")
FW = 1000
rule(s, L, TOP, FW)
T(s, L, TOP + 16, FW, 44, [[("FP32 정밀도", {"bold": True, "size": 30}), ("    오준성", {"color": MUTED})]], size=24)
CWD = FW
rows3(L, TOP + 76, [("가설", "BF16의 유효 비트는 8개 (FP32 24개) — 작은 갱신이 반올림으로 사라질 수 있다", 40),
                    ("바꾼 것", "학습되는 99,880,992개 (action expert · state projection)와 Adam 상태만 FP32. "
                               "동결 VLM 350,165,184개는 BF16 그대로 · AMP 끔", 72),
                    ("설정", "2.5만 step · RTX 3080 12 GB에서 3시간 4분 · 학습 VRAM 최대 7,370 MiB", 40)])
ry = TOP + 268
rect(s, L, ry, FW, 1, LINE)
T(s, L, ry + 12, 380, 84, f"{JS['runs'][0]} / 500", size=56, color=ACC, font=MONO, anchor=MSO_ANCHOR.MIDDLE)
T(s, L, ry + 98, 380, 76, [f"변경 로더로 1회 측정 ({100 * JS['runs'][0] / 500:.1f}%)", "공식 평가 점수 아님"], size=24, color=INK2, gap=2)
bx0 = L + 404
T(s, bx0, ry + 16, FW - 404, 36, "같은 500회의 실패 단계 (변경 로더 측정)", size=24, color=MUTED)
for j, (nm, k) in enumerate([("파지 실패", "grasp"), ("배치·조작 실패", "place_manipulate")]):
    T(s, bx0 + j * 290, ry + 62, 280, 100,
      [[(nm, {"bold": True})], [(f"{JS['failure_stages'][k]}", {"font": MONO, "size": 44, "color": ACC}), (" 회", {"color": INK2})]],
      size=24, gap=2)
callout(s, L, TOP + 470, FW, 160, name="FP32 측정 조건", color=AMBER, tint=AMBER_T)
T(s, L + 32, TOP + 470, FW - 64, 160,
  [[("측정 조건", {"bold": True, "color": AMBER, "size": 26})],
   f"{JS['runs'][0]} / 500은 저장한 정밀도(dtype)를 복원하는 변경 로더로 잰 값이다. 원본 로더로 잰 공식 평가 점수는 없다. "
   "그래서 공식 평가 값 (Baseline · W · P)과 나란히 비교하지 않는다"],
  size=24, color=INK2, anchor=MSO_ANCHOR.MIDDLE, gap=6)
KX = L + FW + 64
KW = R - KX
rule(s, KX, TOP, KW)
T(s, KX, TOP + 16, KW, 44, [[("학습량 10만 step", {"bold": True, "size": 30}), ("    김경한", {"color": MUTED})]], size=24)
T(s, KX, TOP + 76, KW, 110, "2.5만 → 5만 → 10만 step, 학습률 감쇠 구간도 함께 늘렸다. 경한이 같은 방법으로 데모를 따로 모아 학습 · 평가했다 (환경 B)", size=24)
T(s, KX, TOP + 200, KW, 36, "10 task 합계 / 500 · 평가 1회 · 환경 B", size=24, color=MUTED)
hbars(s, KX, TOP + 250, [{"label": "2.5만", "value": 303, "text": "303", "color": BAR},
                         {"label": "5만", "value": 339, "text": "339", "color": BAR2},
                         {"label": "10만", "value": KH["runs"][0], "text": str(KH["runs"][0]), "color": ACC, "bold": True,
                          "vcolor": ACC}],
      label_w=90, max_w=400, vmax=500, bar_h=48, gap=18, value_w=90)
T(s, KX, TOP + 456, KW, 40, "파지 실패 111 → 58건 (경한 보고서)", size=24, color=INK2)
rect(s, KX, TOP + 520, KW, 110, BAND, name="10만 step 비교 대상")
T(s, KX + 24, TOP + 520, KW - 48, 110, [[("W · P와 같은 10만 step 설정. ", {"bold": True}),
                                         ("학습 길이의 효과를 보여 주는 대조군이다. 환경이 달라 W · P와 그대로 견줄 수는 없다", {})]],
  size=24, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================ 13 결과 종합
done = FIN is not None          # W · P 의 500회 전체 값이 있다
interim = INT is not None       # 중간값만 있다
SC = INT["score"] if interim else None
N_INT = INT["n_common"] if interim else 0
kfin = (done or interim) and FINAL == "K"
k_total = K_RES["total"] if K_RES else KH["runs"][0]
K_BASE = 303  # 환경 B (경한 측정)의 Baseline 2.5만 step 1회 — 김경한 보고서 12/14 · docs/log_1214.md 12/15 20:20
if done:
    # 최종 판 (12/15 20:20): 막대를 평가 환경별로 묶는다. 같은 환경 안의 비교만 유효하다.
    fin_tot = FIN["total"]
    s = new_slide("결과 2 — 학습 쪽 개입은 Baseline을 넘었다",
                  f"최종 모델 {FIN_NAME} {fin_tot} / 500 — "
                  + (f"같은 환경의 Baseline {B['mean']:.1f} ± {B['sd']:.1f}에서 {fin_tot - B['mean']:+.0f}회" if FINAL != "K"
                     else f"같은 환경의 Baseline {K_BASE}에서 {fin_tot - K_BASE:+d}회"),
                  "docs/run_logs/select_final/select_v3.json · numbers.json · 김경한 보고서 12/14 · docs/log_1214.md (12/15 20:02 · 20:20)",
                  "[~40초] 막대는 평가 환경별로 묶었다. 환경 A는 dell05와 DGX Spark에서 평가했고 이 발표의 데모 500개로 학습했다: "
                  f"Baseline {B['mean']:.1f} ± {B['sd']:.1f}에서 W {W_RES['total']}, P {P_RES['total']}. 환경 B는 경한이 같은 방법으로 데모를 따로 모아 학습하고 따로 잰 값이다: "
                  f"Baseline {K_BASE}에서 10만 step {k_total}. 같은 가중치를 두 환경에서 잰 것이 아니라서 {k_total}와 {W_RES['total']}을 그대로 견줄 수 없다. "
                  "같은 환경 안의 비교만 유효하다. 최종 모델은 W다. 같은 500회에서 10만 step이 W보다 높았다는 것을 본 뒤에 내린 결정이다. "
                  "이유는 셋: 실패 분석에서 나온 방법이고, 처음 정한 규칙(W · P 중 합계가 높은 쪽)으로도 W이고, 10만 step은 학습 길이 효과를 보여 주는 "
                  "대조군이기 때문이다. W · P · 10만 step은 평가 1회라 표준편차가 없다. Baseline 3회의 표준편차 5.0이 참고 폭이다. "
                  "W · P의 T9는 순차 공식 평가와 seed를 나눠 돈 평가를 합친 값이다."
                  + (f" 제출 가중치 model.safetensors md5: {RES['final_md5']}." if RES.get("final_md5") else ""))
    T(s, L, TOP, CW, 36, "10 task 합계 / 500 · 같은 공개 seed 500회 · Baseline은 3회 평균 ± 표준편차, 나머지는 평가 1회 · "
                         "괄호는 같은 환경의 Baseline 대비", size=24, color=MUTED)
    BW = dict(label_w=380, max_w=960, vmax=500, bar_h=64, gap=18, value_w=340, size=28)
    T(s, L, TOP + 56, CW, 36, [[("환경 A", {"bold": True}),
                                 ("   dell05 · DGX Spark에서 평가 · 이 발표의 데모 500개로 학습", {"color": MUTED})]], size=24)
    rowsA = [{"label": "Baseline 2.5만 step", "value": B["mean"], "text": f"{B['mean']:.1f} ± {B['sd']:.1f}", "color": BAR}]
    for k, nm, r, col in (("W", "W 파지 프레임 가중 10만", W_RES, BLUE), ("P", "P 파지 자세 예측 10만", P_RES, C_P)):
        fin = FINAL == k
        rowsA.append({"label": nm, "value": r["total"], "color": col, "bold": fin, "vcolor": col if fin else INK,
                      "text": f"{r['total']}  ({r['total'] - B['mean']:+.0f})" + ("  ← 최종" if fin else "")})
    ya = hbars(s, L, TOP + 104, rowsA, **BW)
    rect(s, L, ya + 22, CW, 1, LINE)
    T(s, L, ya + 36, CW, 36, [[("환경 B", {"bold": True}),
                                ("   경한 측정 · 같은 방법으로 데모를 따로 모아 학습", {"color": MUTED})]], size=24)
    rowsB = [{"label": "Baseline 2.5만 step", "value": K_BASE, "text": str(K_BASE), "color": BAR},
             {"label": "10만 step", "value": k_total, "color": C_K, "bold": kfin, "vcolor": C_K if kfin else INK,
              "text": f"{k_total}  ({k_total - K_BASE:+d})" + ("  ← 최종" if kfin else "")}]
    yb = hbars(s, L, ya + 84, rowsB, **BW)
    T(s, L, yb + 24, CW, 80,
      [f"같은 환경 안의 비교만 유효하다 — 두 환경은 데모 수집 · 학습 · 평가를 따로 해 {k_total}와 {W_RES['total']}을 그대로 견줄 수 없다",
       "최종 모델 W는 결과를 본 뒤 결정했다 (실패 분석에서 나온 방법) · W · P의 T9는 seed를 나눠 돈 평가를 합친 값"],
      size=24, color=MUTED, gap=6, name="결과 주석")
else:
    done = FIN is not None          # W · P 의 500회 전체 값이 있다
    interim = INT is not None       # 22:00 중간값만 있다
    SC = INT["score"] if interim else None
    N_INT = INT["n_common"] if interim else 0
    RULE = ("12/15 22:00의 dell05 중간값 기준. W · P가 둘 다 끝낸 같은 에피소드에서 10만 step · W · P의 성공 수를 비교한다. "
            "동점이면 경한 → W → P")
    if done:
        msg18 = (f"최종 모델 {FIN_NAME} {FIN['total']} / 500 — Baseline {B['mean']:.1f} ± {B['sd']:.1f}에서 "
                 f"{FIN['total'] - B['mean']:+.0f}회")
    elif interim:
        msg18 = (f"22:00 중간값 · 같은 에피소드 {N_INT}회: 10만 step {SC['K']} · W {SC['W']} · P {SC['P']} — "
                 f"최종 모델 = {FIN_NAME}")
    else:
        msg18 = f"10만 step {KH['runs'][0]} / 500 — W · P는 dell05에서 공식 평가 중"
    s = new_slide("결과 2 — 학습 쪽 개입은 Baseline을 넘었다", msg18,
                  "numbers.json · 김경한 보고서 12/14 · dell05 공식 평가 (eval_*_100k_b) · docs/log_1214.md (12/15 17:50 규칙)",
                  "[~40초] Baseline은 3회 평균, 나머지는 1회. 10만 step은 다른 머신에서 쟀다(같은 Baseline이 머신에 따라 281~303). "
                  "W · P는 dell05에서 공식 스크립트로 평가한다. 최종 모델은 결과를 보기 전에 정한 규칙으로 골랐다: 12/15 22:00의 dell05 중간값으로, "
                  "W · P가 둘 다 끝낸 같은 에피소드에서 10만 step · W · P의 성공 수를 비교. 중간값이라 비교 집합이 어려운 task에 몰려 있고, "
                  "10만 step은 다른 머신 값이라는 치우침이 있다. dell05 평가는 끝까지 돌려 500회 전체 값으로 바꾼다. "
                  "FP32 321은 변경 로더 측정이라 공식 평가가 아니어서 이 비교에 넣지 않았다.")
    T(s, L, TOP, 1000, 36, "10 task 합계 / 500 · Baseline은 3회 평균 ± 표준편차, 나머지는 평가 1회", size=24, color=MUTED)
    kfin = (done or interim) and FINAL == "K"
    k_total = K_RES["total"] if K_RES else KH["runs"][0]
    rows = [{"label": "Baseline 2.5만 step", "value": B["mean"], "text": f"{B['mean']:.1f} ± {B['sd']:.1f}", "color": BAR},
            {"label": RES.get("K_label", "10만 step (재평가)") if K_RES else "10만 step", "value": k_total,
             "text": str(k_total) + ("  ← 최종" if (kfin and done) else ""), "color": BLUE if kfin else BAR2, "bold": kfin,
             "vcolor": BLUE if kfin else INK}]
    if interim:
        hbars(s, L, TOP + 56, rows, label_w=340, max_w=440, vmax=500, bar_h=52, gap=20, value_w=260, size=26)
        y2 = TOP + 216
        rect(s, L, y2 - 14, 1050, 1, LINE)
        T(s, L, y2, 1050, 36, f"같은 에피소드 {N_INT}회의 성공 수 · dell05 12/15 22:00 중간값", size=24, color=MUTED)
        rows2 = []
        for k, nm in (("K", "10만 step"), ("W", "W 파지 프레임 가중 10만"), ("P", "P 파지 자세 예측 10만")):
            fin = FINAL == k
            rows2.append({"label": nm, "value": SC[k], "text": f"{SC[k]} / {N_INT}" + ("  ← 최종" if fin else ""),
                          "color": BLUE if fin else BAR2, "bold": fin, "vcolor": BLUE if fin else INK})
        yend = hbars(s, L, y2 + 48, rows2, label_w=340, max_w=440, vmax=max(1, N_INT), bar_h=52, gap=20, value_w=300, size=26)
    else:
        for k, nm, r in (("W", "W 파지 프레임 가중 10만", W_RES), ("P", "P 파지 자세 예측 10만", P_RES)):
            if r:
                fin = done and FINAL == k
                rows.append({"label": nm, "value": r["total"], "text": str(r["total"]) + ("  ← 최종" if fin else ""),
                             "color": BLUE, "bold": fin, "vcolor": BLUE})
            else:
                rows.append({"label": nm, "pending": True, "text": "dell05 평가 중"})
        yend = hbars(s, L, TOP + 64, rows, label_w=340, max_w=440, vmax=500, bar_h=68, gap=32, value_w=260, size=26)
    T(s, L, yend + 32, 1050, 160,
      [f"참고: 학습부 FP32 (준성) {JS['runs'][0]} / 500은 변경 로더 측정이라 공식 평가가 아니다. 위 값들과 나란히 비교하지 않는다",
       "10만 step은 다른 머신에서 잰 값 (같은 Baseline이 머신에 따라 281~303). W · P는 dell05 (RTX 3090), 공식 스크립트"],
      size=24, color=MUTED, gap=8, name="결과 주석")
    if done:
        where = RES.get("final_where", "평가 1회" if (FINAL == "K" and not K_RES) else "dell05 공식 평가 1회차")
        callout(s, 1200, TOP, 608, 220, name="최종 모델", color=BLUE, tint=BLUE_T)
        T(s, 1232, TOP + 14, 560, 96, f"{FIN['total']} / 500", size=72, color=BLUE, font=MONO, anchor=MSO_ANCHOR.MIDDLE)
        T(s, 1232, TOP + 118, 560, 90, [[(f"최종 모델 = {FIN_NAME}", {"bold": True, "size": 26})], where], size=24, color=INK2, gap=4)
        lines = RES.get("summary_lines") or []
        if lines:
            ch_ = min(426, 56 + 76 * len(lines))  # 줄 수에 맞춘 카드 높이 (한 줄이 두 줄로 넘어가도 들어가게)
            card(s, 1200, TOP + 244, 608, ch_, name="결과 요약")
            T(s, 1232, TOP + 244, 544, ch_, lines, size=24, anchor=MSO_ANCHOR.MIDDLE, gap=10)
    elif interim:
        callout(s, 1200, TOP, 608, 220, name="최종 모델 (중간값)", color=BLUE, tint=BLUE_T)
        T(s, 1232, TOP + 14, 560, 96, f"{SC[FINAL]} / {N_INT}", size=72, color=BLUE, font=MONO, anchor=MSO_ANCHOR.MIDDLE)
        T(s, 1232, TOP + 118, 560, 90, [[(f"최종 모델 = {FIN_NAME}", {"bold": True, "size": 26})],
                                         f"같은 에피소드 {N_INT}회 · 22:00 중간값"], size=24, color=INK2, gap=4)
        card(s, 1200, TOP + 244, 608, 426, name="제출 규칙")
        T(s, 1232, TOP + 244, 544, 426,
          [[("최종 모델 규칙 (결과 전에 고정)", {"bold": True, "size": 26})], RULE,
           [("중간값의 한계", {"bold": True})],
           "10만 step은 다른 머신 값이다. 비교 집합이 먼저 돌린 어려운 task에 몰려 있다",
           [("dell05 평가는 끝까지 돌려 500회 전체 값으로 바꾼다", {"color": AMBER})]], size=24, anchor=MSO_ANCHOR.MIDDLE, gap=8)
    else:
        callout(s, 1200, TOP, 608, 250, name="중간값", color=AMBER, tint=AMBER_T)
        T(s, 1232, TOP, 544, 250,
          [[("중간값 (공식 수치 아님)", {"bold": True, "color": AMBER, "size": 26})],
           [("W 83% · P 82%", {"font": MONO, "size": 44, "color": INK})],
           "Spark에서 먼저 끝난 회차 (task당 8~27회). 같은 seed의 Baseline은 64%"], size=24, color=INK2,
          anchor=MSO_ANCHOR.MIDDLE, gap=6)
        card(s, 1200, TOP + 274, 608, 330, name="제출 규칙")
        T(s, 1232, TOP + 274, 544, 330,
          [[("최종 모델 규칙 (결과 전에 고정)", {"bold": True, "size": 26})], RULE,
           [("값이 나오면 이 장의 막대와 다음 두 장을 채운다", {"color": AMBER})]], size=24, anchor=MSO_ANCHOR.MIDDLE, gap=8)

# ================================================================ 13b 실패 단계 분포의 변화 (최종 판)
# W · P 의 단계별 실패 수가 있을 때만 만든다 (results_final.json 의 W.stages · P.stages · K_stages).
if done and W_RES.get("stages") and P_RES.get("stages"):
    SW, SP, SK_ = W_RES["stages"], P_RES["stages"], RES.get("K_stages")
    bw = lambda k: (round(st[k]), stage_of(SW, k))
    (g_b, g_w), (p_b, p_w), (t_b, t_w) = bw("grasp"), bw("place_manipulate"), bw("transport")
    half = "으로 절반" if g_w <= st["grasp"] / 2 else ""
    same_t = "으로 그대로" if abs(t_w - t_b) <= 2 else ""
    msg_st = (f"W: 파지 실패 {g_b} → {g_w}{half} · 배치·조작 {p_b} → {p_w} · 운반은 {t_b} → {t_w}{same_t}")
    wpt = W_RES.get("stages_per_task") or {}
    rest = ""
    if wpt:
        top_g = sorted(TASKS, key=lambda t: -wpt[t]["grasp"])[:2]
        top_t = max(TASKS, key=lambda t: wpt[t]["transport"])
        rest = (f" W에 남은 파지 실패는 {top_g[0]} {wpt[top_g[0]]['grasp']} · {top_g[1]} {wpt[top_g[1]]['grasp']}에 몰려 있고, "
                f"운반 실패는 {top_t}이 {wpt[top_t]['transport']}으로 가장 많다.")
    s = new_slide("어느 단계가 줄었나 — 실패 단계 분포의 변화", msg_st,
                  "docs/run_logs/select_final/stages_final.json · numbers.json",
                  "[~30초] 실패 분석 1과 같은 자동 판정 규칙(failure_analysis.py)으로, 최종 판정과 같은 500회의 실패를 단계별로 나눴다. "
                  f"{msg_st}. P는 파지 {stage_of(SP, 'grasp')}, 배치·조작 {stage_of(SP, 'place_manipulate')}."
                  + (f" 10만 step(환경 B, 경한 측정)은 파지 {stage_of(SK_, 'grasp')}, 배치·조작 {stage_of(SK_, 'place_manipulate')}." if SK_ else "")
                  + rest + " Baseline은 3회 평균, 나머지는 평가 1회다.")
    T(s, L, TOP, CW, 36, "실패 수 / 500 · Baseline은 3회 평균, 나머지는 평가 1회 · Baseline과 같은 자동 판정 규칙"
                         + (" · 10만 step은 환경 B" if SK_ else ""), size=24, color=MUTED)
    ser_st = [("Baseline 2.5만 (A)", [st[k] for k, _ in STAGES], BAR, "0.0"),
              ("W 10만 (A)", [stage_of(SW, k) for k, _ in STAGES], BLUE, "0"),
              ("P 10만 (A)", [stage_of(SP, k) for k, _ in STAGES], C_P, "0")]
    if SK_:
        ser_st.append(("10만 step (B)", [stage_of(SK_, k) for k, _ in STAGES], C_K, "0"))
    cd = CategoryChartData()
    cd.categories = [nm for _, nm in STAGES]
    for nm, v, _, _ in ser_st:
        cd.add_series(nm, v)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, E(L), E(TOP + 40), E(CW), E(460), cd)
    gf.name = "실패 단계 변화 차트"
    ch = gf.chart
    style_chart(ch, legend=True)
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale, ch.value_axis.major_unit = 0, 120, 20
    ch.plots[0].gap_width = 70
    ch.plots[0].overlap = 0
    for sr, (_, _, col, fmt) in zip(ch.plots[0].series, ser_st):
        sr.format.fill.solid()
        sr.format.fill.fore_color.rgb = col
        labels(sr, fmt=fmt)
    # Baseline → 최종 모델(W) 의 변화만 큰 숫자로
    ty, th = TOP + 524, 136
    rect(s, L, ty, CW, th, BAND, name="Baseline → W 요약")
    T(s, L + 28, ty, 250, th, [[("Baseline → W", {"bold": True})], [("환경 A", {"color": MUTED})]], size=24,
      anchor=MSO_ANCHOR.MIDDLE, gap=2)
    tiles = [("파지", g_b, g_w), ("배치·조작", p_b, p_w), ("운반", t_b, t_w),
             ("실패 합계", round(tot_fail), sum(stage_of(SW, k) for k, _ in STAGES))]
    tw_ = (CW - 290) / 4
    for i, (nm, a, b) in enumerate(tiles):
        tx_ = L + 290 + i * tw_
        if i:
            rect(s, tx_ - 20, ty + 24, 1, th - 48, BAR_L)
        T(s, tx_, ty + 18, tw_ - 30, 36, nm, size=24, color=INK2)
        T(s, tx_, ty + 56, tw_ - 30, 64, [[(f"{a} → ", {"color": INK2}), (str(b), {"color": BLUE, "bold": True})]], size=44,
          font=MONO, anchor=MSO_ANCHOR.MIDDLE, wrap=False)

# ================================================================ 14 task별 · 실패 단계 변화
g0, p0 = st["grasp"], st["place_manipulate"]
kpt = (K_RES or KH)["per_task"]
if done:
    # 최종 판: task별 성공 수와, 최종 모델과 다른 두 모델의 차이 (실패 단계는 앞 장 13b)
    PT = {"W": W_RES["per_task"], "P": P_RES["per_task"], "K": kpt}
    TAG = {"W": "W", "P": "P", "K": "10만"}
    ENV = {"W": "A", "P": "A", "K": "B"}
    oth = [k for k in ("W", "P", "K") if k != FINAL]
    hi = [t for t in TASKS if all(PT[FINAL][t] > PT[o][t] for o in oth)]
    lo = [t for t in TASKS if all(PT[FINAL][t] < PT[o][t] for o in oth)]
    josa = "은" if FINAL == "K" else "는"
    lo_desc = "서랍·문을 여는 " if (FINAL == "W" and lo == ["T4", "T5", "T7", "T9"]) else ""
    msg19 = RES.get("task_msg") or (f"{TAG[FINAL]}{josa} {' · '.join(hi)}에서 가장 높고, "
                                    f"{lo_desc}{' · '.join(lo)}에서는 가장 낮다")
    s = new_slide("어디가 나아졌나 — task별 성공 수", msg19,
                  "docs/run_logs/select_final/select_v3.json · numbers.json · 김경한 보고서 12/14",
                  "[~30초] 왼쪽: task별 성공 수. Baseline에서 낮았던 T3 · T7 · T10이 세 모델 모두에서 올랐다. 오른쪽: 최종 모델과 다른 두 모델의 "
                  f"차이. {msg19}. 같은 환경(A)의 비교는 W와 P 사이이고, 10만 step과의 차이는 환경이 달라 참고 값이다. "
                  "방법마다 강한 task가 다르다는 점이 향후 과제(MoE)로 이어진다.")
    series = [("Baseline 2.5만 (A)", [B["per_task_mean"][t] for t in TASKS], BAR)]
    for k, nm, col in (("W", "W 10만 (A)", BLUE), ("P", "P 10만 (A)", C_P), ("K", "10만 step (B)", C_K)):
        series.append((nm, [PT[k][t] for t in TASKS], col))  # 모델별 고정색 (18장 막대와 같다)
    T(s, L, TOP, 1040, 36, "task별 성공 수 / 50 · Baseline은 3회 평균 · (A) (B)는 평가 환경", size=24, color=MUTED)
    cd = CategoryChartData()
    cd.categories = TASKS
    for nm, v, _ in series:
        cd.add_series(nm, v)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, E(L), E(TOP + 40), E(1040), E(620), cd)
    gf.name = "task별 비교 차트"
    ch = gf.chart
    style_chart(ch, legend=True)
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale, ch.value_axis.major_unit = 0, 50, 10
    ch.plots[0].gap_width = 50
    ch.plots[0].overlap = 0
    for sr, (_, _, col) in zip(ch.plots[0].series, series):
        sr.format.fill.solid()
        sr.format.fill.fore_color.rgb = col
    tx, tw = 1200, 608
    T(s, tx, TOP, tw, 36, f"{TAG[FINAL]}와 다른 두 모델의 차이 · 성공 수 / 50", size=24, color=MUTED)
    heads = ["task", TAG[FINAL]] + [f"{TAG[FINAL]} − {TAG[o]}" for o in oth]
    cxs, cws = [0, 130, 262, 432], [120, 110, 150, 164]
    for j, hd in enumerate(heads):
        T(s, tx + cxs[j] + (12 if j == 0 else 0), TOP + 50, cws[j], 44, hd, size=24, color=BLUE if j == 1 else MUTED,
          bold=(j == 1), align=PP_ALIGN.RIGHT if j else PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)
    rect(s, tx, TOP + 96, tw, 1, BAR)
    rh = 40
    for i, t in enumerate(TASKS + ["합계"]):
        tot = t == "합계"
        val = (lambda k: sum(PT[k].values())) if tot else (lambda k: PT[k][t])
        y = TOP + 98 + i * rh
        if tot:
            rect(s, tx, y, tw, rh, BAND)
        T(s, tx + 12, y, 108, rh, t, size=24, bold=tot, anchor=MSO_ANCHOR.MIDDLE)
        T(s, tx + cxs[1], y, cws[1], rh, str(val(FINAL)), size=24, font=MONO, bold=True, color=BLUE, align=PP_ALIGN.RIGHT,
          anchor=MSO_ANCHOR.MIDDLE)
        for j, o in enumerate(oth, start=2):
            d = val(FINAL) - val(o)
            T(s, tx + cxs[j], y, cws[j], rh, "0" if d == 0 else f"{d:+d}".replace("-", "−"), size=24, font=MONO, bold=(d > 0),
              color=BLUE if d > 0 else (ACC if d < 0 else MUTED), align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        rect(s, tx, y + rh, tw, 1, LINE)
    same = [o for o in oth if ENV[o] == ENV[FINAL]]
    diff = [o for o in oth if ENV[o] != ENV[FINAL]]
    note = []
    if same:
        note.append(f"{TAG[FINAL]} − {TAG[same[0]]}는 같은 환경 ({ENV[FINAL]})의 비교다")
    if diff:
        note.append(" · ".join(f"{TAG[FINAL]} − {TAG[o]}" for o in diff) + "은 환경이 달라 참고 값이다")
    T(s, tx, TOP + 98 + 11 * rh + 14, tw, 110, ". ".join(note), size=24, color=MUTED)
else:
    g0, p0 = st["grasp"], st["place_manipulate"]
    kpt = (K_RES or KH)["per_task"]
    if FIN_ST:
        msg19 = (f"최종 모델의 파지 실패 {g0:.0f} → {stage_of(FIN_ST, 'grasp')}회 · "
                 f"배치·조작 {p0:.0f} → {stage_of(FIN_ST, 'place_manipulate')}회")
    elif interim:
        msg19 = f"같은 에피소드 {N_INT}회 기준 task별 성공 수 (22:00 중간값) · 왼쪽 차트는 500회 값"
    else:
        msg19 = ("10만 step: " + " · ".join(f"{t} {B['per_task_mean'][t]:.0f} → {kpt[t]}" for t in ("T3", "T7", "T10"))
                 + (" — 최종 모델은 단계별 값이 없다" if done else " — W · P 값은 평가가 끝나면 채운다"))
    s = new_slide("어디가 나아졌나 — task별 성공과 실패 단계", msg19,
                  "numbers.json · failure_analysis.json · 김경한 보고서 12/14" + (" · dell05 22:00 중간값" if interim else ""),
                  "[~40초] 왼쪽: task별 성공 수. Baseline에서 낮았던 T3 · T7 · T10이 어떻게 변했는지 본다. 오른쪽: "
                  + ("W · P가 둘 다 끝낸 같은 에피소드에서 세 모델의 task별 성공 수. 중간값이라 task마다 회차가 다르다. "
                     if interim else
                     "실패 단계가 어떻게 변했는지 — 실패 분석에서 대상으로 삼은 파지 단계가 줄었는지가 핵심이다. ")
                  + "경한 10만 step 모델은 단계별 값이 없어 합계와 task별 값만 있다. FP32는 변경 로더 측정이라 이 비교에 넣지 않았다.")
    series = [("Baseline 2.5만", [B["per_task_mean"][t] for t in TASKS], BAR),
              ("10만 step", [kpt[t] for t in TASKS], BLUE if kfin else INK2)]
    if done and FINAL in ("W", "P"):
        series.append((f"최종 {FINAL} 10만", [FIN["per_task"][t] for t in TASKS], BLUE))
    T(s, L, TOP, 1040, 36, "task별 성공 수 / 50 · Baseline은 3회 평균", size=24, color=MUTED)
    cd = CategoryChartData()
    cd.categories = TASKS
    for nm, v, _ in series:
        cd.add_series(nm, v)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, E(L), E(TOP + 40), E(1040), E(620), cd)
    gf.name = "task별 비교 차트"
    ch = gf.chart
    style_chart(ch, legend=True)
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale, ch.value_axis.major_unit = 0, 50, 10
    ch.plots[0].gap_width = 60
    ch.plots[0].overlap = -5
    for sr, (_, _, col) in zip(ch.plots[0].series, series):
        sr.format.fill.solid()
        sr.format.fill.fore_color.rgb = col
    tx, tw = 1200, 608
    if interim:
        T(s, tx, TOP, tw, 36, "같은 에피소드 기준 task별 성공 수 · 22:00 중간값", size=24, color=MUTED)
        heads = ["task", "회차", "10만", "W", "P"]
        cxs = [0, 150, 266, 382, 498]
        fcol = {"K": 2, "W": 3, "P": 4}.get(FINAL)
        for j, hd in enumerate(heads):
            T(s, tx + cxs[j] + (12 if j == 0 else 0), TOP + 50, 110, 44, hd, size=24, color=BLUE if j == fcol else MUTED,
              bold=(j == fcol), align=PP_ALIGN.RIGHT if j else PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)
        rect(s, tx, TOP + 96, tw, 1, BAR)
        tasks_i = sorted(INT["per_task"], key=lambda t: int(t[1:]))
        rh = min(46, 440 // (len(tasks_i) + 1))
        for i, t in enumerate(tasks_i + ["합계"]):
            tot = t == "합계"
            d = {"n": N_INT, **SC} if tot else INT["per_task"][t]
            y = TOP + 98 + i * rh
            if tot:
                rect(s, tx, y, tw, rh, BAND)
            T(s, tx + 12, y, 138, rh, t, size=24, bold=tot, anchor=MSO_ANCHOR.MIDDLE)
            for j, k in enumerate(("n", "K", "W", "P"), start=1):
                T(s, tx + cxs[j], y, 110, rh, str(d[k]), size=24, font=MONO, bold=(j == fcol),
                  color=BLUE if j == fcol else (MUTED if j == 1 else INK), align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
            rect(s, tx, y + rh, tw, 1, LINE)
        T(s, tx, TOP + 98 + (len(tasks_i) + 1) * rh + 16, tw, 110,
          "W · P가 둘 다 끝낸 에피소드만 센 값이다. 500회 전체 값과 실패 단계는 평가가 끝나면 바꾼다", size=24, color=MUTED)
    else:
        T(s, tx, TOP, tw, 36, "실패 단계 변화 (회) · Baseline은 3회 평균", size=24, color=MUTED)
        heads = ["", "Baseline", {"W": "최종 W", "P": "최종 P", "K": "최종 10만"}.get(FINAL, "최종") if done else "최종"]
        cxs = [0, 240, 430]
        for j, hd in enumerate(heads):
            T(s, tx + cxs[j], TOP + 50, 166 if j else 200, 44, hd, size=24, color=BLUE if j == 2 else MUTED, bold=(j == 2),
              align=PP_ALIGN.RIGHT if j else PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)
        rect(s, tx, TOP + 96, tw, 1, BAR)
        for i, (k, nm) in enumerate(STAGES):
            y = TOP + 98 + i * 62
            hot = k == "grasp"
            if hot:
                rect(s, tx, y, tw, 61, ACC_T)
            T(s, tx + 12, y, 188, 61, nm, size=24, bold=hot, color=ACC if hot else INK, anchor=MSO_ANCHOR.MIDDLE)
            vals = [f"{st[k]:.0f}", str(stage_of(FIN_ST, k)) if FIN_ST else "—"]
            for j, v in enumerate(vals):
                T(s, tx + cxs[j + 1], y, 154, 61, v, size=26, font=MONO, bold=hot or (j == 1 and bool(FIN_ST)),
                  color=(BLUE if done else AMBER) if j == 1 else (ACC if hot else INK), align=PP_ALIGN.RIGHT,
                  anchor=MSO_ANCHOR.MIDDLE)
            rect(s, tx, y + 61, tw, 1, LINE)
        yy = TOP + 98 + 5 * 62 + 24
        if FIN_ST:
            callout(s, tx, yy, tw, 210, name="단계 변화 요약", color=BLUE, tint=BLUE_T)
            T(s, tx + 32, yy, tw - 64, 210,
              [[(f"파지 실패 {g0:.0f} → {stage_of(FIN_ST, 'grasp')}회", {"bold": True, "color": BLUE, "size": 30})],
               f"배치·조작 {p0:.0f} → {stage_of(FIN_ST, 'place_manipulate')}회. "
               "실패 분석의 대상인 '파지 순간' 실패가 얼마나 줄었는지가 핵심"], size=24, color=INK2, anchor=MSO_ANCHOR.MIDDLE, gap=8)
        elif done:
            callout(s, tx, yy, tw, 210, name="단계 변화 요약", color=BLUE, tint=BLUE_T)
            T(s, tx + 32, yy, tw - 64, 210,
              [[("파지 실패 111 → 58건 (10만 step)", {"bold": True, "color": BLUE, "size": 30})],
               "경한 보고서 12/14: 같은 머신의 Baseline 2.5만 step과 비교한 값. 10만 step 모델의 나머지 단계 값은 없다"],
              size=24, color=INK2, anchor=MSO_ANCHOR.MIDDLE, gap=8)
        else:
            callout(s, tx, yy, tw, 210, name="단계 변화 대기", color=AMBER, tint=AMBER_T)
            T(s, tx + 32, yy, tw - 64, 210,
              [[("최종 모델 열은 평가 중", {"bold": True, "color": AMBER, "size": 26})],
               "dell05 공식 평가가 끝나면 최종 모델의 task별 막대와 실패 단계를 채운다. 10만 step 모델은 합계와 task별 값만 있다"],
              size=24, color=INK2, anchor=MSO_ANCHOR.MIDDLE, gap=8)

# ================================================================ 15 같은 seed 실패 → 성공 영상
succ = RES.get("success_video")
if succ and not Path(succ).is_absolute():
    succ = str(TP / succ)  # 팀 프로젝트 폴더 기준 상대 경로
succ_ok = bool(succ) and Path(succ).exists()
base_v = Path(RES.get("base_video") or ASSETS / "T3_failure_seed100000.mp4")
s = new_slide("같은 장면 — Baseline은 놓치고, 최종 모델은 잡는다",
              RES.get("pair_msg", "T3 케첩 → 바구니 · 공개 seed 100000 · 같은 물체 배치에서 시작"),
              "Baseline 평가 영상 (eval_smolvla_t1_t10) · " + RES.get("success_video_source", "최종 모델 공식 평가 영상"),
              "[~35초] 같은 seed, 같은 물체 배치. 왼쪽 Baseline은 물체 옆에서 닫고 빈손으로 진행한다. 오른쪽 최종 모델은 같은 장면에서 "
              "물체를 잡아 옮긴다. 두 영상 모두 공식 평가 때 자동 저장된 원본이다.")
VW = 800
T(s, L, TOP, VW, 40, [[("Baseline 2.5만 step", {"bold": True}), ("   실패", {"bold": True, "color": ACC})]], size=26)
h = movie(s, base_v, L, TOP + 50, VW, "Baseline 실패 영상 (원본)", at_sec=RES.get("base_video_poster_sec", 4.0))
T(s, L, TOP + 50 + h + 14, VW, 80,
  RES.get("base_video_caption", "케첩 옆에서 닫은 뒤 빈손으로 바구니까지 가서 놓는다 (50.7초)"), size=24, color=INK2)
x2 = R - VW
if succ_ok:
    T(s, x2, TOP, VW, 40, [[(f"최종 {FIN_TAG} 10만 step" if FIN_TAG != "10만 step" else "최종 10만 step", {"bold": True}),
                            ("   성공", {"bold": True, "color": BLUE})]], size=26)
    movie(s, Path(succ), x2, TOP + 50, VW, "최종 모델 성공 영상", at_sec=RES.get("success_video_poster_sec", 6.0))
    T(s, x2, TOP + 50 + h + 14, VW, 80, RES.get("success_video_caption", "같은 장면에서 케첩을 잡아 바구니에 넣는다"),
      size=24, color=INK2)
else:
    T(s, x2, TOP, VW, 40, [[(("최종 10만 step" if FIN_TAG == "10만 step" else f"최종 {FIN_TAG} 10만 step") if FIN_TAG
                             else "최종 모델 10만 step", {"bold": True}),
                            ("   영상 준비 중" if FIN_TAG else "   평가 중", {"bold": True, "color": AMBER})]], size=26)
    ph = rect(s, x2, TOP + 50, VW, h, AMBER_T, line=AMBER, name="성공 영상 자리")
    ph.line.dash_style = 4
    T(s, x2, TOP + 50, VW, h, ["최종 모델의 같은 seed 영상", [("공식 평가가 끝나면 넣는다", {"size": 24, "bold": False})]],
      size=30, bold=True, color=AMBER, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, gap=8)
    T(s, x2, TOP + 50 + h + 14, VW, 80, "평가 영상은 공식 스크립트가 seed별로 자동 저장한다", size=24, color=MUTED)
callout(s, L, 846, CW, 88, name="같은 seed 설명")
T(s, L + 32, 846, CW - 64, 88, [[("같은 seed = 같은 물체 배치. ", {"bold": True, "color": ACC}),
                                 ("두 영상은 공식 평가가 저장한 원본 그대로다 (자르거나 확대하지 않음)", {})]],
  size=26, anchor=MSO_ANCHOR.MIDDLE)

section(4)
# ================================================================ 16 결론과 한계
conc = RES.get("conclusion")
s = new_slide("결론과 한계",
              "실패의 중심은 파지 순간 — 데모가 아니라 학습 방식을 바꿔야 줄었다",
              "docs/log_1214.md · docs/prereg.md · numbers.json · 그림 출처: AtomicVLA (arXiv:2603.07648, CC BY 4.0)",
              "[~40초] 결론: 실패의 중심은 파지 순간(영상보다 관절 상태를 따름), 데모 쪽 네 시도는 기각, 학습 쪽 개입은 Baseline을 넘음. 최종 모델은 W다 — 실패 분석에서 나온 방법이고, "
              "같은 500회에서 10만 step 402가 더 높았다는 것을 본 뒤에 내린 결정이라는 점을 밝힌다. "
              "한계: W · P · 10만 step은 평가 1회라 표준편차가 없다(Baseline 3회의 SD 5.0이 참고 폭). 평가 환경마다 Baseline이 다르다 — 환경 A는 281.3(3회), "
              "경한이 같은 방법으로 데모를 따로 모아 학습하고 잰 환경 B는 303(1회), 준성 환경은 기록이 없다. 같은 가중치를 여러 환경에서 잰 것이 아니라서 이 차이에는 "
              "데모 수집 · 학습 · 평가 기기 차이가 섞여 있고(데모는 같은 수집 코드, 프레임 수 188,352 대 188,315), 그래서 402와 387도 그대로 견줄 수 없다. 같은 환경 안의 비교(303 → 402, 281.3 → 387 · 379)만 유효하다. "
              "FP32는 변경 로더로 잰 값이라 공식 평가가 아니다. "
              "향후 과제: 방법마다 강한 task가 달랐다(W는 T2 · T3 · T10, P와 10만 step은 서랍·문을 여는 task). 그래서 스킬별 전문가를 라우터가 고르는 "
              "MoE 행동 헤드를 한 가중치 안에 두는 것. 오른쪽 그림은 AtomicVLA의 구조로, 스킬 라우터가 스킬 전문가 하나를 고르고 공유 전문가와 합친다. "
              "이것은 이번 과제의 범위 밖이다.")
# 가로 행 세 줄: 결론 · 한계 · 향후 과제 (형근 12/15). 각 행 = 왼쪽 이름 칸 + 내용.
LBL = 150
CX = L + 24 + LBL
CWID = CW - 48 - LBL
# 본문은 줄 목록 (한 칸에 두 줄까지, 한 줄 약 14자)
concl = [("실패의 중심은 파지 순간", [f"파지가 실패의 {100 * st['grasp'] / tot_fail:.0f}%", "첫 닫기의 38%가 빗나감"]),
         ("데모 쪽 네 시도는 기각", ["어느 조건도", "Baseline을 넘지 못함"]),
         ("학습 개입은 Baseline 초과",
          ([f"W {W_RES['total']} · P {P_RES['total']}", f"10만 step {k_total}"] if done
           else [f"10만 {SC['K']} · W {SC['W']} · P {SC['P']}", f"같은 에피소드 {N_INT}회 중간값"] if interim
           else [f"10만 step {KH['runs'][0]} / 500", "W · P는 평가 중"])),
         ("최종 모델은 사전 규칙으로",
          (["22:00 중간값 규칙으로", f"= {FIN_NAME}"] if interim else ["같은 에피소드에서", "성공이 가장 많은 쪽"]))]
if done:  # 최종 판 (12/15 20:20)
    concl[2] = ("학습 개입은 Baseline 초과",
                [f"A: {B['mean']:.1f} → W {W_RES['total']} · P {P_RES['total']}", f"B: {K_BASE} → 10만 step {k_total}"])
    concl[3] = ((f"최종 모델 = {FIN_TAG}", ["실패 분석에서 나온 방법", f"결과를 본 뒤 결정 (10만 {k_total})"]) if FINAL == "W"
                else (f"최종 모델 = {FIN_TAG}", [f"{FIN['total']} / 500", "같은 공개 seed 500회"]))
if conc:  # results_final.json 이 결론 문장을 주면 본문만 바꾼다 (문자열 또는 줄 목록)
    for i, c in enumerate(conc[:len(concl)]):
        concl[i] = (concl[i][0], c if isinstance(c, list) else [c])
lims = [("평가 1회 · 학습 seed 하나", ["재평가하면 task마다", "최대 5회 차이"]),
        ("FP32는 공식 평가 아님", ["변경 로더로 잰 값", "10만 step은 다른 머신 값"]),
        ("학습량과 방법이 섞임", ["W · P도 10만 step", "같은 머신 비교가 남음"]),
        ("범위 밖", ["배치·조작 실패는", "다루지 않음"])]
if done:  # 최종 판: 평가 환경별 Baseline 차이를 한계에 넣는다 (형근 12/15 20:20)
    lims = [("평가 1회 · 표준편차 없음", ["W · P · 10만 step 모두 1회", f"Baseline SD {B['sd']:.1f}이 참고 폭"]),
            ("환경마다 Baseline이 다름", [f"A {B['mean']:.1f} (3회) · B {K_BASE} (1회)", "데모 수집 · 학습 · 기기가 다름"]),
            (f"{k_total}와 {W_RES['total']}은 직접 비교 불가", ["같은 가중치를 두 환경에서", "잰 것이 아님"]),
            ("FP32는 공식 평가 아님", ["변경 로더로 잰 값", "그 환경의 Baseline 기록 없음"])]


def band_row(y, h, label, fill, items=None, line=None):
    rect(s, L, y, CW, h, fill, line=line, name=f"{label} 행")
    T(s, L + 24, y, LBL, h, label, size=26, bold=True, color=ACC, anchor=MSO_ANCHOR.MIDDLE, name=f"{label} 이름")
    if items:
        gapx = 24
        cw_ = (CWID - gapx * (len(items) - 1)) / len(items)
        for k, (hd, body) in enumerate(items):
            T(s, CX + k * (cw_ + gapx), y + 20, cw_, h - 40, [[(hd, {"bold": True})]] + [[(b, {"color": INK2})] for b in body],
              size=24, gap=2, name=f"{label} {k + 1}")  # 위 맞춤: 칸마다 제목 높이가 같게


RH = 150
band_row(TOP, RH, "결론", ACC_T, concl)
band_row(TOP + RH + 14, RH, "한계", BAND, lims)
# 향후 과제: 숫자 없이 쓴다 (task별 차이는 평가가 끝난 뒤 같은 seed 비교로 확인할 경향).
# results_final.json 의 "future_work" (문장 목록) 로 본문 줄을 바꿀 수 있다.
fw = RES.get("future_work") or [
    ("방법마다 강한 task가 다르다: W는 T2 · T3 · T10, P · 10만 step은 서랍·문을 여는 T4 · T5 · T7 · T9" if (done and FINAL == "W")
     else "W · P의 효과가 task마다 갈리는 경향 (평가 완료 뒤 같은 seed 비교로 확인)"),
    "→ 실패 유형별 전문가를 한 가중치 안에서 라우터가 고른다",
    "이번 과제의 범위 밖이다"]
FY = TOP + 2 * (RH + 14)
FH = 670 - 2 * (RH + 14)
band_row(FY, FH, "향후 과제", CARD, line=LINE)
FIG_H = FH - 40
FIG_W = FIG_H * 596 / 422
pic = s.shapes.add_picture(str(ASSETS / "moe_atomicvla_fig2b.png"), E(L + CW - 24 - FIG_W), E(FY + 20), height=E(FIG_H))
pic.name = "AtomicVLA Fig. 2(b) (CC BY 4.0)"
T(s, CX, FY, CWID - FIG_W - 40, FH,
  [[("스킬별 전문가를 라우터가 고르는 MoE 행동 헤드", {"bold": True, "size": 26})]] + [[(t, {"color": INK2})] for t in fw]
  + [[("그림: 스킬 라우터가 스킬 전문가 하나를 고르고, 공유 전문가(Share)와 합쳐 행동을 만든다", {"color": INK2})],
     [("Zhang et al., AtomicVLA (CVPR 2026, arXiv:2603.07648) Fig. 2(b) · CC BY 4.0 · (b) 부분만 잘라 실음",
       {"color": MUTED, "size": 20})]],
  size=24, anchor=MSO_ANCHOR.MIDDLE, gap=8, name="향후 과제")

# ---------------------------------------------------------------- 마무리
ORDER = {sl.slide_id: k for k, sl in enumerate(prs.slides, start=1)}
total = len(ORDER)
CUR["sec"] = None
for k, (num, nm, desc) in enumerate(SECTIONS):  # 목차 장
    pages = sorted(ORDER[sid] for sid, sec in SEC_OF.items() if sec == k)
    y = TOP + 16 + k * 128
    rect(TOC, L, y, CW, 1, LINE)
    T(TOC, L, y + 20, 130, 88, num, size=52, color=ACC, font=MONO, anchor=MSO_ANCHOR.MIDDLE)
    T(TOC, L + 150, y + 20, 600, 88, nm, size=44, bold=True, font=SERIF, anchor=MSO_ANCHOR.MIDDLE)
    T(TOC, L + 780, y + 20, 640, 88, desc, size=26, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
    T(TOC, R - 240, y + 20, 240, 88, f"{pages[0]:02d}" + (f" – {pages[-1]:02d}" if len(pages) > 1 else ""), size=24,
      color=FAINT, font=MONO, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
rect(TOC, L, TOP + 16 + len(SECTIONS) * 128, CW, 1, LINE)
for k, sl in DIVIDERS.items():  # 섹션 구분 장의 '이 섹션의 장'
    titles = SEC_TITLES.get(k, [])
    step = 96 if len(titles) <= 4 else 88
    y0 = max(300, 525 - (52 + step * len(titles)) // 2)  # 장 수가 적으면 왼쪽 제목 높이에 맞춰 가운데로
    T(sl, 1080, y0, 616, 40, "이 섹션의 장", size=24, color=MUTED, bold=True)
    y = y0 + 52
    for t in titles:
        rect(sl, 1080, y, 616, 1, LINE)
        T(sl, 1080, y + 12, 616, 76, t.replace(" — ", ": ", 1) if len(titles) > 3 else t, size=24, color=INK2)
        y += step
for sl in NUMBERED:  # 쪽 번호 (표지·구분 장 제외, 템플릿과 같은 "NN / TT")
    T(sl, 1608, 988, 200, 36, f"{ORDER[sl.slide_id]:02d} / {total:02d}", size=24, color=FAINT, font=MONO, align=PP_ALIGN.RIGHT,
      name="쪽 번호", wrap=False)
autoplay_loop()
bad = [(ORDER[sl.slide_id], nm, nh, h, mw, w) for sl, nm, nh, h, mw, w in CHECKS if nh > h + 1 or mw > w + 1]
for pg, nm, nh, h, mw, w in sorted(bad, key=lambda r: r[0]):
    print(f"  넘침 {pg:02d}장 [{nm}] 높이 {nh:.0f}/{h:.0f} 폭 {mw:.0f}/{w:.0f}")
print(f"글상자 {len(CHECKS)}개 중 넘침 {len(bad)}개")

prs.core_properties.title = "12조 RB-Y1 SmolVLA 성공률 향상 연구"
prs.core_properties.author = "12조"
OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("saved", OUT, f"{OUT.stat().st_size / 1e6:.1f}MB", total, "장")
