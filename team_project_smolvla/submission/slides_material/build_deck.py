"""12조 10분 발표 PPT 생성기 (python-pptx).

    python build_deck.py [출력.pptx]

숫자는 numbers.json 에서, W·P dell05 공식 1회차 결과는 results_final.json (있으면) 에서 읽는다.
results_final.json 이 없으면 W·P 자리는 "평가 중" 으로 남는다. 결과가 나오면 파일만 채우고 다시 돌린다.
"""
import json
import subprocess
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
TP = HERE.parents[1]
ASSETS = TP / "reports" / "assets"
N = json.load(open(HERE / "numbers.json", encoding="utf-8"))
RES_P = HERE / "results_final.json"
RES = json.load(open(RES_P, encoding="utf-8")) if RES_P.exists() else {}
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else TP / "submission" / "12조_3_발표.pptx"

FONT = "맑은 고딕"
INK = RGBColor(0x23, 0x2B, 0x33)      # 본문 잉크 (짙은 회청)
MUTED = RGBColor(0x5F, 0x6B, 0x76)
LINE = RGBColor(0xD5, 0xDA, 0xDF)
TINT = RGBColor(0xF1, 0xF4, 0xF6)
DARK = RGBColor(0x1E, 0x27, 0x30)     # 어두운 장 배경
WOOD = RGBColor(0xC9, 0x7A, 0x2E)     # 시뮬레이션 탁자 색 = 강조
WOOD_T = RGBColor(0xFB, 0xEF, 0xE2)
TEAL = RGBColor(0x1F, 0x7A, 0x6A)     # 우리 개선 조건
TEAL_T = RGBColor(0xE3, 0xF2, 0xEE)
GRAY = RGBColor(0x9A, 0xA3, 0xAB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW = 13.333


def txt(slide, x, y, w, h, text, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
        anchor=MSO_ANCHOR.TOP, name=None):
    """text 는 문자열 또는 문단 리스트. 문단은 문자열 또는 [(글, {옵션})] 런 리스트."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = text if isinstance(text, list) else [text]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        runs = p if isinstance(p, list) else [(p, {})]
        for r_text, o in runs:
            r = para.add_run()
            r.text = r_text
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = o.get("color", color)
        if isinstance(p, list) and p and p[0][1].get("space"):
            para.space_before = Pt(p[0][1]["space"])
    return tb


def box(slide, x, y, w, h, fill, line=None, rounded=True, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def title(slide, t, sub=None, dark=False):
    txt(slide, 0.6, 0.45, 12.1, 0.8, t, size=30, bold=True, color=WHITE if dark else INK, name="제목")
    if sub:
        txt(slide, 0.6, 1.2, 12.1, 0.5, sub, size=16, color=RGBColor(0xC8, 0xD0, 0xD7) if dark else MUTED,
            name="부제")


def footer(slide, n=None, dark=False):
    """쪽 번호는 실제 장 순서로 매긴다 (n 은 예전 호출 호환용, 쓰지 않음)."""
    txt(slide, 0.6, 7.0, 8, 0.3, "12조 · RB-Y1 SmolVLA 성공률 향상 연구", size=10,
        color=RGBColor(0x8C, 0x97, 0xA1) if dark else GRAY)
    txt(slide, 11.9, 7.0, 0.85, 0.3, str(len(prs.slides)), size=10, align=PP_ALIGN.RIGHT,
        color=RGBColor(0x8C, 0x97, 0xA1) if dark else GRAY)


def new_slide(dark=False):
    s = prs.slides.add_slide(BLANK)
    if dark:
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = DARK
    return s


def stat(slide, x, y, w, big, label, color=INK, big_size=40, name=None):
    txt(slide, x, y, w, 0.75, big, size=big_size, bold=True, color=color, name=name)
    txt(slide, x, y + 0.8, w, 0.7, label, size=13, color=MUTED)


def style_chart(ch, legend=False, size=12):
    ch.font.name = FONT
    ch.font.size = Pt(size)
    ch.font.color.rgb = MUTED
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
        ch.legend.font.name = FONT
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    ca = ch.category_axis
    ca.format.line.color.rgb = LINE
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = INK


def color_points(series, colors):
    for i, c in enumerate(colors):
        pt = series.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c


def labels(series, fmt='0', size=12, color=INK, pos=XL_LABEL_POSITION.OUTSIDE_END):
    dl = series.data_labels
    dl.show_value = True
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = pos
    dl.font.size = Pt(size)
    dl.font.name = FONT
    dl.font.color.rgb = color
    dl.font.bold = True


def poster(mp4, at_sec=None):
    """영상의 한 프레임을 포스터로 뽑는다 (scratch 가 아니라 slides_material/posters)."""
    out = HERE / "posters" / (Path(mp4).stem + ".jpg")
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                             "-of", "csv=p=0", str(mp4)]).decode().strip())
        t = at_sec if at_sec is not None else dur * 0.45
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(mp4),
                        "-frames:v", "1", "-q:v", "3", str(out)], check=True)
    return out


def movie(slide, mp4, x, y, w, name):
    from PIL import Image
    pst = poster(mp4)
    iw, ih = Image.open(pst).size
    h = w * ih / iw
    m = slide.shapes.add_movie(str(mp4), Inches(x), Inches(y), Inches(w), Inches(h),
                               poster_frame_image=str(pst), mime_type="video/mp4")
    m.name = name
    return h


C = N["conditions"]
B = C["baseline"]
TASKS = [f"T{i}" for i in range(1, 11)]
W_RES, P_RES = RES.get("W"), RES.get("P")
FINAL = RES.get("final")  # "W" 또는 "P"
PENDING = "dell05 공식 평가 중 (12/15 저녁 끝 예정)"

# ---------------------------------------------------------------- 1 제목
s = new_slide(dark=True)
txt(s, 0.8, 1.5, 11.5, 0.5, "로보틱스 시뮬레이션 · 팀 프로젝트", size=16, color=RGBColor(0xC8, 0xD0, 0xD7))
txt(s, 0.8, 2.0, 11.5, 1.6, ["RB-Y1 SmolVLA 성공률 향상 연구",
                             [("물체를 잡는 순간에서 실패한다 — 어디서, 왜, 무엇이 고쳤나", {"size": 20, "bold": False,
                                                                       "color": RGBColor(0xE6, 0xC2, 0x9A)})]],
    size=40, bold=True, color=WHITE, name="발표 제목")
roles = [("김경한", "학습량 확장(2.5만 → 10만 step) · 재계획과 팔 자세 입력 진단 · 팔 자세 잡음 실험"),
         ("박형근", "팀 리드 · 실패 단계 진단 · 시범 개입 실험 4개 · 학습 개입(W·P) · 평가 환경(Spark·dell05)"),
         ("오준성", "학습 정밀도(FP32) 실험 · 전체 평가와 실패 원인 집계")]
for i, (nm, rl) in enumerate(roles):
    y = 4.35 + i * 0.62
    txt(s, 0.8, y, 1.4, 0.5, nm, size=18, bold=True, color=WHITE)
    txt(s, 2.2, y + 0.03, 10.3, 0.5, rl, size=15, color=RGBColor(0xC8, 0xD0, 0xD7))
txt(s, 0.8, 6.45, 11, 0.4, "12조 · 2026-12-17 최종 발표 · 역할은 초안 (형근 확인)", size=12,
    color=RGBColor(0x8C, 0x97, 0xA1))

# ---------------------------------------------------------------- 2 과제와 기준 성능
s = new_slide()
title(s, "기준 모델은 500회 중 281회 성공한다",
      "smolvla_base 에서 시범 500개(task당 50)로 2.5만 step 학습 · 공개 seed 100000~100049 · task당 50회")
cd = CategoryChartData()
cd.categories = TASKS
cd.add_series("기준 3회 평균", [B["per_task_mean"][t] for t in TASKS])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.95), Inches(8.3), Inches(4.8), cd)
gf.name = "기준 task별 차트"
ch = gf.chart
style_chart(ch)
ch.value_axis.maximum_scale = 50
ch.value_axis.minimum_scale = 0
ch.value_axis.major_unit = 10
ser = ch.plots[0].series[0]
ch.plots[0].gap_width = 70
color_points(ser, [WOOD if B["per_task_mean"][t] < 20 else GRAY for t in TASKS])
labels(ser, fmt="0.0")
box(s, 9.3, 1.95, 3.45, 4.8, TINT, name="기준 요약 카드")
stat(s, 9.6, 2.2, 3.0, "281.3 ± 5.0", "10 task 합계 / 500회\n공식 평가 3회 평균 ± 표준편차", big_size=32)
stat(s, 9.6, 3.75, 3.0, "T3 · T10 · T7", "가장 낮은 task (10~14회)\n작은 물체 집기·서랍과 그릇", color=WOOD, big_size=26)
txt(s, 9.6, 5.3, 2.95, 1.3, "같은 모델을 다시 평가해도 task마다 최대 5회 달라진다 → 모든 비교를 3회 평균으로 했다",
    size=13, color=INK)
footer(s, 2)

# ---------------------------------------------------------------- 3 진단 1
s = new_slide()
title(s, "실패는 대부분 물체를 잡는 순간에 있다",
      "기준 모델 실패 218.7회(3회 평균)를 단계로 나눔 · failure_analysis.py")
st = N["failure_stages_mean_of_3"]["baseline"]
stage_names = [("approach", "접근"), ("grasp", "파지"), ("transport", "운반"),
               ("place_manipulate", "배치·조작"), ("timeout", "시간 초과")]
cd = CategoryChartData()
cd.categories = [k for _, k in stage_names]
cd.add_series("실패 수", [st[k] for k, _ in stage_names])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.95), Inches(5.6), Inches(3.6), cd)
gf.name = "실패 단계 차트"
ch = gf.chart
style_chart(ch)
ch.category_axis.reverse_order = True
ch.value_axis.visible = False
ch.value_axis.has_major_gridlines = False
ch.plots[0].gap_width = 50
ser = ch.plots[0].series[0]
color_points(ser, [GRAY, WOOD, GRAY, WOOD, GRAY])
labels(ser, fmt="0.0")
txt(s, 0.6, 5.75, 5.6, 1.1, [[("파지 103 + 배치·조작 76 = 실패의 82%. ", {"bold": True}),
                              ("배치·조작 실패는 서랍·문을 끝까지 밀거나 당기지 못한 것이다.", {})]], size=14)
pic = s.shapes.add_picture(str(ASSETS / "diag_baseline_B_grasp_offset.png"), Inches(6.55), Inches(1.95),
                           width=Inches(6.2))
pic.name = "닫기 순간 손끝 위치 그림"
txt(s, 6.55, 1.95 + pic.height / 914400 + 0.1, 6.2, 0.9,
    [[("닫기 명령 순간 손끝(점)과 물체 중심(+). ", {"bold": True}),
      ("작은 물체는 2cm 안이어야 잡히는데, 놓친 시도(회색)는 4~5cm 어긋나 있다.", {})]], size=13)
footer(s, 3)

# ---------------------------------------------------------------- 3a·3b 실패 장면 영상 (기준 모델)
def failure_gallery(head, sub, clips, note):
    s = new_slide()
    title(s, head, sub)
    W = 3.95
    for i, (mp4, task, stage, fact) in enumerate(clips):
        x = 0.6 + i * (W + 0.15)
        h = movie(s, ASSETS / mp4, x, 1.95, W, f"기준 {task} {stage} 실패 영상")
        txt(s, x, 1.95 + h + 0.1, W, 0.4, [[(task, {"bold": True}), ("  ·  " + stage, {"color": WOOD, "bold": True})]],
            size=14)
        txt(s, x, 1.95 + h + 0.5, W, 0.8, fact, size=13, color=MUTED)
    box(s, 0.6, 5.55, 12.15, 1.15, WOOD_T, name="장면 요약")
    txt(s, 0.9, 5.65, 11.6, 0.95, note, size=15, anchor=MSO_ANCHOR.MIDDLE)
    footer(s)


tot_fail = sum(st.values())
failure_gallery(
    "파지 실패: 손이 물체를 밀기만 하고 들지 못한다",
    f"기준 모델 실제 실패 영상 (공개 seed, 클릭하면 재생) · 파지 실패 {st['grasp']:.0f}회 = 실패의 {100 * st['grasp'] / tot_fail:.0f}%",
    [("T1_failure_seed100001.mp4", "T1 그릇을 접시에", "파지", "그릇을 6cm 밀었지만 1.6cm밖에 들리지 않음 · seed 100001"),
     ("T10_failure_seed100000.mp4", "T10 캔 두 개를 바구니에", "파지", "토마토 소스를 7cm 밀고 0.9cm만 들림 · seed 100000"),
     ("T9_failure_seed100001.mp4", "T9 그릇을 아래 서랍에", "파지", "그릇을 4cm 밀고 1.4cm만 들림 · seed 100001")],
    [[("세 장면 모두 손이 물체 옆에서 닫혀 물체를 민다. ", {"bold": True}),
      ("닫힌 뒤에도 다시 잡지 않고 다음 동작(운반·놓기)으로 넘어간다 → 다음 장의 숫자로 확인", {})]])
failure_gallery(
    "운반·조작 실패: 들거나 열기는 하지만 끝까지 못 간다",
    f"기준 모델 실제 실패 영상 (공개 seed) · 운반 {st['transport']:.0f}회 · 배치·조작 {st['place_manipulate']:.0f}회",
    [("T8_failure_seed100002.mp4", "T8 그릇 쌓기", "운반", "가운데 그릇을 들었지만 목표에서 28.7cm 떨어진 곳에 놓음 · seed 100002"),
     ("T4_failure_seed100000.mp4", "T4 위 서랍 열기", "조작", "서랍을 11.3cm 열고 멈춤 (성공 기준 11.5cm) · seed 100000"),
     ("T6_failure_seed100000.mp4", "T6 스토브 켜기", "조작", "손잡이를 0.04 rad만 돌림 (성공 기준 0.35 rad) · seed 100000")],
    [[("조작 실패는 방향은 맞지만 마지막 몇 cm·각도가 모자라다. ", {"bold": True}),
      ("이 발표는 실패가 가장 많은 파지 단계에 집중한다", {})]])

# ---------------------------------------------------------------- 4 진단 2
s = new_slide()
title(s, "놓쳐도 다시 잡지 않고 그대로 진행한다",
      "기준 평가 3회의 첫 닫기 1,189건을 전부 셈 · 아래는 T3 seed 100000 실패 영상(기준 모델)")
h = movie(s, ASSETS / "T3_failure_seed100000.mp4", 0.6, 1.95, 7.4, "기준 T3 실패 영상")
txt(s, 0.6, 1.95 + h + 0.1, 7.4, 0.5, "케첩을 놓친 뒤 빈손으로 바구니까지 운반하고 놓는 동작을 끝까지 한다",
    size=13, color=MUTED)
for i, (big, lab, col) in enumerate([("38%", "첫 닫기에서 물체를 놓침\n(447 / 1,189)", WOOD),
                                     ("21%", "놓친 뒤 물체 5cm 안으로\n손이 돌아옴", INK),
                                     ("3%", "놓친 뒤 결국 성공\n(13 / 447)", WOOD)]):
    y = 1.95 + i * 1.6
    box(s, 8.45, y, 4.3, 1.4, TINT, name=f"수치 카드 {i + 1}")
    txt(s, 8.75, y + 0.18, 1.6, 1.0, big, size=36, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, 10.35, y + 0.2, 2.3, 1.0, lab, size=13, anchor=MSO_ANCHOR.MIDDLE)
footer(s, 4)

# ---------------------------------------------------------------- 5 진단 3
s = new_slide()
title(s, "정책은 영상보다 팔 자세를 따라 손을 뻗는다",
      "같은 장면에서 물체만 옮겨 보고, 재계획 순간의 예측이 무엇을 따르는지 쟀다")
cards = [("물체가 1cm 옮겨질 때", "손끝은 0.0~0.5cm만 따라간다", "1이면 완전히 따라감 · 박형근 측정 (T1·T2·T9·T10)", WOOD),
         ("재계획 순간의 예측이 따르는 정도", "영상 0.07~0.32 · 팔 자세 0.67~0.96",
          "팔이 출발한 뒤 · 김경한 측정 (8개 시점)", WOOD),
         ("영상에 물체 위치 정보는 있다", "영상 토큰 9개로 위치를 0.7~0.8cm 오차로 맞힘",
          "선형 회귀 · 김경한 측정 · 정보가 없는 게 아니라 정책이 쓰지 않는다", TEAL)]
for i, (head, big, foot, col) in enumerate(cards):
    x = 0.6 + i * 4.12
    box(s, x, 1.95, 3.9, 3.0, TINT, name=f"진단 카드 {i + 1}")
    txt(s, x + 0.3, 2.2, 3.3, 0.5, head, size=14, color=MUTED)
    txt(s, x + 0.3, 2.75, 3.3, 1.3, big, size=22, bold=True, color=col)
    txt(s, x + 0.3, 4.1, 3.3, 0.8, foot, size=12, color=MUTED)
box(s, 0.6, 5.25, 12.15, 1.45, WOOD_T, name="진단 결론")
txt(s, 0.9, 5.4, 11.6, 1.2,
    [[("이유 (추정): ", {"bold": True, "color": WOOD}),
      ("시범에서는 팔이 움직이기 시작하면 손 위치와 물체 위치의 상관이 1.00이다. 팔 자세만 봐도 목표가 보이므로 "
       "정책은 이 쉬운 단서를 배웠다. 첫 예측이 어긋나면 팔 자세가 틀린 목표를 가리키고, 재계획은 그것을 믿는다.", {})]],
    size=15, anchor=MSO_ANCHOR.MIDDLE)
footer(s, 5)

# ---------------------------------------------------------------- 6 실험 방법
s = new_slide()
title(s, "가설마다 한 요인만 바꾸고, 판정 규칙을 결과 전에 고정했다",
      "고정: smolvla_base 시작 · 시범 ≤ 500개(task당 ≤ 100, seed 0~9999) · 학습 seed 1000 · VRAM 16GB 이하 · 공식 평가 스크립트")
rows = [("겨냥한 원인", "조건", "바꾼 것 하나", "담당"),
        ("놓친 뒤 복구가 없다", "G 다시 잡기 시범", "시범의 40%를 일부러 비켜 닫고 다시 잡게 녹화", "박형근"),
        ("놓친 걸 확인하지 않는다", "N 확인 구간", "닫은 뒤 들어 올려 확인하는 구간을 시범에 넣음", "박형근"),
        ("잡는 위치가 어긋난다", "R 잔차 RL · R′ 보정 궤적", "잡기 직전 손 위치를 RL 또는 참값으로 보정", "박형근"),
        ("학습이 덜 됐다", "학습량 10만 step", "2.5만 → 10만 step (감소 구간도 맞춤)", "김경한"),
        ("가중치 갱신이 반올림된다", "FP32", "학습 파라미터·옵티마이저 상태 BF16 → FP32", "오준성"),
        ("잡는 순간 학습이 약하다", "W 잡는 순간 가중", "닫기 전후 표본의 손실 ×3 (10만 step)", "박형근"),
        ("영상을 쓰지 않는다", "P 잡을 자세 미리 맞히기", "다음 닫기 때 팔 자세를 맞히는 보조 과제 (10만 step)", "박형근")]
tbl = s.shapes.add_table(len(rows), 4, Inches(0.6), Inches(2.0), Inches(12.15), Inches(4.6)).table
for j, wdt in enumerate([3.0, 3.0, 4.75, 1.4]):
    tbl.columns[j].width = Inches(wdt)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        cell = tbl.cell(i, j)
        cell.text = v
        p = cell.text_frame.paragraphs[0]
        p.runs[0].font.name = FONT
        p.runs[0].font.size = Pt(13 if i else 13)
        p.runs[0].font.bold = (i == 0) or (j == 1)
        p.runs[0].font.color.rgb = WHITE if i == 0 else (TEAL if (j == 1 and i >= 6) else INK)
        cell.fill.solid()
        cell.fill.fore_color.rgb = DARK if i == 0 else (TINT if i % 2 else WHITE)
        cell.margin_left = cell.margin_right = Inches(0.12)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
txt(s, 0.6, 6.65, 12.1, 0.35, "판정: 기준 3회 평균 ± 표준편차와 비교. 예측·지지/기각 조건은 docs/prereg.md 에 결과 전에 적음.",
    size=12, color=MUTED)
footer(s, 6)

# ---------------------------------------------------------------- 7 시범 개입 결과
s = new_slide()
title(s, "시범을 바꾼 네 시도는 모두 기각됐다", "10 task 합계 / 500회 · 공식 평가 3회 평균 ± 표준편차 · 모두 2.5만 step")
names = ["기준", "R′ 보정 궤적", "N 확인 구간", "G 다시 잡기"]
vals = [B["mean"], C["R_scripted"]["mean"], C["N_check"]["mean"], C["G_regrasp_check"]["mean"]]
sds = [B["sd"], C["R_scripted"]["sd"], C["N_check"]["sd"], C["G_regrasp_check"]["sd"]]
cd = CategoryChartData()
cd.categories = names
cd.add_series("합계", vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.95), Inches(7.0), Inches(4.75), cd)
gf.name = "시범 개입 합계 차트"
ch = gf.chart
style_chart(ch)
ch.value_axis.minimum_scale = 0
ch.value_axis.maximum_scale = 350
ch.plots[0].gap_width = 80
ser = ch.plots[0].series[0]
color_points(ser, [GRAY, WOOD, WOOD, WOOD])
labels(ser, fmt="0.0")
verdicts = [("R 잔차 RL", "구현 단계 기각", "T3 들어 올림 8% → 2~8%. 스크립트 보정(29%)보다 못함"),
            ("R′ 보정 궤적", f"기각 · {vals[1]:.1f} ± {sds[1]:.1f}", "T2·T10이 떨어짐. 보정 궤적이 시범 분포와 어긋남"),
            ("N 확인 구간", f"기각 · {vals[2]:.1f} ± {sds[2]:.1f}", "놓친 뒤 행동이 기준과 같다"),
            ("G 다시 잡기", f"기각 · {vals[3]:.1f} ± {sds[3]:.1f}", "다시 잡기는 배웠지만 첫 닫기가 더 빗나감")]
for i, (nm, vd, why) in enumerate(verdicts):
    y = 1.95 + i * 1.2
    txt(s, 7.95, y, 4.8, 0.4, [[(nm + "  ", {"bold": True}), (vd, {"color": WOOD, "bold": True})]], size=15)
    txt(s, 7.95, y + 0.42, 4.8, 0.7, why, size=13, color=MUTED)
footer(s, 7)

# ---------------------------------------------------------------- 8 왜 시범으로는 안 됐나
s = new_slide()
title(s, "시범을 바꿔도 정책이 영상을 쓰지 않으면 소용없다",
      "G(다시 잡기 시범)의 놓친 뒤 행동 · 기준 대비 (첫 닫기 기준, 3회 평균)")
cd = CategoryChartData()
cd.categories = ["놓친 뒤 다시 닫음", "첫 닫기에서 놓침"]
cd.add_series("기준", [37, 38])
cd.add_series("G 다시 잡기", [82, 64])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.95), Inches(6.6), Inches(3.4), cd)
gf.name = "G 행동 변화 차트"
ch = gf.chart
style_chart(ch, legend=True)
ch.category_axis.reverse_order = True
ch.value_axis.visible = False
ch.value_axis.has_major_gridlines = False
ch.value_axis.maximum_scale = 100
ch.plots[0].gap_width = 60
ch.plots[0].overlap = -10
for sr, col in zip(ch.plots[0].series, [GRAY, WOOD]):
    sr.format.fill.solid()
    sr.format.fill.fore_color.rgb = col
    labels(sr, fmt='0"%"')
txt(s, 0.6, 5.5, 6.6, 1.2, [[("다시 잡기는 배웠다(37 → 82%). ", {"bold": True}),
                             ("그러나 첫 닫기가 더 많이 빗나갔다(38 → 64%). 합계는 281 → 193.", {})]], size=15)
box(s, 7.6, 1.95, 5.15, 4.75, TINT, name="해석 카드")
txt(s, 7.9, 2.2, 4.6, 4.3,
    [[("왜 (추정)", {"bold": True, "size": 18})],
     [("G 시범의 40%는 일부러 비켜 닫는다. 정책은 접근 중에 영상보다 팔 자세를 따르므로, "
       "이번 접근이 '비켜 닫는 시범'인지 '제대로 닫는 시범'인지 구별할 단서가 없다.", {"space": 10})],
     [("그래서 두 동작의 평균 쪽, 비켜 닫는 쪽으로 갔다.", {"space": 10})],
     [("→ 데이터가 아니라 학습 쪽에서, 정책이 영상을 쓰게 만들어야 한다.", {"bold": True, "color": TEAL,
                                                                  "space": 14})]], size=15)
footer(s, 8)

# ---------------------------------------------------------------- 9 학습 쪽 개입
s = new_slide()
title(s, "학습 쪽 개입: 더 오래, 더 정밀하게, 잡는 순간에 집중",
      "시범 500개는 기준과 같다 · 학습 방식만 바꿈")
methods = [("학습량 10만 step", "김경한", "2.5만 → 5만 → 10만 step. 학습률 감소 구간도 전체 step에 맞춤.", "25k 303 → 50k 339 → 100k 402 (경한 PC)"),
           ("FP32 정밀도", "오준성", "학습 파라미터 99.9M과 AdamW 상태를 FP32로. 작은 갱신이 BF16 반올림으로 사라지는 것을 막음.", "2.5만 step 321 / 500 (준성 PC)"),
           ("W 잡는 순간 가중", "박형근", "앞으로 50 step 안에 그리퍼가 닫히거나 닫힌 지 10 step 안인 표본(21.8%)의 손실 ×3.", "10만 step · 결과 10장"),
           ("P 잡을 자세 미리 맞히기", "박형근", "행동 전문가 출력에서 '다음 닫기 때 팔 관절 − 지금 팔 관절'을 맞히는 작은 머리(18만 파라미터), 손실 ×0.1. 물체 위치가 무작위라 팔 자세만으로는 답이 없다 → 영상을 쓰게 함. 평가 때는 머리를 버린다.", "10만 step · 결과 10장")]
for i, (nm, who, how, res) in enumerate(methods):
    x = 0.6 + (i % 2) * 6.15
    y = 1.95 + (i // 2) * 2.45
    ours = i >= 2
    box(s, x, y, 6.0, 2.3, TEAL_T if ours else TINT, name=f"방법 카드 {i + 1}")
    txt(s, x + 0.3, y + 0.2, 5.4, 0.45, [[(nm, {"bold": True, "color": TEAL if ours else INK}),
                                         ("   " + who, {"size": 13, "color": MUTED})]], size=18)
    txt(s, x + 0.3, y + 0.7, 5.4, 1.1, how, size=13 if i == 3 else 14)
    txt(s, x + 0.3, y + 1.85, 5.4, 0.35, res, size=13, bold=True, color=WOOD)
footer(s, 9)


# ---------------------------------------------------------------- 10 결과 종합
def total(r):
    return None if not r else r["total"]


s = new_slide()
title(s, "결과: 학습 쪽 개입이 모두 기준을 넘었다" if W_RES else "결과: 학습 쪽 개입은 기준을 넘는다 (W·P 평가 중)",
      "10 task 합계 / 500회 · 기준은 3회 평균, 나머지는 1회 · 머신이 다른 값은 괄호로 표시")
cats = ["기준 25k", "FP32 25k\n(준성 PC)", "10만 step\n(경한 PC)", "W 10만", "P 10만"]
vals = [B["mean"], C["Junsung_FP32_25k"]["runs"][0], C["Kyunghan_100k"]["runs"][0], total(W_RES), total(P_RES)]
cd = CategoryChartData()
cd.categories = cats
cd.add_series("합계", [v if v is not None else 0 for v in vals])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.95), Inches(8.2), Inches(4.75), cd)
gf.name = "결과 합계 차트"
ch = gf.chart
style_chart(ch)
ch.value_axis.minimum_scale = 0
ch.value_axis.maximum_scale = 500
ch.value_axis.major_unit = 100
ch.plots[0].gap_width = 70
ser = ch.plots[0].series[0]
color_points(ser, [GRAY, GRAY, GRAY, TEAL, TEAL])
labels(ser, fmt="0")
if W_RES is None:
    for k in (3, 4):
        x = 0.6 + 8.2 * (0.16 + 0.168 * k)
        box(s, x - 0.55, 4.2, 1.55, 1.0, WOOD_T, line=WOOD, name=f"평가 중 표시 {k}")
        txt(s, x - 0.5, 4.25, 1.45, 0.9, "평가 중\n저녁 결과", size=12, bold=True, color=WOOD,
            align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
box(s, 9.15, 1.95, 3.6, 4.75, TINT, name="결과 요약 카드")
if W_RES:
    fin = W_RES if FINAL == "W" else P_RES
    stat(s, 9.45, 2.2, 3.1, f"{fin['total']} / 500", f"최종 모델 {FINAL} (dell05 공식 1회차)", color=TEAL, big_size=34)
    txt(s, 9.45, 3.75, 3.05, 2.8, RES.get("summary_lines", []), size=13)
else:
    txt(s, 9.45, 2.2, 3.05, 4.3,
        [[("중간값 (Spark, task당 8~27회)", {"bold": True})],
         [("W 83% · P 82%", {"size": 22, "bold": True, "color": TEAL, "space": 6})],
         [("같은 seed의 기준 64%", {"space": 4})],
         [("최종 모델 규칙 (결과 전 고정): W·P 중 dell05 1회차 합계가 높은 쪽", {"space": 16, "color": MUTED,
                                                                         "size": 12})]], size=14)
footer(s, 10)

# ---------------------------------------------------------------- 11 task별 · 실패 단계
s = new_slide()
title(s, "어디가 나아졌나: task별 성공과 실패 단계", "task별 성공 수 / 50 · 기준 3회 평균 대비")
series = [("기준 25k", [B["per_task_mean"][t] for t in TASKS], GRAY),
          ("FP32 25k (준성 PC)", [C["Junsung_FP32_25k"]["per_task"][t] for t in TASKS], RGBColor(0xC8, 0xCE, 0xD3))]
if W_RES:
    fin = W_RES if FINAL == "W" else P_RES
    series.append((f"최종 {FINAL} 10만", [fin["per_task"][t] for t in TASKS], TEAL))
cd = CategoryChartData()
cd.categories = TASKS
for nm, v, _ in series:
    cd.add_series(nm, v)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.95), Inches(8.2), Inches(4.75), cd)
gf.name = "task별 비교 차트"
ch = gf.chart
style_chart(ch, legend=True)
ch.value_axis.minimum_scale = 0
ch.value_axis.maximum_scale = 50
ch.value_axis.major_unit = 10
ch.plots[0].gap_width = 60
for sr, (_, _, col) in zip(ch.plots[0].series, series):
    sr.format.fill.solid()
    sr.format.fill.fore_color.rgb = col
box(s, 9.15, 1.95, 3.6, 4.75, TINT, name="실패 단계 카드")
stg_rows = [("", "파지", "배치·조작"), ("기준", f"{st['grasp']:.0f}", f"{st['place_manipulate']:.0f}"),
            ("FP32", "90", "46")]
if W_RES:
    fs = fin["stages"]
    stg_rows.append((f"최종 {FINAL}", str(fs["grasp"]), str(fs["place_manipulate"])))
txt(s, 9.45, 2.2, 3.0, 0.4, "실패 단계 (회)", size=15, bold=True)
for i, (a, b_, c_) in enumerate(stg_rows):
    y = 2.75 + i * 0.5
    bold = i == 0
    txt(s, 9.45, y, 1.3, 0.4, a, size=14, bold=True)
    txt(s, 10.75, y, 0.8, 0.4, b_, size=14, bold=bold, align=PP_ALIGN.RIGHT,
        color=TEAL if (W_RES and i == len(stg_rows) - 1) else INK)
    txt(s, 11.65, y, 0.9, 0.4, c_, size=14, bold=bold, align=PP_ALIGN.RIGHT,
        color=TEAL if (W_RES and i == len(stg_rows) - 1) else INK)
if not W_RES:
    txt(s, 9.45, 4.4, 3.0, 1.0, "최종 모델의 task별 값과 실패 단계는 dell05 평가가 끝나면 채운다", size=13, color=WOOD)
footer(s, 11)

# ---------------------------------------------------------------- 12 영상: 같은 seed 실패 → 성공
s = new_slide()
title(s, "같은 장면, 기준은 놓치고 최종 모델은 잡는다", "T3 (케첩 → 바구니) · 공개 seed 100000")
movie(s, ASSETS / "T3_failure_seed100000.mp4", 0.6, 1.95, 5.95, "기준 T3 실패")
txt(s, 0.6, 1.55 + 0.05, 5.95, 0.35, "기준 25k · 실패", size=14, bold=True, color=MUTED)
succ = RES.get("success_video")
if succ and Path(succ).exists():
    movie(s, Path(succ), 6.8, 1.95, 5.95, "최종 모델 T3 성공")
    txt(s, 6.8, 1.6, 5.95, 0.35, f"최종 {FINAL} 10만 · 성공", size=14, bold=True, color=TEAL)
else:
    box(s, 6.8, 1.95, 5.95, 3.35, TINT, name="성공 영상 자리")
    txt(s, 6.8, 1.95, 5.95, 3.35, "최종 모델 성공 영상\n(dell05 평가 영상, 저녁에 넣음)", size=16, color=WOOD,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
footer(s, 12)

# ---------------------------------------------------------------- 13 결론과 한계
s = new_slide(dark=True)
title(s, "결론과 한계", dark=True)
conc = RES.get("conclusion", ["실패의 중심은 잡는 순간이고, 원인은 정책이 영상보다 팔 자세를 따르는 데 있다 (진단 3개).",
                              "시범을 바꾸는 네 시도는 모두 기각됐다. 정책이 영상을 쓰지 않으면 시범의 차이를 구별하지 못한다.",
                              "학습 쪽 개입(학습량·정밀도·잡는 순간 가중·잡을 자세 미리 맞히기)은 모두 기준을 넘었다. "
                              "W·P의 최종 판정은 dell05 결과로 채운다."])
txt(s, 0.6, 1.5, 7.3, 5.2, [[("결론", {"bold": True, "size": 18, "color": RGBColor(0xE6, 0xC2, 0x9A)})]] +
    [[("· " + c, {"space": 12})] for c in conc], size=16, color=WHITE)
lim = ["W·P·FP32·10만 step은 평가 1회, 학습 seed 하나다. 같은 모델 재평가 차이가 task당 최대 5회다.",
       "FP32와 10만 step 값은 다른 PC에서 쟀다 (같은 기준 모델이 PC에 따라 281~303).",
       "W·P는 10만 step이라 학습량 효과와 방법 효과가 섞여 있다. 같은 10만 step 기준과의 같은 머신 비교가 남았다.",
       "W+P 동시 적용은 학습 중이다 (발표 뒤 결과)."]
txt(s, 8.3, 1.5, 4.45, 5.2, [[("한계", {"bold": True, "size": 18, "color": RGBColor(0xE6, 0xC2, 0x9A)})]] +
    [[("· " + c, {"space": 10})] for c in lim], size=13, color=RGBColor(0xC8, 0xD0, 0xD7))
footer(s, 13, dark=True)

prs.core_properties.title = "12조 RB-Y1 SmolVLA 성공률 향상 연구"
prs.core_properties.author = "12조"
OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("saved", OUT)
