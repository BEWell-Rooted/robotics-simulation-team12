"""발표용 영상 사본을 만든다 (원본 평가 영상은 그대로 둔다).

    python3 make_clips.py

1) 집는 순간 2배 확대 클립: 평가 영상(960x540, 15fps, 1프레임 = 1 step)에서 그리퍼가 닫히는 step 앞뒤를
   잘라 480x270 영역을 960x540 으로 키운다. 닫힘 step 은 episode npz 의 trace(open_left/right)에서 읽었다.
   → TP/reports/assets/zoom_*.mp4
2) task 10개 장면 모음 그림(3열) → TP/reports/assets/tasks_grid_3x4b.jpg
3) 정책이 보는 카메라 3대 그림(윗줄만) → TP/reports/assets/cams_T3_grasp_demo_row.jpg
"""
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "reports" / "assets"
RUNS = Path("/data1/team12_smolvla/vla_lab_runs")
BASE = RUNS / "eval_smolvla_t1_t10"
G2 = RUNS / "eval_exp_G_regrasp_check_r2"

# (출력 이름, 원본, 시작 step, 끝 step, 자르는 영역 왼쪽 위 x, y)  — 영역 크기는 480x270 고정
CLIPS = [
    ("zoom_base_T1_grasp_seed100001", BASE / "T1/T1_failure_seed100001.mp4", 16, 215, 360, 190),
    ("zoom_base_T10_grasp_seed100000", BASE / "T10/T10_failure_seed100000.mp4", 16, 240, 420, 190),
    ("zoom_base_T9_grasp_seed100001", BASE / "T9/T9_failure_seed100001.mp4", 23, 265, 350, 210),
    ("zoom_base_T8_transport_seed100002", BASE / "T8/T8_failure_seed100002.mp4", 35, 225, 260, 210),
    ("zoom_base_T4_drawer_seed100000", BASE / "T4/T4_failure_seed100000.mp4", 52, 190, 240, 200),
    ("zoom_base_T6_stove_seed100000", BASE / "T6/T6_failure_seed100000.mp4", 43, 165, 240, 230),
    ("zoom_base_T3_grasp_seed100000", BASE / "T3/T3_failure_seed100000.mp4", 15, 235, 330, 200),
    ("zoom_G_T3_reclose_miss_seed100000", G2 / "T3/T3_failure_seed100000.mp4", 15, 280, 330, 200),
    ("zoom_G_T3_regrasp_success_seed100025", G2 / "T3/T3_success_seed100025.mp4", 44, 320, 340, 190),
]


def run(*a):
    subprocess.run(list(map(str, a)), check=True)


def make_clips():
    for name, src, s0, s1, x, y in CLIPS:
        out = ASSETS / f"{name}.mp4"
        if out.exists():
            print("있음", out.name)
            continue
        run("ffmpeg", "-loglevel", "error", "-ss", f"{s0 / 15:.3f}", "-t", f"{(s1 - s0) / 15:.3f}", "-i", src,
            "-vf", f"crop=480:270:{x}:{y},scale=960:540:flags=lanczos", "-an", "-c:v", "libx264",
            "-profile:v", "main", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", out)
        print("만듦", out.name, f"{(s1 - s0) / 15:.1f}s", f"{out.stat().st_size / 1e6:.2f}MB")


def tasks_grid():
    out = ASSETS / "tasks_grid_3x4b.jpg"
    if out.exists():
        print("있음", out.name)
        return
    names = {"T1": "그릇 → 접시", "T2": "상자 위 그릇 → 접시", "T3": "케첩 → 바구니", "T4": "위 서랍 열기",
             "T5": "전자레인지 열기", "T6": "스토브 켜기", "T7": "서랍 열고 그릇 넣기", "T8": "그릇 쌓기",
             "T9": "그릇 넣고 서랍 닫기", "T10": "캔 2개 → 바구니"}
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 58)
    W, H, PAD, LAB, COLS = 640, 360, 16, 96, 3
    BG = (250, 246, 240)  # 덱 배경색
    g = Image.new("RGB", (COLS * W + (COLS - 1) * PAD, 4 * (H + LAB) + 3 * PAD), BG)
    tmp = HERE / "posters" / "_task_frame.jpg"
    tmp.parent.mkdir(exist_ok=True)
    for i, (t, lab) in enumerate(names.items()):
        src = sorted((BASE / t).glob(f"{t}_success_seed*.mp4"))[0]
        dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                             "-of", "csv=p=0", str(src)]).decode())
        run("ffmpeg", "-loglevel", "error", "-y", "-ss", f"{dur * 0.3:.2f}", "-i", src, "-frames:v", "1", tmp)
        im = Image.open(tmp).convert("RGB")
        im = im.crop((120, 68, 840, 473)).resize((W, H), Image.LANCZOS)  # 가장자리를 잘라 로봇·탁자를 키움
        x = (i % COLS) * (W + PAD)
        y = (i // COLS) * (H + LAB + PAD)
        g.paste(im, (x, y))
        d, f, size = ImageDraw.Draw(g), font, 58
        while d.textlength(f"{t} {lab}", font=f) > W - 4:  # 긴 이름은 칸 너비에 맞게 줄인다
            size -= 2
            f = ImageFont.truetype(font.path, size)
        d.text((x + 2, y + H + 10), f"{t} {lab}", fill=(36, 30, 25), font=f)
    tmp.unlink()
    g.save(out, quality=90)
    print("만듦", out.name, g.size)


def cams_row():
    out = ASSETS / "cams_T3_grasp_demo_row.jpg"
    if out.exists():
        print("있음", out.name)
        return
    im = Image.open(ASSETS / "cams_T3_grasp_demo.png").convert("RGB")
    im.crop((0, 0, im.width, im.height // 2)).save(out, quality=90)
    print("만듦", out.name)


if __name__ == "__main__":
    make_clips()
    tasks_grid()
    cams_row()
