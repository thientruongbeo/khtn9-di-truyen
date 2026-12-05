"""Hình minh họa cho ứng dụng: khuôn mặt SƠ ĐỒ và sơ đồ bộ nhiễm sắc thể (karyotype).

Mọi hình ở đây là sơ đồ trừu tượng vẽ từ tham số — KHÔNG phải ảnh người thật và
không biếm họa bất kỳ ai. Chỉ cần Pillow (không cần OpenCV/MediaPipe).

Luồng dữ liệu của phần mô phỏng:
    FaceParams  ->  build_face()  ->  Face(landmarks, outline)  ->  render_face()
Các điểm mốc (landmarks) dùng cùng tên với bộ điểm mốc đo từ ảnh thật trong
vision_features.py, nên cùng một hàm compute_features() dùng được cho cả hai.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

Point = Tuple[float, float]
RESAMPLE = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

CANVAS_W, CANVAS_H = 480, 640
SS = 2  # siêu lấy mẫu (vẽ gấp đôi rồi thu nhỏ) để nét vẽ mịn

# Bảng màu Earth / Sage & Slate (khớp giao diện)
COL = {
    "bg": "#EBF0EC",
    "face": "#DFE7E2",
    "eye": "#F4F6F4",
    "primary": "#3D6B5E",
    "ink": "#1E2926",
    "soft": "#52605B",
    "sand": "#8C7A6B",
    "slate": "#5B7C8D",
    "amber": "#B5835A",
    "ghost": "#D9C3AE",
}

# khóa: (nhỏ nhất, lớn nhất, bước trượt, giá trị điển hình mô phỏng, định dạng hiển thị)
PARAM_SPECS: Dict[str, Tuple[float, float, float, float, str]] = {
    "icd_ocd": (0.28, 0.46, 0.005, 0.350, "%.3f"),
    "eye_width_face": (0.17, 0.25, 0.005, 0.215, "%.3f"),
    "canthal_tilt": (-8.0, 14.0, 0.5, 3.5, "%.1f"),
    "face_aspect": (1.12, 1.50, 0.01, 1.32, "%.2f"),
    "mouth_face": (0.26, 0.46, 0.005, 0.365, "%.3f"),
    "jaw_face": (0.58, 0.80, 0.005, 0.700, "%.3f"),
    "chin_ratio": (0.11, 0.24, 0.005, 0.185, "%.3f"),
    "nose_face": (0.20, 0.34, 0.005, 0.265, "%.3f"),
    "asym": (0.0, 1.0, 0.05, 0.0, "%.2f"),
}
FACE_PARAM_KEYS: List[str] = [k for k in PARAM_SPECS if k != "asym"]


@dataclass
class FaceParams:
    """Tham số hình thái (đều là tỉ lệ nên không phụ thuộc kích thước ảnh)."""

    icd_ocd: float = PARAM_SPECS["icd_ocd"][3]
    eye_width_face: float = PARAM_SPECS["eye_width_face"][3]
    canthal_tilt: float = PARAM_SPECS["canthal_tilt"][3]
    face_aspect: float = PARAM_SPECS["face_aspect"][3]
    mouth_face: float = PARAM_SPECS["mouth_face"][3]
    jaw_face: float = PARAM_SPECS["jaw_face"][3]
    chin_ratio: float = PARAM_SPECS["chin_ratio"][3]
    nose_face: float = PARAM_SPECS["nose_face"][3]
    asym: float = PARAM_SPECS["asym"][3]

    def clamped(self) -> "FaceParams":
        vals = {}
        for f in fields(self):
            lo, hi = PARAM_SPECS[f.name][0], PARAM_SPECS[f.name][1]
            vals[f.name] = min(max(float(getattr(self, f.name)), lo), hi)
        return FaceParams(**vals)


@dataclass
class Face:
    landmarks: Dict[str, Point]
    outline: List[Point]
    params: FaceParams


# ----------------------------------------------------------------------------
# Hình học khuôn mặt sơ đồ
# ----------------------------------------------------------------------------
_WF = 300.0          # bề rộng mặt (px, trên khung 480x640)
_T_EYE = 0.42        # vị trí đường mắt (0 = đỉnh trán, 1 = cằm)
_T_WIDE = 0.46       # mức rộng nhất của mặt
_T_JAW = 0.84        # mức đo độ rộng hàm dưới
_T_BRIDGE = 0.40     # gốc mũi
_LIP_H = 0.075       # chiều cao môi (tỉ lệ chiều cao mặt)
_NOSE_GAP = 0.095    # khoảng từ đáy mũi đến môi trên


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _normal_up(inner: Point, outer: Point) -> Point:
    """Vector pháp tuyến đơn vị hướng LÊN (y âm) của đoạn khóe trong -> khóe ngoài."""
    ux, uy = outer[0] - inner[0], outer[1] - inner[1]
    n = math.hypot(ux, uy) or 1.0
    ux, uy = ux / n, uy / n
    nx, ny = uy, -ux
    if ny > 0:
        nx, ny = -nx, -ny
    return nx, ny


def build_face(params: FaceParams) -> Face:
    p = params.clamped()
    cx = CANVAS_W / 2.0
    hf = p.face_aspect * _WF
    y0 = (CANVAS_H - hf) / 2.0 - 8.0

    def Y(t: float) -> float:
        return y0 + t * hf

    a = _WF / 2.0

    # --- viền mặt: nửa trên là elip, nửa dưới là siêu-elip suy ra từ độ rộng hàm ---
    s_j = (_T_JAW - _T_WIDE) / (1 - _T_WIDE)
    n_exp = math.log(max(1e-6, 1 - p.jaw_face ** 2)) / math.log(s_j)
    n_exp = min(max(n_exp, 1.1), 3.2)

    def half_w(t: float) -> float:
        if t <= _T_WIDE:
            u = (_T_WIDE - t) / _T_WIDE
            return a * math.sqrt(max(0.0, 1 - u * u))
        s = (t - _T_WIDE) / (1 - _T_WIDE)
        return a * math.sqrt(max(0.0, 1 - s ** n_exp))

    ts = [(1 - math.cos(math.pi * i / 120)) / 2 for i in range(121)]
    right = [(cx + half_w(t), Y(t)) for t in ts]
    left_rev = [(cx - half_w(t), Y(t)) for t in reversed(ts)]
    outline = right + left_rev[1:-1]

    lm: Dict[str, Point] = {}

    # --- mắt ---
    e = p.eye_width_face * _WF
    al = math.radians(p.canthal_tilt)
    d = 2 * e * math.cos(al) * p.icd_ocd / (1 - p.icd_ocd)
    ye = Y(_T_EYE)
    y_in = ye + e * math.sin(al) / 2   # khóe trong thấp hơn khi mắt xếch lên
    y_out = ye - e * math.sin(al) / 2
    lm["eye_r_inner"] = (cx - d / 2, y_in)
    lm["eye_r_outer"] = (cx - d / 2 - e * math.cos(al), y_out)
    lm["eye_l_inner"] = (cx + d / 2, y_in)
    lm["eye_l_outer"] = (cx + d / 2 + e * math.cos(al), y_out)
    for side in ("r", "l"):
        i, o = lm[f"eye_{side}_inner"], lm[f"eye_{side}_outer"]
        mid = ((i[0] + o[0]) / 2, (i[1] + o[1]) / 2)
        nx, ny = _normal_up(i, o)
        lm[f"eye_{side}_top"] = (mid[0] + nx * 0.22 * e, mid[1] + ny * 0.22 * e)
        lm[f"eye_{side}_bottom"] = (mid[0] - nx * 0.14 * e, mid[1] - ny * 0.14 * e)

    # --- mặt, trán, cằm, hàm ---
    lm["forehead_top"] = (cx, Y(0.0))
    lm["chin"] = (cx, Y(1.0))
    lm["face_r"] = (cx - a, Y(_T_WIDE))
    lm["face_l"] = (cx + a, Y(_T_WIDE))
    jw = half_w(_T_JAW)
    lm["jaw_r"] = (cx - jw, Y(_T_JAW))
    lm["jaw_l"] = (cx + jw, Y(_T_JAW))

    # --- môi / miệng ---
    t_lip_b = 1 - p.chin_ratio
    t_lip_t = t_lip_b - _LIP_H
    mw = p.mouth_face * _WF
    y_mouth = Y(t_lip_t + 0.42 * _LIP_H)
    lm["mouth_r"] = (cx - mw / 2, y_mouth)
    lm["mouth_l"] = (cx + mw / 2, y_mouth)
    lm["lip_top"] = (cx, Y(t_lip_t))
    lm["lip_bottom"] = (cx, Y(t_lip_b))
    lm["lip_in_top"] = (cx, y_mouth)
    lm["lip_in_bottom"] = (cx, y_mouth)

    # --- mũi ---
    t_nb = t_lip_t - _NOSE_GAP
    lm["nose_bridge"] = (cx, Y(_T_BRIDGE))
    lm["nose_tip"] = (cx, Y(t_nb - 0.03))
    ala_y = Y(t_nb - 0.012)
    lm["ala_r"] = (cx - p.nose_face * _WF / 2, ala_y)
    lm["ala_l"] = (cx + p.nose_face * _WF / 2, ala_y)

    # --- lệch trục: nửa dưới mặt trượt ngang, mắt phải thấp hơn một chút ---
    k = p.asym
    if k > 0:
        y_a, y_b = Y(0.60), Y(1.0)

        def shift(pt: Point) -> Point:
            w = _smoothstep((pt[1] - y_a) / (y_b - y_a))
            return (pt[0] + 7.0 * k * w, pt[1])

        outline = [shift(q) for q in outline]
        lm = {name: shift(q) for name, q in lm.items()}
        for name in ("eye_r_inner", "eye_r_outer", "eye_r_top", "eye_r_bottom"):
            lm[name] = (lm[name][0], lm[name][1] + 5.0 * k)

    return Face(landmarks=lm, outline=outline, params=p)


# ----------------------------------------------------------------------------
# Vẽ
# ----------------------------------------------------------------------------
def _quad(p0: Point, c: Point, p2: Point, n: int = 28) -> List[Point]:
    pts = []
    for i in range(n + 1):
        t = i / n
        pts.append((
            (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t * t * p2[0],
            (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t * t * p2[1],
        ))
    return pts


def _through(p0: Point, apex: Point, p2: Point, n: int = 28) -> List[Point]:
    """Đường cong bậc hai đi qua p0, apex (ở giữa), p2."""
    c = (2 * apex[0] - 0.5 * (p0[0] + p2[0]), 2 * apex[1] - 0.5 * (p0[1] + p2[1]))
    return _quad(p0, c, p2, n)


def _dashed(draw: ImageDraw.ImageDraw, p0: Point, p1: Point, fill: str, width: int,
            dash: float = 9.0, gap: float = 6.0) -> None:
    length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if length == 0:
        return
    ux, uy = (p1[0] - p0[0]) / length, (p1[1] - p0[1]) / length
    pos = 0.0
    while pos < length:
        end = min(pos + dash, length)
        draw.line([(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)],
                  fill=fill, width=width)
        pos += dash + gap


def render_face(face: Face, overlay: bool = False) -> Image.Image:
    """Vẽ khuôn mặt sơ đồ. overlay=True: thêm điểm mốc và các đường đo."""
    S = SS
    img = Image.new("RGB", (CANVAS_W * S, CANVAS_H * S), COL["bg"])
    d = ImageDraw.Draw(img)
    lm = face.landmarks
    cx = CANVAS_W / 2.0

    def P(q: Point) -> Point:
        return (q[0] * S, q[1] * S)

    def PL(pts: List[Point]) -> List[Point]:
        return [P(q) for q in pts]

    def W(w: float) -> int:
        return max(1, int(round(w * S)))

    a = (lm["face_l"][0] - lm["face_r"][0]) / 2.0

    # tai (vẽ trước để nằm sau viền mặt)
    y_e0 = lm["eye_r_inner"][1] - 4
    y_e1 = lm["ala_r"][1] + 2
    for sgn in (-1, 1):
        x = cx + sgn * (a + 3)
        d.ellipse([P((x - 14, y_e0)), P((x + 14, y_e1))], fill=COL["face"],
                  outline=COL["primary"], width=W(2.5))

    d.polygon(PL(face.outline), fill=COL["face"])
    d.line(PL(face.outline + [face.outline[0]]), fill=COL["primary"], width=W(3), joint="curve")

    # lông mày + mắt
    for s in ("r", "l"):
        i, o = lm[f"eye_{s}_inner"], lm[f"eye_{s}_outer"]
        top, bot = lm[f"eye_{s}_top"], lm[f"eye_{s}_bottom"]
        e = math.hypot(o[0] - i[0], o[1] - i[1])
        nx, ny = _normal_up(i, o)
        b0 = (i[0] + nx * 0.58 * e, i[1] + ny * 0.58 * e)
        b2 = (o[0] + nx * 0.50 * e, o[1] + ny * 0.50 * e)
        bm = ((b0[0] + b2[0]) / 2 + nx * 0.14 * e, (b0[1] + b2[1]) / 2 + ny * 0.14 * e)
        d.line(PL(_through(b0, bm, b2)), fill=COL["soft"], width=W(4.5), joint="curve")

        upper = _through(i, top, o)
        lower = _through(i, bot, o)
        d.polygon(PL(upper + lower[::-1]), fill=COL["eye"])
        mid = ((i[0] + o[0]) / 2, (i[1] + o[1]) / 2)
        r_iris = 0.20 * e
        d.ellipse([P((mid[0] - r_iris, mid[1] - r_iris)), P((mid[0] + r_iris, mid[1] + r_iris))],
                  fill=COL["slate"])
        r_pup = 0.09 * e
        d.ellipse([P((mid[0] - r_pup, mid[1] - r_pup)), P((mid[0] + r_pup, mid[1] + r_pup))],
                  fill=COL["ink"])
        d.line(PL(upper), fill=COL["ink"], width=W(2.5), joint="curve")
        d.line(PL(lower), fill=COL["soft"], width=W(1.8), joint="curve")

    # mũi
    br, tip = lm["nose_bridge"], lm["nose_tip"]
    ar, al_ = lm["ala_r"], lm["ala_l"]
    fw = 2 * a
    for sgn, ala in ((-1, ar), (1, al_)):
        start = (cx + sgn * 0.03 * fw, br[1] + 0.02 * fw)
        ctrl = (cx + sgn * 0.05 * fw, (br[1] + ala[1]) / 2)
        d.line(PL(_quad(start, ctrl, (ala[0], ala[1] - 5))), fill=COL["soft"], width=W(2.5), joint="curve")
    d.line(PL(_through((ar[0] + 1, ar[1]), (cx, tip[1] + 0.045 * fw), (al_[0] - 1, al_[1]))),
           fill=COL["soft"], width=W(2.5), joint="curve")
    for sgn, ala in ((-1, ar), (1, al_)):
        nx_ = ala[0] - sgn * 0.045 * fw
        d.ellipse([P((nx_ - 3, ala[1] - 4)), P((nx_ + 3, ala[1] + 2))], fill=COL["soft"])

    # miệng
    mr, ml = lm["mouth_r"], lm["mouth_l"]
    y_mid = (lm["lip_in_top"][1] + lm["lip_in_bottom"][1]) / 2
    d.line(PL(_through(mr, lm["lip_top"], ml)), fill=COL["sand"], width=W(3.5), joint="curve")
    d.line(PL(_through(mr, lm["lip_bottom"], ml)), fill=COL["sand"], width=W(3.5), joint="curve")
    d.line(PL(_through(mr, (cx, y_mid + 2), ml)), fill=COL["ink"], width=W(2.5), joint="curve")

    if overlay:
        pairs = [("face_r", "face_l"), ("jaw_r", "jaw_l"), ("mouth_r", "mouth_l"), ("ala_r", "ala_l"),
                 ("eye_r_outer", "eye_l_outer")]
        for u, v in pairs:
            d.line([P(lm[u]), P(lm[v])], fill=COL["slate"], width=W(1.6))
        for s in ("r", "l"):
            d.line([P(lm[f"eye_{s}_inner"]), P(lm[f"eye_{s}_outer"])], fill=COL["primary"], width=W(2.2))
        d.line([P(lm["eye_r_inner"]), P(lm["eye_l_inner"])], fill=COL["amber"], width=W(2.2))
        _dashed(d, P(lm["forehead_top"]), P(lm["chin"]), COL["soft"], W(1.5), dash=9 * S, gap=6 * S)
        for q in lm.values():
            x, y = P(q)
            r = 4.2 * S
            d.ellipse([x - r, y - r, x + r, y + r], fill=COL["amber"], outline=COL["bg"], width=W(1.2))

    return img.resize((CANVAS_W, CANVAS_H), RESAMPLE)


# ----------------------------------------------------------------------------
# Sơ đồ bộ NST (karyotype) — minh họa, độ dài/vị trí tâm động chỉ gần đúng
# ----------------------------------------------------------------------------
_AUTO_LEN = [120, 117, 95, 92, 87, 82, 77, 70, 67, 65, 65, 64, 55, 52, 49, 43, 40, 39, 28, 31, 23, 25]
_AUTO_P = [.48, .38, .47, .27, .27, .35, .39, .31, .35, .30, .38, .26, .15, .17, .18, .45, .27, .29,
           .45, .43, .20, .20]
_SEX = {"X": (75, .40), "Y": (27, .30)}

KARYOTYPE_CASES = ("normal", "trisomy21", "turner", "del5p")


def _font(size: int):
    for name in ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow cũ
        return ImageFont.load_default()


def _rod(d: ImageDraw.ImageDraw, x: float, y_top: float, y_bot: float, fill, S: int, width: float = 9.0):
    if y_bot - y_top < 1:
        return
    r = min(width / 2, (y_bot - y_top) / 2)
    d.rounded_rectangle([(x - width / 2) * S, y_top * S, (x + width / 2) * S, y_bot * S],
                        radius=r * S, fill=fill)


def _ghost_rect(d: ImageDraw.ImageDraw, x: float, y_top: float, y_bot: float, S: int, width: float = 9.0):
    x0, x1 = x - width / 2, x + width / 2
    for p0, p1 in (((x0, y_top), (x1, y_top)), ((x0, y_bot), (x1, y_bot)),
                   ((x0, y_top), (x0, y_bot)), ((x1, y_top), (x1, y_bot))):
        _dashed(d, (p0[0] * S, p0[1] * S), (p1[0] * S, p1[1] * S), COL["amber"], S, dash=3 * S, gap=2.5 * S)


def _chromosome(d, x, y_cen, length, p_frac, S, fill, p_scale: float = 1.0, ghost: bool = False):
    p_full, q_len = length * p_frac, length * (1 - p_frac)
    p_len = p_full * p_scale
    _rod(d, x, y_cen - p_len - 1, y_cen - 1, fill, S)
    _rod(d, x, y_cen + 1, y_cen + q_len, fill, S)
    if ghost:
        _ghost_rect(d, x, y_cen - p_full - 1, y_cen - p_len - 1, S)


def render_karyotype(case: str = "normal", sex: str = "XX") -> Image.Image:
    """Sơ đồ 23 nhóm NST. case: normal | trisomy21 | turner | del5p."""
    S = SS
    cell, row_h, cols = 58, 160, 12
    W_px, H_px = cols * cell + 24, 2 * row_h + 12
    img = Image.new("RGB", (W_px * S, H_px * S), COL["bg"])
    d = ImageDraw.Draw(img)
    font = _font(13 * S)

    groups = [(str(i + 1), _AUTO_LEN[i], _AUTO_P[i]) for i in range(22)]
    if case == "turner":
        groups.append(("X", *_SEX["X"]))
    else:
        groups.append(("XY" if sex == "XY" else "XX", *_SEX["X"]))

    for gi, (label, length, p_frac) in enumerate(groups):
        row, col = (0, gi) if gi < 12 else (1, gi - 12)
        x_mid = 12 + cell * col + cell / 2
        y_cen = row * row_h + 66

        if label in ("XX", "XY", "X"):
            members = [("X", _SEX["X"], COL["slate"])]
            if label == "XX":
                members.append(("X", _SEX["X"], COL["slate"]))
            elif label == "XY":
                members.append(("Y", _SEX["Y"], COL["slate"]))
            else:  # Turner: chỉ một X, tô nổi bật + khung nét đứt cho NST còn thiếu
                members = [("X", _SEX["X"], COL["amber"])]
            n = len(members) + (1 if label == "X" else 0)
            xs = [x_mid + (j - (n - 1) / 2) * 15 for j in range(n)]
            for j, (_, (ln, pf), colr) in enumerate(members):
                _chromosome(d, xs[j], y_cen, ln, pf, S, colr)
            if label == "X":
                ln, pf = _SEX["X"]
                _ghost_rect(d, xs[-1], y_cen - ln * pf - 1, y_cen + ln * (1 - pf), S)
        else:
            num = int(label)
            n = 3 if (case == "trisomy21" and num == 21) else 2
            xs = [x_mid + (j - (n - 1) / 2) * 14 for j in range(n)]
            for j, x in enumerate(xs):
                colr, p_scale, ghost = COL["slate"], 1.0, False
                if case == "trisomy21" and num == 21 and j == n - 1:
                    colr = COL["amber"]
                if case == "del5p" and num == 5 and j == 1:
                    colr, p_scale, ghost = COL["amber"], 0.5, True
                _chromosome(d, x, y_cen, length, p_frac, S, colr, p_scale, ghost)

        w_txt = d.textlength(label, font=font)
        d.text((x_mid * S - w_txt / 2, (row * row_h + row_h - 22) * S), label, fill=COL["soft"], font=font)

    return img.resize((W_px, H_px), RESAMPLE)
