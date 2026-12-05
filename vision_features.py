"""Đo đặc trưng HÌNH HỌC khuôn mặt từ ảnh (điểm mốc -> các chỉ số tỉ lệ).

Thứ tự bộ phát hiện, tự lùi dần nếu thiếu gói:
  1. MediaPipe FaceLandmarker (Tasks API; cần tệp mô hình face_landmarker.task)
  2. MediaPipe Face Mesh (API cũ `mp.solutions`, chỉ có ở mediapipe đời cũ)
  3. OpenCV Haar cascade (thô: chỉ cho vài chỉ số)
  4. Không có gì -> báo rõ cách cài, KHÔNG bịa số liệu.

Module này chỉ ĐO. Nó không suy luận gì về nhiễm sắc thể hay bệnh/tật di truyền.
Các chỉ số bị ảnh hưởng mạnh bởi góc chụp, biểu cảm, ánh sáng, tuổi và đặc điểm
tự nhiên của từng nhóm người, nên không có ngưỡng "bình thường" tuyệt đối.
"""
from __future__ import annotations

import importlib.util
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

Point = Tuple[float, float]
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

# Tên điểm mốc dùng chung với phần mô phỏng (visuals.py) -> chỉ số trong MediaPipe Face Mesh
MP_INDEX: Dict[str, int] = {
    "forehead_top": 10, "chin": 152,
    "face_r": 234, "face_l": 454,
    "eye_r_outer": 33, "eye_r_inner": 133, "eye_l_inner": 362, "eye_l_outer": 263,
    "eye_r_top": 159, "eye_r_bottom": 145, "eye_l_top": 386, "eye_l_bottom": 374,
    "nose_bridge": 168, "nose_tip": 1, "ala_r": 129, "ala_l": 358,
    "mouth_r": 61, "mouth_l": 291,
    "lip_top": 0, "lip_bottom": 17, "lip_in_top": 13, "lip_in_bottom": 14,
    "jaw_r": 172, "jaw_l": 397,
}


@dataclass(frozen=True)
class FeatureInfo:
    key: str
    label: str
    unit: str
    decimals: int
    meaning: str
    in_model: bool


FEATURE_INFO: Dict[str, FeatureInfo] = {f.key: f for f in [
    FeatureInfo("icd_ocd", "Khoảng cách hai mắt tương đối", "", 3,
                "Khoảng cách hai khóe mắt trong ÷ khoảng cách hai khóe mắt ngoài. Càng lớn: hai mắt càng xa nhau.", True),
    FeatureInfo("eye_width_face", "Chiều dài khe mắt", "", 3,
                "Chiều dài khe mắt (trung bình hai mắt) ÷ chiều rộng mặt.", True),
    FeatureInfo("canthal_tilt", "Độ xếch của mắt", "°", 1,
                "Góc của đường khóe trong → khóe ngoài so với trục ngang của mặt. Dương: khóe ngoài cao hơn khóe trong.", True),
    FeatureInfo("face_aspect", "Độ dài mặt", "", 2,
                "Chiều cao mặt (đỉnh trán → cằm) ÷ chiều rộng mặt. Nhỏ: mặt tròn, rộng.", True),
    FeatureInfo("mouth_face", "Độ rộng miệng", "", 3,
                "Khoảng cách hai khóe miệng ÷ chiều rộng mặt.", True),
    FeatureInfo("jaw_face", "Độ rộng hàm dưới", "", 3,
                "Bề rộng vùng hàm dưới ÷ chiều rộng mặt.", True),
    FeatureInfo("chin_ratio", "Chiều cao vùng cằm", "", 3,
                "Khoảng cách từ môi dưới đến cằm ÷ chiều cao mặt.", True),
    FeatureInfo("nose_face", "Độ rộng cánh mũi", "", 3,
                "Khoảng cách hai cánh mũi ÷ chiều rộng mặt.", True),
    FeatureInfo("asym_index", "Độ lệch trục mặt", "%", 2,
                "Sai lệch trung bình giữa các cặp điểm trái–phải sau khi lật qua trục giữa mặt, tính theo % bề rộng mặt "
                "(0 = đối xứng hoàn hảo; khuôn mặt thật luôn lệch đôi chút).", False),
]}


# ----------------------------------------------------------------------------
# Tính chỉ số từ điểm mốc
# ----------------------------------------------------------------------------
def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _midline(P: Dict[str, np.ndarray]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    keys = [k for k in ("forehead_top", "nose_bridge", "nose_tip", "lip_top", "chin") if k in P]
    if len(keys) < 3 or "chin" not in P or "forehead_top" not in P:
        return None
    pts = np.array([P[k] for k in keys])
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    v = vt[0]
    if float(np.dot(v, P["chin"] - P["forehead_top"])) < 0:
        v = -v
    return c, v


def _reflect(p: np.ndarray, c: np.ndarray, v: np.ndarray) -> np.ndarray:
    foot = c + float(np.dot(p - c, v)) * v
    return 2 * foot - p


def compute_features(points: Optional[Dict[str, Point]]) -> Dict[str, Optional[float]]:
    """Trả về {khóa: giá trị | None}. None = không đủ điểm mốc để đo."""
    out: Dict[str, Optional[float]] = {k: None for k in FEATURE_INFO}
    if not points:
        return out
    P = {k: np.asarray(v, dtype=float) for k, v in points.items() if v is not None}

    def has(*ks: str) -> bool:
        return all(k in P for k in ks)

    wf = _dist(P["face_r"], P["face_l"]) if has("face_r", "face_l") else None
    hf = _dist(P["forehead_top"], P["chin"]) if has("forehead_top", "chin") else None
    corners = has("eye_r_inner", "eye_l_inner", "eye_r_outer", "eye_l_outer")

    if corners:
        ocd = _dist(P["eye_r_outer"], P["eye_l_outer"])
        if ocd > 0:
            out["icd_ocd"] = _dist(P["eye_r_inner"], P["eye_l_inner"]) / ocd
        if wf:
            ew = (_dist(P["eye_r_inner"], P["eye_r_outer"]) + _dist(P["eye_l_inner"], P["eye_l_outer"])) / 2
            out["eye_width_face"] = ew / wf
    if wf and hf:
        out["face_aspect"] = hf / wf
    if wf and has("mouth_r", "mouth_l"):
        out["mouth_face"] = _dist(P["mouth_r"], P["mouth_l"]) / wf
    if wf and has("jaw_r", "jaw_l"):
        out["jaw_face"] = _dist(P["jaw_r"], P["jaw_l"]) / wf
    if hf and has("lip_bottom", "chin"):
        out["chin_ratio"] = _dist(P["lip_bottom"], P["chin"]) / hf
    if wf and has("ala_r", "ala_l"):
        out["nose_face"] = _dist(P["ala_r"], P["ala_l"]) / wf

    # độ xếch mắt: đo so với trục ngang của MẶT (vuông góc đường giữa mặt) nên không bị nghiêng đầu làm sai
    if corners and hf and wf:
        m = P["chin"] - P["forehead_top"]
        m_hat = m / (np.linalg.norm(m) or 1.0)
        up_hat = -m_hat
        h_hat = np.array([m_hat[1], -m_hat[0]])
        face_c = (P["face_r"] + P["face_l"]) / 2
        tilts = []
        for inner, outer in (("eye_r_inner", "eye_r_outer"), ("eye_l_inner", "eye_l_outer")):
            v = P[outer] - P[inner]
            mid = (P[inner] + P[outer]) / 2
            out_hat = h_hat if float(np.dot(mid - face_c, h_hat)) >= 0 else -h_hat
            along, up = float(np.dot(v, out_hat)), float(np.dot(v, up_hat))
            tilts.append(math.degrees(math.atan2(up, along)))
        out["canthal_tilt"] = float(np.mean(tilts))

    # đối xứng
    ml = _midline(P)
    if ml and wf:
        c, v = ml
        dists = []
        for r, l in (("eye_r_outer", "eye_l_outer"), ("eye_r_inner", "eye_l_inner"), ("mouth_r", "mouth_l"),
                     ("face_r", "face_l"), ("jaw_r", "jaw_l"), ("ala_r", "ala_l")):
            if has(r, l):
                dists.append(_dist(_reflect(P[r], c, v), P[l]))
        if dists:
            out["asym_index"] = float(np.mean(dists)) / wf * 100.0

    return {k: (None if x is None else float(x)) for k, x in out.items()}


def quality_warnings(points: Optional[Dict[str, Point]]) -> List[str]:
    """Cảnh báo về chất lượng ảnh/điểm mốc làm các tỉ lệ kém tin cậy."""
    if not points:
        return []
    P = {k: np.asarray(v, dtype=float) for k, v in points.items() if v is not None}
    warns: List[str] = []
    if "forehead_top" in P and "chin" in P:
        hf = _dist(P["forehead_top"], P["chin"])
        if hf < 150:
            warns.append(f"Khuôn mặt chỉ cao khoảng {hf:.0f}px: quá nhỏ, tỉ lệ sẽ kém ổn định.")
        m = P["chin"] - P["forehead_top"]
        roll = math.degrees(math.atan2(m[0], m[1]))
        if abs(roll) > 10:
            warns.append(f"Đầu nghiêng khoảng {abs(roll):.0f}° — phép đo đã bù một phần nhưng vẫn nên chụp thẳng.")
    if all(k in P for k in ("nose_tip", "face_r", "face_l")):
        r1, r2 = _dist(P["nose_tip"], P["face_r"]), _dist(P["nose_tip"], P["face_l"])
        if r1 > 0 and r2 > 0 and abs(math.log(r1 / r2)) > 0.25:
            warns.append("Mặt có vẻ quay nghiêng sang một bên: tỉ lệ ngang bị méo, nên chụp chính diện.")
    if all(k in P for k in ("lip_in_top", "lip_in_bottom", "mouth_r", "mouth_l")):
        mw = _dist(P["mouth_r"], P["mouth_l"])
        if mw > 0 and _dist(P["lip_in_top"], P["lip_in_bottom"]) / mw > 0.10:
            warns.append("Miệng đang mở/cười: các chỉ số vùng miệng và cằm bị ảnh hưởng bởi biểu cảm.")
    return warns


# ----------------------------------------------------------------------------
# Phát hiện điểm mốc trên ảnh
# ----------------------------------------------------------------------------
@dataclass
class Detection:
    backend: str
    points: Optional[Dict[str, Point]] = None      # bộ điểm mốc đầy đủ (MediaPipe)
    coarse: Optional[dict] = None                   # kết quả thô (OpenCV Haar)
    n_faces: int = 0
    message: str = ""
    notes: List[str] = field(default_factory=list)


def landmarks_from_xy(xy: Sequence[Sequence[float]]) -> Dict[str, Point]:
    """Chuyển danh sách (x, y) theo chỉ số Face Mesh thành điểm mốc có tên."""
    return {name: (float(xy[i][0]), float(xy[i][1])) for name, i in MP_INDEX.items() if i < len(xy)}


def model_path() -> str:
    return os.environ.get("FACE_LANDMARKER_MODEL", os.path.join(HERE, "models", "face_landmarker.task"))


def _haar_paths() -> Optional[Tuple[str, str]]:
    import cv2  # noqa: WPS433

    dirs = []
    if hasattr(cv2, "data"):
        dirs.append(getattr(cv2.data, "haarcascades", ""))
    dirs.append(os.path.join(os.path.dirname(cv2.__file__), "data"))
    for d in dirs:
        f = os.path.join(d, "haarcascade_frontalface_default.xml")
        e = os.path.join(d, "haarcascade_eye.xml")
        if os.path.isfile(f) and os.path.isfile(e):
            return f, e
    return None


def backend_status() -> Dict[str, bool]:
    st = {
        "mediapipe": importlib.util.find_spec("mediapipe") is not None,
        "landmarker_model": os.path.isfile(model_path()),
        "opencv": importlib.util.find_spec("cv2") is not None,
        "haar": False,
    }
    if st["opencv"]:
        try:
            st["haar"] = _haar_paths() is not None
        except Exception:  # noqa: BLE001
            st["haar"] = False
    return st


def _detect_mp_tasks(image_rgb: np.ndarray) -> List[List[Point]]:
    import mediapipe as mp  # noqa: WPS433
    from mediapipe.tasks.python import BaseOptions, vision

    path = model_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=path),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=3,
        min_face_detection_confidence=0.5,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    try:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb))
        res = landmarker.detect(mp_img)
    finally:
        landmarker.close()
    h, w = image_rgb.shape[:2]
    return [[(lm.x * w, lm.y * h) for lm in face] for face in res.face_landmarks]


def _detect_mp_solutions(image_rgb: np.ndarray) -> List[List[Point]]:
    import mediapipe as mp  # noqa: WPS433

    face_mesh = mp.solutions.face_mesh  # AttributeError nếu bản mediapipe đã bỏ API cũ
    h, w = image_rgb.shape[:2]
    with face_mesh.FaceMesh(static_image_mode=True, max_num_faces=3, refine_landmarks=False,
                            min_detection_confidence=0.5) as mesh:
        res = mesh.process(np.ascontiguousarray(image_rgb))
    faces = res.multi_face_landmarks or []
    return [[(lm.x * w, lm.y * h) for lm in f.landmark] for f in faces]


def _detect_haar(image_rgb: np.ndarray) -> Optional[dict]:
    import cv2  # noqa: WPS433

    paths = _haar_paths()
    if paths is None:
        raise FileNotFoundError("haarcascade")
    face_cc, eye_cc = cv2.CascadeClassifier(paths[0]), cv2.CascadeClassifier(paths[1])
    gray = cv2.cvtColor(np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2GRAY)
    faces = face_cc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    roi = gray[y: y + int(h * 0.6), x: x + w]
    eyes = eye_cc.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=6, minSize=(max(12, w // 10), max(12, w // 10)))
    eyes = sorted(eyes, key=lambda e: -e[2] * e[3])[:2]
    centers = sorted([(x + ex + ew / 2.0, y + ey + eh / 2.0) for ex, ey, ew, eh in eyes])
    return {"face_box": (float(x), float(y), float(w), float(h)), "eyes": centers, "n_faces": int(len(faces))}


def _bbox_area(face: List[Point]) -> float:
    a = np.asarray(face)
    return float((a[:, 0].max() - a[:, 0].min()) * (a[:, 1].max() - a[:, 1].min()))


def detect_landmarks(image_rgb: np.ndarray) -> Detection:
    notes: List[str] = []

    if importlib.util.find_spec("mediapipe") is not None:
        for name, fn in (("MediaPipe FaceLandmarker", _detect_mp_tasks),
                         ("MediaPipe Face Mesh (API cũ)", _detect_mp_solutions)):
            try:
                faces = fn(image_rgb)
            except FileNotFoundError:
                notes.append("Chưa có tệp mô hình face_landmarker.task (xem hướng dẫn trong README).")
                continue
            except AttributeError:
                continue  # bản mediapipe này không có API đó
            except Exception as exc:  # noqa: BLE001
                notes.append(f"{name} gặp lỗi: {exc}")
                continue
            if not faces:
                return Detection(name, n_faces=0, notes=notes,
                                 message="Không phát hiện được khuôn mặt. Hãy thử ảnh chính diện, đủ sáng, mặt rõ nét.")
            best = max(faces, key=_bbox_area)
            pts = landmarks_from_xy(best)
            msg = "" if len(faces) == 1 else f"Phát hiện {len(faces)} khuôn mặt — chỉ đo khuôn mặt lớn nhất."
            return Detection(name, points=pts, n_faces=len(faces), message=msg, notes=notes)

    if importlib.util.find_spec("cv2") is not None:
        try:
            coarse = _detect_haar(image_rgb)
        except FileNotFoundError:
            notes.append("Bản OpenCV này không kèm tệp Haar cascade (OpenCV 5 đã bỏ) — hãy dùng MediaPipe hoặc "
                         "cài `opencv-python-headless<5`.")
        except Exception as exc:  # noqa: BLE001
            notes.append(f"OpenCV gặp lỗi: {exc}")
        else:
            if coarse is None:
                return Detection("OpenCV Haar (thô)", n_faces=0, notes=notes,
                                 message="Không phát hiện được khuôn mặt chính diện trong ảnh.")
            return Detection("OpenCV Haar (thô)", coarse=coarse, n_faces=coarse["n_faces"], notes=notes,
                             message="Chế độ thô: chỉ đo được vài chỉ số. Cài MediaPipe để có đủ điểm mốc.")

    return Detection("none", notes=notes,
                     message="Chưa có bộ phát hiện khuôn mặt khả dụng. Cài `mediapipe` và tải tệp mô hình "
                             "face_landmarker.task (xem README), hoặc cài `opencv-python-headless<5`.")


def coarse_features(coarse: Optional[dict]) -> Dict[str, Optional[float]]:
    """Chỉ số thô từ Haar: khoảng cách hai mắt/rộng khung mặt, góc đường mắt, vị trí đường mắt."""
    out: Dict[str, Optional[float]] = {"eye_dist_face": None, "roll_deg": None, "eye_line_pos": None}
    if not coarse or len(coarse.get("eyes", [])) < 2:
        return out
    (x1, y1), (x2, y2) = coarse["eyes"][0], coarse["eyes"][1]
    _, fy, fw, fh = coarse["face_box"]
    out["eye_dist_face"] = math.hypot(x2 - x1, y2 - y1) / fw
    out["roll_deg"] = math.degrees(math.atan2(y2 - y1, x2 - x1))
    out["eye_line_pos"] = ((y1 + y2) / 2 - fy) / fh
    return out


# ----------------------------------------------------------------------------
# Vẽ chồng điểm mốc & thống kê màu vùng da – mắt – tóc (minh họa)
# ----------------------------------------------------------------------------
def draw_overlay(img: Image.Image, det: Detection) -> Image.Image:
    out = img.copy().convert("RGB")
    d = ImageDraw.Draw(out)
    r = max(2, int(min(out.size) / 190))
    if det.points:
        lm = det.points
        for a, b in (("face_r", "face_l"), ("jaw_r", "jaw_l"), ("mouth_r", "mouth_l"),
                     ("eye_r_outer", "eye_l_outer"), ("ala_r", "ala_l")):
            if a in lm and b in lm:
                d.line([lm[a], lm[b]], fill="#5B7C8D", width=max(1, r // 2))
        if "forehead_top" in lm and "chin" in lm:
            d.line([lm["forehead_top"], lm["chin"]], fill="#52605B", width=max(1, r // 2))
        for q in lm.values():
            d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill="#B5835A", outline="#F4F6F4")
    elif det.coarse:
        x, y, w, h = det.coarse["face_box"]
        d.rectangle([x, y, x + w, y + h], outline="#3D6B5E", width=max(2, r))
        for ex, ey in det.coarse.get("eyes", []):
            d.ellipse([ex - 2 * r, ey - 2 * r, ex + 2 * r, ey + 2 * r], outline="#B5835A", width=max(2, r))
    return out


def _patch(img: np.ndarray, cx: float, cy: float, half: float) -> Optional[np.ndarray]:
    h, w = img.shape[:2]
    x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
    y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    return img[y0:y1, x0:x1].reshape(-1, 3).astype(float)


def _summarize(chunks: List[Optional[np.ndarray]]) -> Optional[dict]:
    chunks = [c for c in chunks if c is not None]
    if not chunks:
        return None
    rgb = np.median(np.vstack(chunks), axis=0)
    lum = float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255 * 100
    return {"rgb": tuple(int(round(v)) for v in rgb), "lum": round(lum, 1)}


def color_regions(image_rgb: np.ndarray, det: Detection) -> Dict[str, Optional[dict]]:
    """Màu trung vị và độ sáng (0–100) của vùng da (má), mắt (mống mắt) và tóc (sát trán).

    Chỉ để minh họa khái niệm sắc tố/melanin: độ sáng phụ thuộc ánh sáng, máy ảnh và màu da
    tự nhiên của từng người, nên KHÔNG dùng để suy ra bất kỳ bệnh nào.
    """
    regions: Dict[str, Optional[dict]] = {"skin": None, "eye": None, "hair": None}
    img = np.ascontiguousarray(image_rgb)
    if det.points:
        P = det.points
        need = ("face_r", "face_l", "forehead_top", "chin", "eye_r_inner", "eye_r_outer", "eye_l_inner",
                "eye_l_outer", "eye_r_bottom", "eye_l_bottom", "ala_r", "ala_l")
        if not all(k in P for k in need):
            return regions
        wf = math.dist(P["face_r"], P["face_l"])
        hf = math.dist(P["forehead_top"], P["chin"])
        cheeks = []
        for s, ala in (("r", "ala_r"), ("l", "ala_l")):
            cx = (P[f"eye_{s}_inner"][0] + P[f"eye_{s}_outer"][0]) / 2
            cy = (P[f"eye_{s}_bottom"][1] + P[ala][1]) / 2
            cheeks.append(_patch(img, cx, cy, 0.05 * wf))
        regions["skin"] = _summarize(cheeks)
        eyes = []
        for s in ("r", "l"):
            cx = (P[f"eye_{s}_inner"][0] + P[f"eye_{s}_outer"][0]) / 2
            cy = (P[f"eye_{s}_top"][1] + P[f"eye_{s}_bottom"][1]) / 2
            eyes.append(_patch(img, cx, cy, 0.03 * wf))
        regions["eye"] = _summarize(eyes)
        hx, hy = P["forehead_top"]
        if hy - 0.08 * hf > 0:
            regions["hair"] = _summarize([_patch(img, hx, hy - 0.08 * hf, 0.05 * hf)])
    elif det.coarse:
        x, y, w, h = det.coarse["face_box"]
        regions["skin"] = _summarize([_patch(img, x + w / 2, y + 0.72 * h, 0.1 * w)])
        regions["eye"] = _summarize([_patch(img, ex, ey, 0.04 * w) for ex, ey in det.coarse.get("eyes", [])])
        if y - 0.08 * h > 0:
            regions["hair"] = _summarize([_patch(img, x + w / 2, y - 0.08 * h, 0.08 * w)])
    return regions
