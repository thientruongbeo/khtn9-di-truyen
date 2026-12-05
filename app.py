"""Ứng dụng học tập KHTN 9 (Kết nối tri thức) — Đột biến nhiễm sắc thể & Di truyền học với con người.

Chạy:  streamlit run app.py

Bốn tab:
  1. Tra cứu KHTN 9            — khái niệm, hội chứng/bệnh/tật, sơ đồ bộ NST
  2. Phòng thí nghiệm (mô phỏng) — khuôn mặt SƠ ĐỒ -> điểm mốc -> chỉ số -> «sàng lọc» mô phỏng
  3. Đo hình học từ ảnh        — chỉ ĐO (không chấm điểm hội chứng trên ảnh người thật)
  4. Giới hạn & đạo đức
"""
from __future__ import annotations

import html
from typing import Dict, List, Optional

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

import khtn9_knowledge as K
from screening_model import (FACE_SIGNAL, GROUPS, GROUP_NAMES, GROUP_SHORT, SHIFTS, SIGN_KEYS, SIGN_LABELS,
                             TYPICAL, FACE_KEYS, band, group_means, ppv_example, sample_face_params, train_model)
from vision_features import (FEATURE_INFO, MODEL_URL, Detection, backend_status, coarse_features, color_regions,
                             compute_features, detect_landmarks, draw_overlay, quality_warnings)
from visuals import PARAM_SPECS, FaceParams, build_face, render_face, render_karyotype

st.set_page_config(page_title="Di truyền và hình thái — KHTN 9", page_icon="🧬", layout="wide")

GROUP_COLORS = {"typical": "#A9B8B0", "down": "#3D6B5E", "turner": "#8C7A6B", "cri_du_chat": "#5B7C8D"}
PARAM_KEYS = list(PARAM_SPECS.keys())  # 8 tham số khuôn mặt + asym

CSS = """
<style>
:root{--bg:#F4F6F4;--card:#FFFFFF;--card2:#EBF0EC;--line:#D5DDD7;--text:#1E2926;--muted:#52605B;
--primary:#3D6B5E;--sand:#8C7A6B;--slate:#5B7C8D;--amber:#B5835A;--amber-ink:#6E4E2E;--amber-bg:#F6EFE7;}
.stApp{background:var(--bg);color:var(--text)}
.block-container{padding-top:2.2rem;padding-bottom:3rem;max-width:1180px}
h1,h2,h3,h4{color:var(--text);letter-spacing:-.01em;font-weight:650}
h1{font-size:1.85rem;margin-bottom:.15rem}
.kt-sub{color:var(--muted);margin:0 0 .6rem}
.stTabs [data-baseweb="tab-list"]{gap:.2rem;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{height:2.7rem;padding:0 1rem;border-radius:10px 10px 0 0;color:var(--muted)}
.stTabs [aria-selected="true"]{color:var(--primary);font-weight:600}
.stTabs [data-baseweb="tab-highlight"]{background-color:var(--primary)}
.stButton>button{border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--text)}
.stButton>button:hover{border-color:var(--primary);color:var(--primary)}
div[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:var(--card)}
div[data-testid="stExpander"] summary{color:var(--text)}
.kt-card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:1rem 1.15rem;margin:.55rem 0}
.kt-card.soft{background:var(--card2)}
.kt-card h4{margin:.1rem 0 .45rem;font-size:1.02rem}
.kt-card p{margin:.3rem 0}
.kt-card ul,.stExpander ul{margin:.2rem 0 .1rem 1.1rem;padding:0}
.kt-card li,.stExpander li{margin:.2rem 0;line-height:1.5}
.kt-sec{margin:.7rem 0 .15rem;font-weight:650;color:var(--primary)}
.kt-note{background:var(--amber-bg);border:1px solid #E6D6C3;border-left:4px solid var(--amber);border-radius:10px;padding:.7rem 1rem;color:var(--amber-ink);margin:.6rem 0;line-height:1.5}
.kt-note ul{margin:.3rem 0 .1rem 1.1rem;padding:0}
.kt-note li{color:var(--amber-ink)}
.kt-chip{display:inline-block;padding:.1rem .6rem;border-radius:999px;font-size:.8rem;border:1px solid var(--line);background:var(--card2);color:var(--muted);margin-right:.35rem}
.kt-chip.primary{background:#E3EDE8;border-color:#C5D8CF;color:var(--primary)}
.kt-chip.amber{background:var(--amber-bg);border-color:#E6D6C3;color:var(--amber-ink)}
.kt-row{display:flex;align-items:center;gap:.8rem;margin:.6rem 0}
.kt-row .lbl{flex:0 0 330px;font-size:.93rem;line-height:1.35}
.kt-bar{flex:1;height:11px;background:#E1E8E3;border-radius:8px;overflow:hidden}
.kt-bar>span{display:block;height:100%;border-radius:8px}
.kt-row .val{flex:0 0 66px;text-align:right;font-variant-numeric:tabular-nums;font-weight:650}
.kt-table{width:100%;border-collapse:collapse;font-size:.92rem}
.kt-table th{text-align:left;color:var(--muted);font-weight:600;padding:.4rem .5rem;border-bottom:1px solid var(--line)}
.kt-table td{padding:.45rem .5rem;border-bottom:1px solid #E6ECE8;vertical-align:top}
.kt-table td.num,.kt-table th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.kt-muted{color:var(--muted);font-size:.9rem}
.kt-z{padding:.05rem .5rem;border-radius:999px;font-size:.82rem}
.kt-z.z0{background:#EDF1EE;color:var(--muted)}
.kt-z.z1{background:#EFE9E3;color:#6E5B4C}
.kt-z.z2{background:var(--amber-bg);color:var(--amber-ink);border:1px solid #E6D6C3}
.kt-swatch{display:inline-block;width:1.1rem;height:1.1rem;border-radius:5px;border:1px solid var(--line);vertical-align:-.2rem;margin-right:.45rem}
@media(max-width:760px){.kt-row{flex-wrap:wrap}.kt-row .lbl{flex-basis:100%}}
</style>
"""


# ----------------------------------------------------------------------------
# Tiện ích HTML
# ----------------------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x), quote=True)


def md(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def ul(items) -> str:
    return "<ul>" + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>"


def card(inner: str, cls: str = "") -> str:
    return f'<div class="kt-card {cls}">{inner}</div>'


def note(inner: str) -> str:
    return f'<div class="kt-note">{inner}</div>'


def chip(text: str, cls: str = "") -> str:
    return f'<span class="kt-chip {cls}">{esc(text)}</span>'


def pct(p: float) -> str:
    if p >= 0.995:
        return "> 99%"
    if p < 0.005:
        return "< 1%"
    return f"{p * 100:.0f}%"


# ----------------------------------------------------------------------------
# Trạng thái phiên và mô hình
# ----------------------------------------------------------------------------
def _put(vals: Dict[str, float]) -> None:
    for k, v in vals.items():
        lo, hi = PARAM_SPECS[k][0], PARAM_SPECS[k][1]
        st.session_state[f"p_{k}"] = float(min(max(v, lo), hi))


def cb_group() -> None:
    _put(group_means(st.session_state["grp"]))
    st.session_state["p_asym"] = 0.0


def cb_random() -> None:
    rng = np.random.default_rng()
    _put(sample_face_params(st.session_state["grp"], rng, float(st.session_state["noise"])))
    st.session_state["p_asym"] = float(rng.uniform(0.0, 0.4))


def init_state() -> None:
    st.session_state.setdefault("grp", "typical")
    st.session_state.setdefault("noise", 1.0)
    if "p_icd_ocd" not in st.session_state:
        cb_group()


@st.cache_resource(show_spinner=False)
def get_model(noise: float):
    return train_model(noise=noise, seed=7, n_per_class=600)


# ----------------------------------------------------------------------------
# Tab 1 — Tra cứu KHTN 9
# ----------------------------------------------------------------------------
def entry_cards(e: dict) -> None:
    gene = e["chromosome"] + e["gene"]
    left = (f'<h4>{esc(e["name"])}</h4><p>{chip(e["category"], "primary")}</p><p>{esc(e["summary"])}</p>'
            f'<div class="kt-sec">Nguyên nhân di truyền</div>{ul(gene)}'
            f'<div class="kt-sec">Biểu hiện hình thái</div>{ul(e["face"])}'
            f'<div class="kt-sec">Biểu hiện khác</div>{ul(e["body"])}')
    md(card(left))
    right = (f'<div class="kt-sec">Cách di truyền</div><p>{esc(e["inheritance"])}</p>'
             f'<div class="kt-sec">Chẩn đoán</div><p>{esc(e["diagnosis"])}</p>'
             f'<div class="kt-sec">Hỗ trợ và chăm sóc</div><p>{esc(e["support"])}</p>')
    md(card(right, "soft"))
    md(note(f"<b>Giới hạn khi nhìn bằng mắt hoặc ảnh:</b> {esc(e['limits'])}"))


def tab_knowledge() -> None:
    st.markdown("### Tra cứu kiến thức KHTN 9")
    st.caption("Biên soạn lại theo tinh thần SGK; hãy đối chiếu số bài và thuật ngữ với SGK bản in hoặc giáo viên.")
    for i, c in enumerate(K.CONCEPTS):
        with st.expander(c["title"], expanded=(i == 1)):
            rows = "".join(f"<li><b>{esc(h)}.</b> {esc(t)}</li>" for h, t in c["items"])
            md(f'<p class="kt-muted">{esc(c["intro"])}</p><ul>{rows}</ul>')

    st.markdown("#### Chọn nhanh một hội chứng, bệnh hoặc tật")
    key = st.radio("Chọn nội dung", K.ENTRY_ORDER, format_func=lambda k: K.ENTRIES[k]["short"],
                   horizontal=True, key="kb_entry", label_visibility="collapsed")
    e = K.ENTRIES[key]
    left, right = st.columns([1.15, 1])
    with left:
        entry_cards(e)
    with right:
        st.image(render_karyotype(e["karyo_case"], "XX"), caption=K.KARYO_CAPTION[e["karyo_case"]])
        md(card(f'<h4>Ký hiệu bộ nhiễm sắc thể</h4><p>{esc(e["karyotype"])}</p>', "soft"))


# ----------------------------------------------------------------------------
# Tab 2 — Phòng thí nghiệm hình thái (mô phỏng)
# ----------------------------------------------------------------------------
def features_table(feats: Dict[str, Optional[float]]) -> str:
    rows = ""
    for k, info in FEATURE_INFO.items():
        v = feats.get(k)
        val = "—" if v is None else f"{v:.{info.decimals}f}{info.unit}"
        typ, zt = "—", "—"
        if info.in_model and v is not None:
            mu, sd = TYPICAL[k]
            z = (v - mu) / sd
            cls = "z0" if abs(z) < 1 else ("z1" if abs(z) < 2 else "z2")
            typ = f"{mu:.{info.decimals}f}{info.unit}"
            zt = f'<span class="kt-z {cls}">{z:+.1f} σ</span>'
        rows += (f'<tr><td><b>{esc(info.label)}</b><br><span class="kt-muted">{esc(info.meaning)}</span></td>'
                 f'<td class="num">{val}</td><td class="num">{typ}</td><td class="num">{zt}</td></tr>')
    return ('<table class="kt-table"><thead><tr><th>Chỉ số</th><th class="num">Giá trị đo</th>'
            '<th class="num">Điển hình (mô phỏng)</th><th class="num">Lệch</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def confusion_table(model) -> str:
    cm = model.metrics["confusion"]
    head = "".join(f'<th class="num">{esc(GROUP_SHORT[g])}</th>' for g in GROUPS)
    body = ""
    for gi, g in enumerate(GROUPS):
        total = sum(cm[gi]) or 1
        cells = ""
        for pj, v in enumerate(cm[gi]):
            share = v / total
            if gi == pj:
                style = f"background:rgba(61,107,94,{0.08 + 0.5 * share:.2f})"
            else:
                style = f"background:rgba(181,131,90,{0.6 * share:.2f})" if share > 0.03 else ""
            cells += f'<td class="num" style="{style}">{share:.0%}</td>'
        body += f"<tr><td><b>{esc(GROUP_SHORT[g])}</b></td>{cells}</tr>"
    return (f'<table class="kt-table"><thead><tr><th>Nhóm thật ↓ / dự đoán →</th>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table>")


def prototype_table() -> str:
    cols = [g for g in GROUPS if g != "typical"]
    head = "".join(f'<th class="num">{esc(GROUP_SHORT[g])}</th>' for g in cols)
    rows = ""
    for k in FACE_KEYS:
        info = FEATURE_INFO[k]
        mu, sd = TYPICAL[k]
        cells = ""
        for g in cols:
            s = SHIFTS[g].get(k, 0.0)
            cells += f'<td class="num">{"—" if s == 0 else f"{s:+.1f} σ"}</td>'
        rows += (f'<tr><td>{esc(info.label)}</td><td class="num">{mu:.{info.decimals}f}{info.unit} '
                 f'± {sd:.{info.decimals}f}</td>{cells}</tr>')
    return ('<table class="kt-table"><thead><tr><th>Chỉ số</th><th class="num">Điển hình (trung bình ± σ)</th>'
            f"{head}</tr></thead><tbody>{rows}</tbody></table>")


def explain_lines(model, feats, signs, target: str) -> str:
    items = model.explain(feats, signs, target, top_k=5)
    out = ""
    for it in items:
        up = it["contrib"] >= 0
        strength = "mạnh" if abs(it["contrib"]) >= 1.5 else ("vừa" if abs(it["contrib"]) >= 0.5 else "nhẹ")
        color = "#3D6B5E" if up else "#B5835A"
        arrow = "▲" if up else "▼"
        effect = "làm tăng" if up else "làm giảm"
        if it["kind"] == "face":
            info = FEATURE_INFO[it["key"]]
            direction = "cao hơn" if it["value"] > it["typical"] else "thấp hơn"
            what = (f"<b>{esc(info.label)}</b> = {it['value']:.{info.decimals}f}{info.unit} "
                    f"({direction} mức điển hình mô phỏng {it['typical']:.{info.decimals}f}{info.unit})")
        else:
            what = f"<b>Dấu hiệu đã đánh dấu:</b> {esc(SIGN_LABELS[it['key']])}"
        out += (f'<li><span style="color:{color}">{arrow}</span> {what} — {effect} mức tương đồng với nhóm '
                f"{esc(GROUP_SHORT[target])} ({strength}).</li>")
    return f"<ul>{out}</ul>"


def render_results(model, feats, signs: List[str]) -> None:
    probs = model.predict(feats, signs)
    order = sorted(GROUPS, key=lambda g: -probs[g])
    top = order[0]

    rows = ""
    for g in order:
        p = probs[g]
        tag = "" if g == "typical" else chip(band(p), "amber" if band(p) == "Cao" else "")
        rows += (f'<div class="kt-row"><div class="lbl"><b>{esc(GROUP_NAMES[g])}</b> {tag}</div>'
                 f'<div class="kt-bar"><span style="width:{max(2.0, p * 100):.1f}%;background:{GROUP_COLORS[g]}"></span></div>'
                 f'<div class="val">{pct(p)}</div></div>')
    md(card(f'<h4>Mức tương đồng với các hồ sơ tham chiếu (mô phỏng)</h4>{rows}'
            '<p class="kt-muted">Bốn mức cộng lại bằng 100% trong thế giới mô phỏng. Đây không phải xác suất mắc bệnh '
            "của bất kỳ ai.</p>"))

    target = max((g for g in GROUPS if g != "typical"), key=lambda g: probs[g])
    level, why = FACE_SIGNAL[target]
    lead = ("Hồ sơ này gần với biến thiên bình thường hơn; đây là các đặc trưng đang kéo về nhóm "
            if top == "typical" else "Các đặc trưng đóng góp nhiều nhất vào nhóm gần nhất — ")
    md(card(f'<h4>Vì sao ra kết quả này?</h4><p class="kt-muted">{esc(lead)}<b>{esc(GROUP_SHORT[target])}</b>:</p>'
            f'{explain_lines(model, feats, signs, target)}'
            f'<p class="kt-muted">▲ làm tăng, ▼ làm giảm mức tương đồng. Tín hiệu từ khuôn mặt đối với nhóm này: '
            f'<b>{esc(level)}</b>. {esc(why)}</p>', "soft"))

    steps = ul(K.NEXT_STEPS["common"])
    md(note(f'<b>Bước tiếp theo nên làm</b>{steps}<p style="margin:.3rem 0 0">{esc(K.NEXT_STEPS[top])}</p>'))

    with st.expander("Vì sao sàng lọc không phải chẩn đoán?"):
        sens, spec = model.metrics["recall"][target], model.metrics["specificity"][target]
        options = ["1/100", "1/500", "1/1000", "1/5000", "1/20000"]
        choice = st.select_slider("Giả sử đặc điểm này gặp ở khoảng… số người", options=options, value="1/1000", key="prev")
        r = ppv_example(sens, spec, 1.0 / int(choice.split("/")[1]))
        md(f"<p>Trong <b>10.000</b> người, khoảng <b>{r['affected']:.0f}</b> người thật sự có đặc điểm này. "
           f"Mô hình mô phỏng cho nhóm {esc(GROUP_SHORT[target])} có độ nhạy {sens:.0%} và độ đặc hiệu {spec:.0%} "
           f"(đo trên dữ liệu mô phỏng).</p>"
           f"<p>Kết quả: phát hiện đúng <b>{r['tp']:.0f}</b> người nhưng cũng báo nhầm <b>{r['fp']:.0f}</b> người không có. "
           f"Trong tất cả những người được báo «tương đồng cao», chỉ khoảng <b>{r['ppv']:.0%}</b> thật sự có đặc điểm.</p>"
           "<p class='kt-muted'>Khi đặc điểm càng hiếm, phần lớn kết quả dương tính càng là dương tính giả. Vì vậy sàng lọc "
           "chỉ là lý do để làm xét nghiệm xác định (karyotype), không phải kết luận.</p>")

    with st.expander("Chất lượng mô hình trên dữ liệu mô phỏng"):
        m = model.metrics
        md(f"<p>Bộ huấn luyện: <b>{esc(model.backend)}</b>. Độ chính xác chỉ dùng nét mặt: <b>{m['accuracy']:.0%}</b> "
           f"(trên {m['n_test']} mẫu mô phỏng giữ lại). Tăng «mức biến thiên cá thể» ở trên để thấy các nhóm chồng lấn "
           "nhiều hơn và độ chính xác giảm.</p>" + confusion_table(model) +
           "<p class='kt-muted'>Mỗi hàng là nhóm thật; ô tô xanh là nhận đúng, ô tô hổ phách là hay bị nhầm. "
           "Dữ liệu thật còn nhiễu hơn nhiều so với mô phỏng này.</p>")

    with st.expander("Hồ sơ tham chiếu mô phỏng được định nghĩa thế nào?"):
        md("<p>Mỗi hồ sơ là một <b>dịch chuyển (đơn vị σ)</b> so với hình thái điển hình mô phỏng, chỉ mô tả hướng thay đổi "
           "theo mô tả định tính trong tài liệu. Độ lớn là giá trị giảng dạy, không đo từ người thật.</p>" + prototype_table() +
           "<p class='kt-muted'>Tần suất của các «dấu hiệu quan sát khác» cũng là giá trị minh họa, không phải số liệu dịch tễ.</p>")


def tab_lab() -> None:
    st.markdown("### Phòng thí nghiệm hình thái (mô phỏng)")
    md(card("<b>Quy trình:</b> tham số hình thái → khuôn mặt sơ đồ → điểm mốc → chỉ số tỉ lệ → mô hình mô phỏng → mức "
            "tương đồng với các hồ sơ tham chiếu. Khuôn mặt ở đây là <b>sơ đồ vẽ từ tham số</b>, không phải ảnh người thật.",
            "soft"))

    left, right = st.columns([1.05, 1])
    with left:
        st.radio("Hồ sơ mô phỏng", list(GROUPS), format_func=lambda g: GROUP_NAMES[g], key="grp", on_change=cb_group)
        b1, b2 = st.columns(2)
        b1.button("Đặt về hồ sơ trung bình", on_click=cb_group)
        b2.button("Tạo hồ sơ ngẫu nhiên", on_click=cb_random)
        st.slider("Mức biến thiên cá thể (× σ)", 0.5, 2.5, step=0.1, key="noise",
                  help="Càng lớn, các nhóm càng chồng lấn: hồ sơ ngẫu nhiên đa dạng hơn và mô hình khó phân biệt hơn.")
        with st.expander("Tinh chỉnh tham số hình thái", expanded=True):
            for k in PARAM_KEYS:
                lo, hi, step, _, fmt = PARAM_SPECS[k]
                label = "Độ lệch trục mặt (mô phỏng)" if k == "asym" else FEATURE_INFO[k].label
                st.slider(label, lo, hi, step=step, format=fmt, key=f"p_{k}")
        st.markdown("**Dấu hiệu quan sát khác** (không đo được từ khuôn mặt)")
        c1, c2 = st.columns(2)
        for i, s in enumerate(SIGN_KEYS):
            (c1 if i % 2 == 0 else c2).checkbox(SIGN_LABELS[s], key=f"s_{s}")
        st.caption("Với hội chứng Turner, dấu hiệu chính nằm ngoài khuôn mặt: thử đánh dấu «Tầm vóc thấp», «Cổ ngắn» "
                   "và xem tín hiệu thay đổi thế nào.")

    face = build_face(FaceParams(**{k: st.session_state[f"p_{k}"] for k in PARAM_KEYS}))
    with right:
        show = st.checkbox("Hiện điểm mốc và đường đo", value=True, key="overlay")
        st.image(render_face(face, overlay=show), caption="Khuôn mặt sơ đồ — không phải ảnh người thật")

    feats = compute_features(face.landmarks)
    signs = [s for s in SIGN_KEYS if st.session_state.get(f"s_{s}")]
    model = get_model(round(float(st.session_state["noise"]), 1))

    md(card("<h4>Chỉ số hình thái đo được từ điểm mốc</h4>" + features_table(feats) +
            '<p class="kt-muted">«Lệch» là khoảng cách so với hình thái điển hình mô phỏng, tính bằng độ lệch chuẩn σ. '
            "Độ lệch trục mặt chỉ để minh họa, không dùng để chấm điểm.</p>"))
    render_results(model, feats, signs)


# ----------------------------------------------------------------------------
# Tab 3 — Đo hình học từ ảnh (chỉ đo)
# ----------------------------------------------------------------------------
def load_image(file) -> Optional[Image.Image]:
    try:
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        img.thumbnail((1280, 1280))
        return img
    except Exception:  # noqa: BLE001
        return None


def measurement_table(feats: Dict[str, Optional[float]]) -> str:
    rows = ""
    for k, info in FEATURE_INFO.items():
        v = feats.get(k)
        val = "—" if v is None else f"{v:.{info.decimals}f}{info.unit}"
        rows += (f'<tr><td><b>{esc(info.label)}</b><br><span class="kt-muted">{esc(info.meaning)}</span></td>'
                 f'<td class="num">{val}</td></tr>')
    return f'<table class="kt-table"><thead><tr><th>Chỉ số</th><th class="num">Giá trị đo</th></tr></thead><tbody>{rows}</tbody></table>'


def coarse_table(cf: Dict[str, Optional[float]]) -> str:
    spec = [("eye_dist_face", "Khoảng cách hai mắt ÷ bề rộng khung mặt", 3, ""),
            ("roll_deg", "Góc nghiêng của đường nối hai mắt", 1, "°"),
            ("eye_line_pos", "Vị trí đường mắt trong khung mặt (0 = trên, 1 = dưới)", 2, "")]
    rows = "".join(f'<tr><td>{esc(lbl)}</td><td class="num">{"—" if cf[k] is None else f"{cf[k]:.{d}f}{u}"}</td></tr>'
                   for k, lbl, d, u in spec)
    return f'<table class="kt-table"><thead><tr><th>Chỉ số (thô)</th><th class="num">Giá trị</th></tr></thead><tbody>{rows}</tbody></table>'


def colors_html(regs: Dict[str, Optional[dict]]) -> str:
    names = {"skin": "Vùng da (má)", "eye": "Vùng mắt (mống mắt)", "hair": "Vùng tóc (sát trán)"}
    rows = ""
    for k, label in names.items():
        r = regs.get(k)
        if r is None:
            rows += f"<tr><td>{esc(label)}</td><td class='num'>không đo được</td></tr>"
        else:
            r_, g_, b_ = r["rgb"]
            rows += (f'<tr><td><span class="kt-swatch" style="background:rgb({r_},{g_},{b_})"></span>{esc(label)}</td>'
                     f'<td class="num">độ sáng {r["lum"]:.0f}/100</td></tr>')
    return (f'<table class="kt-table"><thead><tr><th>Vùng</th><th class="num">Kết quả</th></tr></thead><tbody>{rows}</tbody></table>'
            '<p class="kt-muted">Minh họa khái niệm sắc tố (melanin): độ sáng phụ thuộc ánh sáng, máy ảnh và màu da tự nhiên '
            "của mỗi người, nên không dùng để suy ra bất kỳ bệnh nào (kể cả bạch tạng).</p>")


def install_help() -> None:
    s = backend_status()

    def flag(ok: bool) -> str:
        return chip("có" if ok else "chưa có", "primary" if ok else "amber")

    with st.expander("Cài bộ phát hiện khuôn mặt (tùy chọn)"):
        md(f"<p>MediaPipe: {flag(s['mediapipe'])} Mô hình face_landmarker.task: {flag(s['landmarker_model'])} "
           f"OpenCV: {flag(s['opencv'])} Haar cascade: {flag(s['haar'])}</p>"
           "<p class='kt-muted'>Không cài gì thì ứng dụng vẫn chạy đầy đủ ở chế độ mô phỏng và ảnh mẫu. Để đo ảnh thật, "
           "cài MediaPipe rồi tải tệp mô hình đặt vào thư mục <b>models/</b>.</p>")
        st.code("pip install mediapipe\n"
                "mkdir models\n"
                f"curl -L -o models/face_landmarker.task \"{MODEL_URL}\"", language="bash")
        st.caption("Phương án nhẹ hơn nhưng thô hơn: pip install \"opencv-python-headless<5\" (OpenCV 5 không còn kèm Haar cascade).")


def show_measurement(img: Image.Image, det: Detection, arr: Optional[np.ndarray], demo: bool) -> None:
    c1, c2 = st.columns([1, 1.1])
    with c1:
        annotated = img if demo else draw_overlay(img, det)
        st.image(annotated, caption="Ảnh mẫu sơ đồ với điểm mốc" if demo else "Ảnh đã xử lý (điểm mốc vẽ chồng)")
    with c2:
        md(f'<p>Bộ phát hiện: {chip(det.backend, "primary")}</p>')
        if det.message:
            md(note(esc(det.message)))
        for n in det.notes:
            st.caption(n)
        if det.points:
            for w in quality_warnings(det.points):
                md(note(esc(w)))
            md(card("<h4>Chỉ số hình học</h4>" + measurement_table(compute_features(det.points))))
        elif det.coarse:
            md(card("<h4>Chỉ số thô</h4>" + coarse_table(coarse_features(det.coarse))))
    if arr is not None and (det.points or det.coarse):
        md(card("<h4>Độ sáng vùng da – mắt – tóc</h4>" + colors_html(color_regions(arr, det)), "soft"))


def tab_measure() -> None:
    st.markdown("### Đo hình học khuôn mặt từ ảnh")
    md(card("Tab này <b>chỉ đo</b> các tỉ lệ hình học của khuôn mặt. Nó <b>không</b> chấm điểm hội chứng hay bệnh nào trên "
            "ảnh người thật — lý do xem ở tab «Giới hạn và đạo đức». Chấm điểm «sàng lọc» chỉ chạy trên hồ sơ mô phỏng "
            "ở phòng thí nghiệm.", "soft"))
    src = st.radio("Nguồn ảnh", ["Ảnh mẫu mô phỏng", "Tải ảnh lên", "Chụp bằng camera"], horizontal=True, key="m_src")

    if src == "Ảnh mẫu mô phỏng":
        c1, c2 = st.columns(2)
        g = c1.selectbox("Hồ sơ mẫu", list(GROUPS), format_func=lambda x: GROUP_NAMES[x], key="m_group")
        seed = int(c2.number_input("Hạt giống ngẫu nhiên", min_value=0, max_value=9999, value=7, step=1, key="m_seed"))
        rng = np.random.default_rng(seed)
        face = build_face(FaceParams(**sample_face_params(g, rng, 1.0), asym=float(rng.uniform(0, 0.4))))
        det = Detection("Điểm mốc mô phỏng (không cần bộ phát hiện)", points=face.landmarks, n_faces=1)
        show_measurement(render_face(face, overlay=True), det, None, demo=True)
        install_help()
        return

    consent = st.checkbox("Tôi xác nhận ảnh là của chính mình hoặc của người đã đồng ý, và tôi không tải ảnh trẻ em khi "
                          "chưa có sự đồng ý của người giám hộ.", key="consent")
    md('<p class="kt-muted">Ảnh chỉ được xử lý trong bộ nhớ trên máy của bạn: không lưu và không gửi đi đâu.</p>')
    install_help()
    if not consent:
        st.info("Hãy xác nhận ở trên để bật tải ảnh.")
        return

    if src == "Tải ảnh lên":
        file = st.file_uploader("Chọn ảnh chính diện (JPG hoặc PNG)", type=["jpg", "jpeg", "png"], key="m_up")
    else:
        file = st.camera_input("Chụp ảnh chính diện, đủ sáng", key="m_cam")
    if file is None:
        return
    img = load_image(file)
    if img is None:
        st.error("Không đọc được ảnh này. Hãy thử tệp JPG hoặc PNG khác.")
        return
    arr = np.asarray(img)
    det = detect_landmarks(arr)
    show_measurement(img, det, arr, demo=False)


# ----------------------------------------------------------------------------
# Tab 4 — Giới hạn & đạo đức
# ----------------------------------------------------------------------------
def tab_about() -> None:
    st.markdown("### Giới hạn và đạo đức")
    for sec in K.ABOUT_SECTIONS:
        md(card(f'<h4>{esc(sec["title"])}</h4>{ul(sec["items"])}'))
    md(note(esc(K.DISCLAIMER_LONG)))


def header() -> None:
    md('<h1>Đột biến nhiễm sắc thể và di truyền người</h1>'
       '<p class="kt-sub">KHTN 9 – Kết nối tri thức · Bài 46 và Bài 47: tra cứu, đo hình học khuôn mặt và mô phỏng sàng lọc</p>')
    md(note(esc(K.DISCLAIMER_SHORT)))


def main() -> None:
    md(CSS)
    init_state()
    header()
    t1, t2, t3, t4 = st.tabs(["Tra cứu KHTN 9", "Phòng thí nghiệm (mô phỏng)", "Đo hình học từ ảnh", "Giới hạn và đạo đức"])
    with t1:
        tab_knowledge()
    with t2:
        tab_lab()
    with t3:
        tab_measure()
    with t4:
        tab_about()


if __name__ == "__main__":
    main()
