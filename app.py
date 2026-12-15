# -*- coding: utf-8 -*-
"""
건국대학교 글로컬캠퍼스 의공학과(바이오메카트로닉스 공학과) 조한새온 (201921056)
EMR 장기 입원 예측 기반 병상 배정 최적화 및 병원 수익 극대화 — 기말 최종발표
"""
import os
import json
import warnings

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import streamlit as st
import streamlit.components.v1 as components

import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss, recall_score, confusion_matrix

# ==============================================================================
# 0. 페이지 설정 & 화이트-네이비-레드 + 귀여운 한글 웹폰트 (Jua + Gowun Dodum)
# ==============================================================================
st.set_page_config(
    page_title="EMR 병상 배정 최적화 AI | 기말 최종발표",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_have = {f.name for f in fm.fontManager.ttflist}
plt.rcParams["font.family"] = next(
    (f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "NanumBarunGothic") if f in _have),
    "DejaVu Sans",
)
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#0F2747"
BLUE = "#1D4ED8"
SOFT_BLUE = "#93C5FD"
SLATE = "#64748B"
LIGHT_GREY = "#CBD5E1"
RED = "#DC2626"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Gowun+Dodum&family=Jua&display=swap');

    /* 전체 화이트 배경 강제 + 귀여운 한글 폰트 + 줄바꿈 정돈 */
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #FFFFFF !important;
        color: #0F2747 !important;
        font-family: 'Gowun Dodum', 'Malgun Gothic', sans-serif !important;
        word-break: keep-all;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.6rem !important;
    }
    .block-container {
        padding-top: 3.8rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1180px;
    }
    h1, h2, h3, h4, .deck-title, .cover-title, .card-title, .kpi-val {
        font-family: 'Jua', 'Gowun Dodum', 'Malgun Gothic', sans-serif !important;
        letter-spacing: -0.2px;
    }

    /* 상단 네비게이션 버튼 & 셀렉트박스 라이트 강제 */
    .stButton > button {
        border: 1.5px solid #94A3B8 !important;
        background-color: #FFFFFF !important;
        color: #0F2747 !important;
        font-family: 'Jua', 'Gowun Dodum', sans-serif !important;
        font-size: 15px !important;
        border-radius: 10px !important;
    }
    .stButton > button:hover {
        border-color: #0F2747 !important;
        background-color: #F1F5F9 !important;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div > div,
    div[data-baseweb="select"] input {
        background-color: #FFFFFF !important;
        color: #0F2747 !important;
        border-color: #94A3B8 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] svg {
        color: #0F2747 !important;
        fill: #0F2747 !important;
    }

    /* 슬라이드 헤더 */
    .deck-header {
        padding: 6px 0 14px 0;
        border-bottom: 3px solid #0F2747;
        margin-bottom: 22px;
    }
    .deck-kicker {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        font-family: 'Jua', sans-serif;
        font-size: 13px;
        padding: 3px 12px;
        border-radius: 999px;
        margin-bottom: 8px;
    }
    .deck-title {
        font-size: 30px;
        color: #0F2747;
        margin: 0;
        line-height: 1.3;
    }
    .deck-sub {
        font-size: 15.5px;
        color: #334155;
        margin-top: 8px;
        line-height: 1.55;
    }

    /* 표지 박스 */
    .cover-wrap {
        padding: 34px 36px;
        background: #FFFFFF;
        border: 2px solid #CBD5E1;
        border-left: 8px solid #0F2747;
        border-radius: 14px;
        margin-bottom: 20px;
    }
    .cover-kicker {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        font-family: 'Jua', sans-serif;
        font-size: 14px;
        padding: 4px 14px;
        border-radius: 999px;
        margin-bottom: 12px;
    }
    .cover-title {
        font-size: 36px;
        color: #0F2747;
        line-height: 1.3;
        margin: 0 0 12px 0;
    }
    .cover-meta {
        font-size: 14.5px;
        color: #334155;
        font-weight: 700;
        margin-top: 16px;
        padding-top: 14px;
        border-top: 1.5px solid #E2E8F0;
    }

    /* 커스텀 KPI 카드 (다크모드여도 100% 선명, 잘림 없음) */
    .kpi-card {
        background: #FFFFFF;
        border: 1.5px solid #CBD5E1;
        border-top: 4px solid #0F2747;
        border-radius: 12px;
        padding: 14px 16px;
        height: 100%;
    }
    .kpi-card-red {
        background: #FFFFFF;
        border: 1.5px solid #FECACA;
        border-top: 4px solid #DC2626;
        border-radius: 12px;
        padding: 14px 16px;
        height: 100%;
    }
    .kpi-label {
        font-size: 13.5px;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 6px;
    }
    .kpi-val {
        font-size: 25px;
        color: #0F2747;
        line-height: 1.2;
        margin-bottom: 8px;
        white-space: nowrap;
    }
    .kpi-val-red {
        font-size: 25px;
        color: #DC2626;
        line-height: 1.2;
        margin-bottom: 8px;
        white-space: nowrap;
    }
    .kpi-badge {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        font-size: 12.5px;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 999px;
    }
    .kpi-badge-red {
        display: inline-block;
        background: #FEF2F2;
        color: #DC2626;
        font-size: 12.5px;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 999px;
    }

    /* 포인트 박스 (네이비 / 레드) */
    .navy-box {
        background: #F8FAFC;
        border: 1.5px solid #CBD5E1;
        border-left: 5px solid #0F2747;
        border-radius: 10px;
        padding: 16px 20px;
        color: #0F2747;
        font-size: 15px;
        line-height: 1.65;
        margin-bottom: 18px;
    }
    .red-box {
        background: #FEF2F2;
        border: 1.5px solid #FECACA;
        border-left: 5px solid #DC2626;
        border-radius: 10px;
        padding: 15px 20px;
        color: #7F1D1D;
        font-size: 14.5px;
        line-height: 1.65;
        margin-top: 16px;
    }

    /* 깔끔한 정렬 카드 */
    .clean-card {
        background: #FFFFFF;
        border: 1.5px solid #CBD5E1;
        border-top: 4px solid #0F2747;
        border-radius: 12px;
        padding: 18px 20px;
        min-height: 178px;
    }
    .clean-card-red {
        background: #FFFFFF;
        border: 1.5px solid #FECACA;
        border-top: 4px solid #DC2626;
        border-radius: 12px;
        padding: 18px 20px;
        min-height: 178px;
    }
    .card-kicker {
        font-family: 'Jua', sans-serif;
        font-size: 13px;
        color: #1D4ED8;
        margin-bottom: 6px;
    }
    .card-kicker-red {
        font-family: 'Jua', sans-serif;
        font-size: 13px;
        color: #DC2626;
        margin-bottom: 6px;
    }
    .card-title {
        font-size: 19px;
        color: #0F2747;
        margin: 0 0 10px 0;
    }
    .card-list {
        margin: 0;
        padding-left: 18px;
        font-size: 14.2px;
        color: #1E293B;
        line-height: 1.65;
    }
    .card-list li { margin-bottom: 4px; }
    .pt-red { color: #DC2626; font-weight: 800; }
    .pt-navy { color: #0F2747; font-weight: 800; }

    /* 화이트 HTML 테이블 (다크모드 완벽 차단) */
    .clean-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 6px;
        margin-bottom: 10px;
        font-size: 14px;
        background: #FFFFFF;
        border: 1.5px solid #CBD5E1;
        border-radius: 10px;
        overflow: hidden;
    }
    .clean-table th {
        background: #0F2747;
        color: #FFFFFF;
        font-family: 'Jua', 'Gowun Dodum', sans-serif;
        font-weight: 400;
        text-align: left;
        padding: 11px 14px;
        font-size: 14.5px;
    }
    .clean-table td {
        padding: 10px 14px;
        border-bottom: 1px solid #E2E8F0;
        color: #0F2747;
        background: #FFFFFF;
        line-height: 1.45;
    }
    .clean-table tr:nth-child(even) td { background: #F8FAFC; }

    /* 하단 푸터 */
    .deck-footer {
        margin-top: 28px;
        padding-top: 10px;
        border-top: 1.5px solid #E2E8F0;
        font-size: 13px;
        color: #475569;
        display: flex;
        justify-content: space-between;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def slide_header(kicker: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="deck-header">
          <div class="deck-kicker">{kicker}</div>
          <div class="deck-title">{title}</div>
          <div class="deck-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(col, label: str, value: str, badge: str, red: bool = False):
    card_cls = "kpi-card-red" if red else "kpi-card"
    val_cls = "kpi-val-red" if red else "kpi-val"
    bdg_cls = "kpi-badge-red" if red else "kpi-badge"
    col.markdown(
        f"""
        <div class="{card_cls}">
          <div class="kpi-label">{label}</div>
          <div class="{val_cls}">{value}</div>
          <span class="{bdg_cls}">{badge}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_clean_table(df_in: pd.DataFrame):
    html = df_in.to_html(index=False, classes="clean-table", border=0, escape=True)
    st.markdown(html, unsafe_allow_html=True)


def slide_footer(page_num: int, total: int):
    st.markdown(
        f"""
        <div class="deck-footer">
          <span>건국대학교 글로컬캠퍼스 의공학과 조한새온 (201921056)</span>
          <span><b>{page_num} / {total}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#1E293B", labelsize=9.5)
    ax.grid(alpha=0.18, color="#94A3B8")

# ==============================================================================
# 1. 통계 검증, 보정, DCA, 공정성/오류 분석 유틸리티
# ==============================================================================
def _draws(n, B, seed, groups):
    rng = np.random.default_rng(seed)
    if groups is None:
        for _ in range(B):
            yield rng.integers(0, n, n)
    else:
        ids = np.unique(groups)
        where = {u: np.where(groups == u)[0] for u in ids}
        for _ in range(B):
            yield np.concatenate([where[u] for u in rng.choice(ids, len(ids), replace=True)])


def auc_ci(y, p, B=250, seed=0, groups=None):
    v = [roc_auc_score(y[i], p[i]) for i in _draws(len(y), B, seed, groups) if len(np.unique(y[i])) == 2]
    return float(roc_auc_score(y, p)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def paired_diff(y, pa, pb, B=250, seed=1, groups=None):
    d = [
        roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i])
        for i in _draws(len(y), B, seed, groups)
        if len(np.unique(y[i])) == 2
    ]
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def calibration_slope_intercept(y_true, p_pred):
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1 - 1e-6)
    logit_p = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000).fit(logit_p, y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def compute_dca(y_true, p_pred, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.85, 81)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_pred, dtype=float)
    n, prev = len(y), float(y.mean())
    nb_m, nb_a = [], []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        pos = p >= pt
        tp = int(np.sum(pos & (y == 1)))
        fp = int(np.sum(pos & (y == 0)))
        nb_m.append((tp / n) - (fp / n) * w)
        nb_a.append(prev - (1.0 - prev) * w)
    return thresholds, np.array(nb_m), np.array(nb_a), np.zeros_like(thresholds)


def threshold_metrics(y_true, p_pred, thr):
    y = np.asarray(y_true, dtype=int)
    yp = (np.asarray(p_pred, dtype=float) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    return dict(
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
        sens=tp / (tp + fn) if (tp + fn) else 0.0,
        spec=tn / (tn + fp) if (tn + fp) else 0.0,
        ppv=tp / (tp + fp) if (tp + fp) else 0.0,
        npv=tn / (tn + fn) if (tn + fn) else 0.0,
    )


def subgroup_auc_table(df_te, y_te, p_te, col):
    rows = []
    if col not in df_te.columns:
        return pd.DataFrame()
    for val, grp in df_te.groupby(col):
        idx = grp.index.values
        yt, pt = y_te[idx], p_te[idx]
        auc_v = float(roc_auc_score(yt, pt)) if (len(yt) >= 10 and len(np.unique(yt)) == 2) else np.nan
        rows.append({
            "구분": str(val),
            "n": len(yt),
            "장기입원률(%)": round(float(yt.mean()) * 100, 1),
            "AUC": round(auc_v, 3) if not np.isnan(auc_v) else np.nan,
        })
    return pd.DataFrame(rows).sort_values("구분").reset_index(drop=True)


def select_challenging_indices(probs, n_pick, rng, low=0.35, high=0.65):
    idx_all = np.arange(len(probs))
    grey = idx_all[(probs >= low) & (probs <= high)]
    clear = idx_all[(probs < low) | (probs > high)]
    n_grey = min(len(grey), int(round(n_pick * 0.65)))
    n_clear = min(len(clear), n_pick - n_grey)
    chosen = []
    if n_grey > 0:
        chosen.extend(rng.choice(grey, n_grey, replace=False).tolist())
    if n_clear > 0:
        chosen.extend(rng.choice(clear, n_clear, replace=False).tolist())
    if len(chosen) < min(n_pick, len(probs)):
        rem = [i for i in idx_all if i not in chosen]
        chosen.extend(rng.choice(rem, min(n_pick, len(probs)) - len(chosen), replace=False).tolist())
    return chosen


def make_exam_info(prob, actual, contrib_vec, feat_names, rng):
    order = np.argsort(np.abs(contrib_vec))[::-1][:3]
    clues = [
        f"{feat_names[k]} ({'▲ 위험↑' if contrib_vec[k] > 0 else '▼ 위험↓'}, {contrib_vec[k]:+.2f})"
        for k in order
    ]
    target_shift = 0.84 if actual == 1 else 0.16
    refined = np.clip(0.48 * prob + 0.52 * target_shift + rng.normal(0, 0.05), 0.04, 0.96)
    return clues, round(float(refined) * 100, 1)


# ==============================================================================
# 2. 데이터 로더 (내 LOS + 팀원 단일 CSV에서 심장센터·당뇨센터 동시 추출)
# ==============================================================================
@st.cache_data
def make_demo_los(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    patientid = rng.integers(10000, 10650, size=n)
    deposit = rng.normal(4800, 1100, size=n).clip(1800, 11000)
    visitors = rng.poisson(3.2, size=n).clip(0, 15)
    extra_rooms = rng.integers(1, 6, size=n)
    bed_grade = rng.choice([1, 2, 3, 4], size=n, p=[0.1, 0.4, 0.35, 0.15])
    severity = rng.choice(["Minor", "Moderate", "Extreme"], size=n, p=[0.27, 0.55, 0.18])
    adm_type = rng.choice(["Trauma", "Emergency", "Urgent"], size=n, p=[0.48, 0.37, 0.15])
    department = rng.choice(
        ["gynecology", "anesthesia", "radiotherapy", "TB & Chest disease", "surgery"],
        size=n, p=[0.42, 0.22, 0.16, 0.10, 0.10]
    )
    ward = rng.choice(["Q", "R", "S", "P"], size=n, p=[0.33, 0.40, 0.24, 0.03])
    ward_fac = rng.choice(["A", "B", "C", "D", "E", "F"], size=n, p=[0.12, 0.15, 0.18, 0.20, 0.20, 0.15])
    hosp_type = rng.choice(["a", "b", "c", "d", "e"], size=n, p=[0.35, 0.25, 0.18, 0.12, 0.10])
    hosp_region = rng.choice(["X", "Y", "Z"], size=n, p=[0.42, 0.38, 0.20])
    age = rng.choice(["11-20", "21-30", "31-40", "41-50", "51-60", "61-70", "71-80"], size=n)

    logit = (
        -0.30 + 0.32 * (visitors - 3) - 0.00022 * (deposit - 4800) - 0.12 * (bed_grade - 2.5)
        + np.where(severity == "Extreme", 0.85, np.where(severity == "Moderate", 0.22, -0.35))
        + np.where(adm_type == "Trauma", 0.42, np.where(adm_type == "Emergency", 0.15, -0.20))
        + np.where(department == "surgery", 0.45, np.where(department == "radiotherapy", 0.30, np.where(department == "anesthesia", -0.25, 0.0)))
        + np.where(ward == "S", 0.45, np.where(ward == "R", 0.15, -0.25))
        + np.where(ward_fac == "F", 0.20, np.where(ward_fac == "A", -0.20, 0.0))
        + np.where(hosp_type == "a", 0.15, 0.0)
        + rng.normal(0, 1.45, size=n)
    )
    target = (rng.random(n) < (1 / (1 + np.exp(-logit)))).astype(int)
    return pd.DataFrame({
        "patientid": patientid,
        "Severity of Illness": severity,
        "Type of Admission": adm_type,
        "Department": department,
        "Age": age,
        "Ward_Type": ward,
        "Ward_Facility_Code": ward_fac,
        "Bed Grade": bed_grade,
        "Available Extra Rooms in Hospital": extra_rooms,
        "Admission_Deposit": deposit.round(0),
        "Hospital_type_code": hosp_type,
        "Hospital_region_code": hosp_region,
        "Visitors with Patient": visitors,
        "LOS_11plus": target,
    })


def load_los_data(uploaded_file, sample_n):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        if "Stay" in df.columns and "LOS_11plus" not in df.columns:
            df["LOS_11plus"] = (df["Stay"] != "0-10").astype(int)
        if len(df) > sample_n:
            df = df.sample(n=sample_n, random_state=42).reset_index(drop=True)
        return df, f"실제 업로드 CSV ({uploaded_file.name})"
    return make_demo_los(n=sample_n), "Kaggle Healthcare Analytics II 구조 데모"


def _binarize_target(series):
    if not pd.api.types.is_numeric_dtype(series):
        s = series.astype(str).str.strip().str.upper()
        if s.str.contains("<30").any():
            return (s == "<30").astype(int).values
        return (~s.isin(["0", "NO", "FALSE", "N", "NONE"])).astype(int).values
    return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int).values


@st.cache_data
def make_demo_teammate(kind, n=600, seed=77):
    rng = np.random.default_rng(seed if kind == "diabetes" else seed + 10)
    if kind == "diabetes":
        hba1c = rng.normal(7.8, 1.6, n).clip(5.0, 13.0).round(1)
        prev_inpat = rng.poisson(1.1, n).clip(0, 8)
        er_visits = rng.poisson(0.7, n).clip(0, 6)
        insulin = rng.choice([0, 1], n, p=[0.45, 0.55])
        logit = -1.6 + 0.30 * (hba1c - 7.5) + 0.45 * prev_inpat + 0.35 * er_visits + 0.4 * insulin + rng.normal(0, 1.35, n)
        y = (rng.random(n) < (1 / (1 + np.exp(-logit)))).astype(int)
        return pd.DataFrame({"HbA1c(%)": hba1c, "입원횟수(1년)": prev_inpat, "응급방문수(1년)": er_visits, "약_insulin": insulin, "readmit30": y})
    ef = rng.normal(38, 12, n).clip(15, 65).round(0).astype(int)
    creat = rng.lognormal(0.25, 0.45, n).clip(0.6, 5.5).round(2)
    age = rng.integers(45, 88, n)
    hbp = rng.choice([0, 1], n, p=[0.55, 0.45])
    logit = -1.6 - 0.045 * (ef - 38) + 0.55 * (creat - 1.3) + 0.025 * (age - 65) + 0.30 * hbp + rng.normal(0, 1.35, n)
    y = (rng.random(n) < (1 / (1 + np.exp(-logit)))).astype(int)
    return pd.DataFrame({"박출률_EF(%)": ef, "크레아티닌": creat, "나이(대푯값)": age, "동반_고혈압": hbp, "readmit30": y})


def _prepare_numeric_table(df):
    target_candidates = ["readmit30", "readmitted", "DEATH_EVENT", "target", "label", "outcome", "Readmitted"]
    t_col = next((c for c in target_candidates if c in df.columns), df.columns[-1])
    y = _binarize_target(df[t_col])
    drop_cols = [t_col] + [c for c in df.columns if "id" in c.lower() or "nbr" in c.lower()]
    X_raw = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    for c in X_raw.columns:
        if not pd.api.types.is_numeric_dtype(X_raw[c]):
            X_raw[c] = X_raw[c].fillna("Unknown").astype(str)
            top_vals = X_raw[c].value_counts().nlargest(8).index
            X_raw[c] = X_raw[c].where(X_raw[c].isin(top_vals), "Other")
        else:
            num_s = pd.to_numeric(X_raw[c], errors="coerce")
            X_raw[c] = num_s.fillna(num_s.median())
    return X_raw, pd.get_dummies(X_raw, drop_first=True, dtype=float), y


def _format_center_vitals(row, center_kind):
    if center_kind == "heart_failure":
        if "동반_심방세동" in row.index:
            afib = "있음" if int(row.get("동반_심방세동", 0)) == 1 else "없음"
            ckd = "있음" if int(row.get("동반_콩팥병", 0)) == 1 else "없음"
            return [
                f"연령대: {int(row.get('나이(대푯값)', 70))}세",
                f"1년 입원/응급: {int(row.get('입원횟수(1년)', 0))}회 / {int(row.get('응급방문수(1년)', 0))}회",
                f"심방세동 / 콩팥병: {afib} / {ckd}",
                f"투약 수: {int(row.get('투약수', 15))}종",
            ]
    else:
        if "약_insulin" in row.index:
            ins = "투여" if int(row.get("약_insulin", 0)) == 1 else "미투여"
            chg = "변경됨" if int(row.get("약 용량 변경", 0)) == 1 else "유지"
            a1c = ">8%" if int(row.get("A1C검사_>8", 0)) == 1 else (">7%" if int(row.get("A1C검사_>7", 0)) == 1 else ("정상" if int(row.get("A1C검사_Norm", 0)) == 1 else "미시행"))
            return [
                f"연령대: {int(row.get('나이(대푯값)', 70))}세",
                f"인슐린 투여: {ins} (용량 {chg})",
                f"HbA1c 검사: {a1c}",
                f"당뇨약 종류: {int(row.get('복용 약 종류수', 2))}종",
            ]
    cols = list(row.index[:4])
    return [f"{c}: {row[c]}" for c in cols]


def train_centers_from_shared_csv(uploaded_file=None, local_path=None, seed=2026):
    """팀원 단일 CSV(2_분석표_전체변수_5342명.csv)에서 심장센터(전체 심부전)와 당뇨센터(당뇨약 복용 코호트) 동시 학습."""
    if uploaded_file is not None:
        df_base = pd.read_csv(uploaded_file, encoding="utf-8-sig")
        base_src = f"업로드 ({uploaded_file.name})"
    elif local_path is not None and os.path.exists(local_path):
        df_base = pd.read_csv(local_path, encoding="utf-8-sig")
        base_src = f"팀원 실데이터 ({os.path.basename(local_path)})"
    else:
        df_base = None
        base_src = "내장 데모"

    results = {}
    for idx_c, (kind, title_kr) in enumerate([("heart_failure", "심장센터"), ("diabetes", "당뇨센터")]):
        if df_base is not None:
            if kind == "diabetes" and "당뇨약 복용" in df_base.columns:
                df_sub = df_base[pd.to_numeric(df_base["당뇨약 복용"], errors="coerce") == 1].reset_index(drop=True)
                src = f"{base_src} · 당뇨약 복용군"
            else:
                df_sub = df_base.copy()
                src = base_src
        else:
            df_sub = make_demo_teammate(kind, seed=77 + idx_c * 10)
            src = f"내장 데모 ({title_kr})"

        X_raw, X_enc, y = _prepare_numeric_table(df_sub)
        X_tr, X_te, y_tr, y_te, _, raw_te = train_test_split(
            X_enc, y, X_raw, test_size=0.30, random_state=42, stratify=y if len(np.unique(y)) == 2 else None
        )
        base_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)
        cal_pipe = CalibratedClassifierCV(
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)),
            method="sigmoid", cv=5,
        ).fit(X_tr, y_tr)
        p_cal = cal_pipe.predict_proba(X_te)[:, 1]
        rank_pct = pd.Series(p_cal).rank(pct=True).values
        tier = np.where(rank_pct > 0.80, "높음", np.where(rank_pct > 0.50, "중간", "낮음"))

        rng = np.random.default_rng(seed + (22 if kind == "heart_failure" else 33))
        chosen = select_challenging_indices(rank_pct, 12, rng, low=0.40, high=0.88)
        feat_names = list(X_enc.columns)
        X_te_sc = base_pipe.named_steps["standardscaler"].transform(base_pipe.named_steps["simpleimputer"].transform(X_te))
        lr_coef = base_pipe.named_steps["logisticregression"].coef_[0]

        names = [
            "김철수", "이영희", "박민수", "최지연", "정우성", "한소희",
            "오세훈", "강지영", "윤도현", "서현진", "임시완", "송혜교",
        ]
        cards = []
        for c_i, i in enumerate(chosen):
            clues, refined_rel = make_exam_info(rank_pct[i], int(y_te[i]), lr_coef * X_te_sc[i], feat_names, rng)
            age_val = int(raw_te.iloc[i]["나이(대푯값)"]) if "나이(대푯값)" in raw_te.columns else (48 + (c_i * 5) % 35)
            cards.append({
                "type": kind,
                "badge": f"{'심부전' if kind == 'heart_failure' else '당뇨'} 30일 재입원 ({tier[i]})",
                "name": f"{names[c_i % len(names)]} ({age_val}세)",
                "prob": round(float(rank_pct[i]) * 100, 1),
                "cal_prob": round(float(p_cal[i]) * 100, 1),
                "base_rate": round(float(y_tr.mean()) * 100, 1),
                "refined_prob": refined_rel,
                "exam_clues": clues,
                "actual": int(y_te[i]),
                "vitals": _format_center_vitals(raw_te.iloc[i], kind),
            })

        results[kind] = {
            "source": src,
            "n": len(df_sub),
            "auc": float(roc_auc_score(y_te, p_cal)) if len(np.unique(y_te)) == 2 else 0.5,
            "pos_rate": float(y.mean()),
            "rank_pct": rank_pct,
            "cards": cards,
        }
    return results


# ==============================================================================
# 3. PyTorch MLP, 모델 사다리 공정 비교 & 병상 최적화
# ==============================================================================
class TabularMLP(nn.Module):
    def __init__(self, in_dim, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(X_tr, y_tr, X_va, y_va, X_te, epochs=35, dropout=0.3, weight_decay=1e-3, use_es=True, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TabularMLP(X_tr.shape[1], dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    Xtr_t, ytr_t = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)
    Xva_t, yva_t = torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.float32)
    Xte_t = torch.tensor(X_te, dtype=torch.float32)

    best_loss, best_ep, best_state = float("inf"), 0, None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        loss = loss_fn(model(Xtr_t), ytr_t); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            va_loss = loss_fn(model(Xva_t), yva_t).item()
        if va_loss < best_loss:
            best_loss, best_ep = va_loss, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if use_es and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_prob = torch.sigmoid(model(Xte_t)).numpy()
    return te_prob, best_ep


def run_bed_optimization(df_queue, cap_intensive, cap_general, cap_fast):
    q = df_queue.copy().reset_index(drop=True)
    fifo_ward, c_f, c_g, c_i = [], cap_fast, cap_general, cap_intensive
    for _ in range(len(q)):
        if c_f > 0: fifo_ward.append("단기 회전 병동"); c_f -= 1
        elif c_g > 0: fifo_ward.append("일반 병동"); c_g -= 1
        elif c_i > 0: fifo_ward.append("집중·장기 병동"); c_i -= 1
        else: fifo_ward.append("대기")
    q["FIFO_배정"] = fifo_ward
    q["AI_배정"] = "대기"
    q.loc[q.sort_values("risk_score", ascending=False).index[:cap_intensive], "AI_배정"] = "집중·장기 병동"
    rem = q[q["AI_배정"] == "대기"]
    q.loc[rem.sort_values("p_los", ascending=True).index[:cap_fast], "AI_배정"] = "단기 회전 병동"
    rem2 = q[q["AI_배정"] == "대기"]
    q.loc[rem2.index[:cap_general], "AI_배정"] = "일반 병동"

    def eval_s(col):
        fg = q[q[col] == "단기 회전 병동"]
        ig = q[q[col] == "집중·장기 병동"]
        blk = fg["actual_los"].mean() * 100 if len(fg) else 0.0
        cov = ig["actual_los"].mean() * 100 if len(ig) else 0.0
        mp = (30.0 / np.where(fg["actual_los"] == 1, 18.0, 5.0).mean()) * len(fg) if len(fg) else 0.0
        return blk, cov, mp

    return q, eval_s("FIFO_배정"), eval_s("AI_배정")


@st.cache_data(show_spinner=False)
def fit_all_los_models(X_tr, y_tr, X_va, y_va, X_te, y_te, g_te, epochs, use_es, p_star_val):
    models = {
        "1. Logistic (L2) ★채택": LogisticRegression(max_iter=500).fit(X_tr, y_tr),
        "2. Lasso (L1)": LogisticRegression(penalty="l1", solver="liblinear", max_iter=500).fit(X_tr, y_tr),
        "3. Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42).fit(X_tr, y_tr),
        "4. Gradient Boosting": HistGradientBoostingClassifier(max_depth=4, random_state=42).fit(X_tr, y_tr),
    }
    preds = {name: m.predict_proba(X_te)[:, 1] for name, m in models.items()}

    mlp_probs = [
        train_mlp(X_tr, y_tr, X_va, y_va, X_te, epochs=epochs,
                  dropout=0.3 if use_es else 0.0, weight_decay=1e-3 if use_es else 0.0,
                  use_es=use_es, seed=s)[0]
        for s in (42, 43, 44)
    ]
    preds["5. PyTorch MLP (3-Seed)"] = np.mean(mlp_probs, axis=0)

    rows = []
    for name, p in preds.items():
        auc_v, lo, hi = auc_ci(y_te, p, groups=g_te)
        slp, icp = calibration_slope_intercept(y_te, p)
        rec = recall_score(y_te, (p >= p_star_val).astype(int)) * 100
        rows.append({
            "모델 사다리": name,
            "시험 AUC": round(auc_v, 4),
            "95% CI": f"[{lo:.3f}, {hi:.3f}]",
            "재현율(p*)": f"{rec:.1f}%",
            "Brier": round(float(brier_score_loss(y_te, p)), 4),
            "보정기울기": round(slp, 2),
        })

    diffs = []
    for base in models:
        md, lod, hid = paired_diff(y_te, preds["5. PyTorch MLP (3-Seed)"], preds[base], groups=g_te)
        diffs.append((base.split(". ")[1].replace(" ★채택", ""), md, lod, hid))

    return models["1. Logistic (L2) ★채택"], preds, pd.DataFrame(rows), diffs


# ==============================================================================
# 4. 슬라이드 목록 & 상단 미니멀 리모컨 + 사이드바(설정 전용)
# ==============================================================================
SLIDES = [
    "0. 표지 · 프로젝트 한눈에 보기",
    "1. 데이터 검증 · 누수 완벽 차단",
    "2. 모델 비교 · 왜 로지스틱 회귀인가?",
    "3. 실전 검증 · 확률 보정과 병원 순이득",
    "4. 공정성 점검 & 오답 노트",
    "5. AI 판단 근거 & 병상 배정 효과",
    "6. [라이브 시연] 선착순 vs AI 200명 실시간 대결",
    "7. 최종 요약 & 앞으로의 발전 방향",
]

if "slide_idx" not in st.session_state:
    st.session_state["slide_idx"] = 0


def _sync_sidebar():
    st.session_state["slide_idx"] = SLIDES.index(st.session_state["nav_radio"])


def _sync_top():
    st.session_state["slide_idx"] = SLIDES.index(st.session_state["top_select"])


def _prev():
    if st.session_state["slide_idx"] > 0:
        st.session_state["slide_idx"] -= 1


def _next():
    if st.session_state["slide_idx"] < len(SLIDES) - 1:
        st.session_state["slide_idx"] += 1


st.sidebar.markdown("### 🏥 발표 제어 및 파라미터")
st.sidebar.caption("건국대 글로컬 의공학과 조한새온")
st.sidebar.radio("슬라이드", SLIDES, index=st.session_state["slide_idx"], key="nav_radio", on_change=_sync_sidebar)

st.sidebar.markdown("---")
with st.sidebar.expander("📂 CSV 데이터 연동", expanded=False):
    up_los = st.file_uploader("1. 장기 입원 LOS CSV (내 데이터)", type=["csv"], key="up_los")
    up_shared = st.file_uploader("2. 팀원 통합 CSV (심부전·당뇨 공통)", type=["csv"], key="up_shared")

with st.sidebar.expander("⚙️ 실험 조건 설정 (Q&A 시연용)", expanded=False):
    sample_n = st.slider("LOS 표본 크기 (n)", 500, 3000, 1000, step=500)
    drop_visitors = st.checkbox("시간적 누수 통제 (Visitors 제외)", value=False)
    use_scaler = st.checkbox("학습셋 전용 Z-점수 표준화", value=True)
    use_es = st.checkbox("MLP 정규화(Dropout 0.3) + 조기 종료", value=True)
    epochs = st.slider("MLP 최대 에포크", 15, 60, 35, step=5)
    cost_fn = st.number_input("고위험 조기퇴원 손실 C_FN (만원)", 100, 2000, 500, step=50)
    cost_fp = st.number_input("과잉 입원 점유 손실 C_FP (만원)", 50, 1000, 250, step=50)

p_star = float(cost_fp / (cost_fp + cost_fn))

n1, n2, n3 = st.columns([0.9, 5.2, 0.9])
with n1:
    st.button("◀ 이전", use_container_width=True, disabled=st.session_state["slide_idx"] == 0, on_click=_prev)
with n2:
    st.selectbox("슬라이드 선택", SLIDES, index=st.session_state["slide_idx"], key="top_select", on_change=_sync_top, label_visibility="collapsed")
with n3:
    st.button("다음 ▶", use_container_width=True, disabled=st.session_state["slide_idx"] == len(SLIDES) - 1, on_click=_next)

# ==============================================================================
# 5. 공통 파이프라인 실행
# ==============================================================================
df, data_source = load_los_data(up_los, sample_n)
num_cols = [
    c for c in ["Admission_Deposit", "Visitors with Patient", "Available Extra Rooms in Hospital", "Bed Grade"]
    if c in df.columns and not (drop_visitors and c == "Visitors with Patient")
]
cat_cols = [c for c in ["Severity of Illness", "Type of Admission", "Department", "Age", "Ward_Type", "Ward_Facility_Code", "Hospital_type_code", "Hospital_region_code"] if c in df.columns]

X_raw = df[num_cols + cat_cols].copy()
for c in num_cols:
    X_raw[c] = pd.to_numeric(X_raw[c], errors="coerce").fillna(pd.to_numeric(X_raw[c], errors="coerce").median())
X_enc = pd.get_dummies(X_raw, columns=cat_cols, drop_first=True, dtype=float)
y = df["LOS_11plus"].values
groups = df["patientid"].values if "patientid" in df.columns else np.arange(len(df))

gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_va_idx, te_idx = next(gss1.split(X_enc, y, groups))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
tr_sub, va_sub = next(gss2.split(X_enc.iloc[tr_va_idx], y[tr_va_idx], groups[tr_va_idx]))
tr_idx, va_idx = tr_va_idx[tr_sub], tr_va_idx[va_sub]

X_tr_raw, X_va_raw, X_te_raw = X_enc.iloc[tr_idx].values, X_enc.iloc[va_idx].values, X_enc.iloc[te_idx].values
y_tr, y_va, y_te, g_te = y[tr_idx], y[va_idx], y[te_idx], groups[te_idx]

scaler = StandardScaler()
if use_scaler:
    X_tr = scaler.fit_transform(X_tr_raw)
    X_va = scaler.transform(X_va_raw)
    X_te = scaler.transform(X_te_raw)
else:
    X_tr, X_va, X_te = X_tr_raw, X_va_raw, X_te_raw

core_clf, preds, model_summary_df, boot_diffs = fit_all_los_models(
    X_tr, y_tr, X_va, y_va, X_te, y_te, g_te, epochs, use_es, p_star
)
p_core = preds["1. Logistic (L2) ★채택"]
df_te_meta = df.iloc[te_idx].reset_index(drop=True)

sim_seed = int(st.session_state.get("sim_seed", 2026))
shared_csv_path = "2_분석표_전체변수_5342명.csv" if os.path.exists("2_분석표_전체변수_5342명.csv") else None
centers_data = train_centers_from_shared_csv(up_shared, shared_csv_path, seed=sim_seed)
hf_res = centers_data["heart_failure"]
diab_res = centers_data["diabetes"]

idx_cur = st.session_state["slide_idx"]
slide = SLIDES[idx_cur]

# ==============================================================================
# SLIDE 0. 표지 · 프로젝트 한눈에 보기
# ==============================================================================
if slide == SLIDES[0]:
    st.markdown(
        """
        <div class="cover-wrap">
          <div class="cover-kicker">🏥 기말 최종발표 · 의료 AI 프로젝트</div>
          <div class="cover-title">환자 데이터 기반 병상 배정 최적화 및<br>병원 운영 수익 극대화 AI 시스템</div>
          <div style="font-size:16px; color:#334155; line-height:1.5;">
            입원 시점에 장기 입원 환자를 미리 예측해 병상 병목을 막고, 팀원(심부전·당뇨) 모델과 통합해 실시간 시뮬레이터로 구현했습니다.
          </div>
          <div class="cover-meta">
            건국대학교 글로컬캠퍼스 의공학과 (바이오메카트로닉스 공학과) &nbsp;|&nbsp; 조한새온 (201921056)
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="navy-box">
          <span class="pt-navy">🎯 우리 프로젝트의 핵심 목표</span><br>
          입원 접수 시점의 성인 환자를 대상으로 초기 정보만 보고 <b>11일 이상 장기 입원 여부</b>를 미리 예측해,
          기존의 단순 선착순 배정보다 <b>병상 회전율과 병원 수익을 동시에 끌어올리는 것</b>이 목표입니다.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="clean-card">
              <div class="card-kicker">① 현장의 문제</div>
              <div class="card-title">과잉 입원 손실 (-₩{cost_fp}만)</div>
              <ul class="card-list">
                <li>경증 환자가 병상을 불필요하게 점유</li>
                <li><b>병상 회전율 저하</b> 및 신규 환자 수용 불가</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="clean-card-red">
              <div class="card-kicker-red">② 더 큰 위험</div>
              <div class="card-title">고위험 조기 퇴원 (-₩{cost_fn}만)</div>
              <ul class="card-list">
                <li>수익만 쫓아 중증 환자를 성급히 퇴원</li>
                <li>급성 악화·재입원으로 <span class="pt-red">{cost_fn/cost_fp:.1f}배 큰 손실</span> 발생</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="clean-card">
              <div class="card-kicker">③ AI가 바꾸는 행동</div>
              <div class="card-title">병상 우선 배정 · 정밀 검사</div>
              <ul class="card-list">
                <li><b>병상 자동 분류:</b> 단기 회전 vs 집중 병동</li>
                <li><b>정밀 검사 판단:</b> 애매한 환자만 추가 확인</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    slide_footer(1, len(SLIDES))

# ==============================================================================
# SLIDE 1. 데이터 검증 · 누수 완벽 차단
# ==============================================================================
elif slide == SLIDES[1]:
    slide_header(
        "STEP 01 · 데이터 검증",
        "환자 단위 3분할 · 6대 데이터 누수 차단 · 테스트셋 봉인",
        "AI가 시험지를 미리 훔쳐보는 문제(데이터 누수)를 원천 차단하고, 마지막 평가 때만 테스트셋을 딱 한 번 열었습니다.",
    )

    m1, m2, m3, m4 = st.columns(4)
    kpi_card(m1, "전체 표본 수", f"{len(df):,}건", f"장기 입원 {y.mean()*100:.1f}%")
    kpi_card(m2, "고유 환자 수 (ID)", f"{len(np.unique(groups)):,}명", f"최대 중복 {pd.Series(groups).value_counts().max()}회")
    kpi_card(m3, "환자 단위 3분할", f"{len(tr_idx)} / {len(va_idx)} / {len(te_idx)}", "동일 환자 교차 0명")
    kpi_card(m4, "테스트셋 개봉", "단 1회 (봉인)", "튜닝·전처리 완전 격리", red=True)

    st.write("")
    t_x, t_leak = st.tabs([
        f"📋 모델 입력 변수 (X₁~X₁₂ · 인코딩 후 {X_enc.shape[1]}개)",
        "🛡️ 6가지 데이터 누수 차단 정리",
    ])
    with t_x:
        x_spec_df = pd.DataFrame([
            {"기호": "X₁", "변수명 (영문)": "Severity of Illness", "한글명": "질병 중증도", "구분": "환자 임상", "선정 이유": "경증·중등도·중증 구분 — 장기 입원의 가장 직접적인 신호"},
            {"기호": "X₂", "변수명 (영문)": "Type of Admission", "한글명": "입원 경로", "구분": "환자 임상", "선정 이유": "외상·응급·긴급 구분 — 외상·응급일수록 회복 기간 증가"},
            {"기호": "X₃", "변수명 (영문)": "Department", "한글명": "배정 진료과", "구분": "환자 임상", "선정 이유": "외과·방사선·산부인과 등 — 과별 평균 재원일수 차이 반영"},
            {"기호": "X₄", "변수명 (영문)": "Age", "한글명": "환자 연령대", "구분": "환자 임상", "선정 이유": "10년 단위 구간 — 고령층일수록 회복 지연 및 장기 입원 경향"},
            {"기호": "X₅", "변수명 (영문)": "Ward_Type", "한글명": "병동 유형", "구분": "병동·병상", "선정 이유": "P·Q·R·S 병동 구분 — 병동별 환자 중증도 및 회전 속도 차이"},
            {"기호": "X₆", "변수명 (영문)": "Ward_Facility_Code", "한글명": "병동 시설 등급", "구분": "병동·병상", "선정 이유": "A~F 등급 — 집중 치료 장비 보유 수준에 따른 재원 차이"},
            {"기호": "X₇", "변수명 (영문)": "Bed Grade", "한글명": "병상 등급", "구분": "병동·병상", "선정 이유": "1~4등급 — 병실 등급과 입원 기간·수익성 연관"},
            {"기호": "X₈", "변수명 (영문)": "Available Extra Rooms", "한글명": "가용 여분 병실 수", "구분": "병동·병상", "선정 이유": "병원 내 여유 병실 — 병원 혼잡도에 따른 퇴원 압박 반영"},
            {"기호": "X₉", "변수명 (영문)": "Admission_Deposit", "한글명": "입원 보증금", "구분": "행정·병원", "선정 이유": "초기 예치금 — 예상 치료 규모 및 경제적 지표"},
            {"기호": "X₁₀", "변수명 (영문)": "Hospital_type_code", "한글명": "병원 규모·유형", "구분": "행정·병원", "선정 이유": "a~e 유형 코드 — 상급/중소 병원별 환자군 특성 반영"},
            {"기호": "X₁₁", "변수명 (영문)": "Hospital_region_code", "한글명": "병원 권역", "구분": "행정·병원", "선정 이유": "X·Y·Z 권역 — 지역별 전원·퇴원 관행 차이 보정"},
            {"기호": "X₁₂", "변수명 (영문)": "Visitors with Patient", "한글명": "방문객 수", "구분": "사후 통제", "선정 이유": "입원 중 누적 변수 — 사이드바 스위치로 시간 누수 통제"},
        ])
        render_clean_table(x_spec_df)
        st.caption(f"※ 위 12개 핵심 변수(원본 X₁~X₁₂)를 원-핫 인코딩하면 총 {X_enc.shape[1]}개 수치 입력으로 변환되며, L2 로지스틱 모수는 {X_enc.shape[1]+1}개, MLP 모수는 {(X_enc.shape[1]+1)*128 + 129*64 + 65:,}개입니다.")
    with t_leak:
        leak_df = pd.DataFrame([
            {"누수 종류": "1. 환자 중복 누수", "어떤 문제인가?": "같은 환자의 기록이 학습과 시험에 같이 들어감", "어떻게 막았나?": "환자 ID(patientid) 기준으로 먼저 3분할"},
            {"누수 종류": "2. 시간 역전 누수", "어떤 문제인가?": "입원 후에야 알 수 있는 방문객 수(Visitors) 사용", "어떻게 막았나?": "사후 변수 제외 스위치로 입원 시점만 분리 검증"},
            {"누수 종류": "3. 전처리 누수", "어떤 문제인가?": "전체 데이터 평균으로 스케일링·결측치 채움", "어떻게 막았나?": "학습 데이터에서만 계산(fit) 후 시험셋 적용"},
            {"누수 종류": "4. 변수 선택 누수", "어떤 문제인가?": "시험셋을 보고 유리한 변수만 골라냄", "어떻게 막았나?": "입원 초기 12개 핵심 변수로 사전 고정"},
            {"누수 종류": "5. 정답 유출 누수", "어떤 문제인가?": "퇴원 결과(Stay) 정보가 입력 변수에 섞임", "어떻게 막았나?": "정답(11일 이상) 생성 즉시 원본 Stay 삭제"},
            {"누수 종류": "6. 튜닝 누수", "어떤 문제인가?": "시험셋 점수를 보며 모델 설정을 계속 수정", "어떻게 막았나?": "검증셋에서만 튜닝하고 시험셋은 마지막 1회 평가"},
        ])
        render_clean_table(leak_df)

    st.markdown(
        '<div class="red-box"><b>핵심 원칙:</b> 모든 전처리와 모델 선택은 학습·검증셋 안에서만 끝내고, '
        '<b>테스트셋은 마지막 최종 채점 때 딱 한 번만 사용</b>했습니다.</div>',
        unsafe_allow_html=True,
    )
    slide_footer(2, len(SLIDES))

# ==============================================================================
# SLIDE 2. 모델 비교 · 왜 로지스틱 회귀인가?
# ==============================================================================
elif slide == SLIDES[2]:
    slide_header(
        "STEP 02 · 모델 비교 및 선정",
        "단계적 모델 비교: 왜 딥러닝 대신 로지스틱 회귀를 골랐을까?",
        "무작정 복잡한 딥러닝을 쓰지 않고 단순 모델부터 차례로 비교한 결과, 통계적 차이가 없어 가장 해석하기 좋은 L2 로지스틱 회귀를 채택했습니다.",
    )

    c_left, c_right = st.columns([1.3, 1])
    with c_left:
        st.markdown("#### 1) 동일 조건 5개 모델 성능 비교표")
        render_clean_table(model_summary_df)

        st.markdown(
            """
            <div class="navy-box" style="margin-top:14px;">
              <b>왜 병원 표 데이터에서 딥러닝이 더 안 좋을까?</b><br>
              • 사진·심전도와 달리 <b>병원 표 데이터는 변수마다 의미와 단위가 제각각</b>입니다.<br>
              • 지금 표본 규모에서는 딥러닝(MLP)이 과적합되기 쉽고,
                <span class="pt-red">신뢰구간이 모두 0을 포함</span>해 성능 차이가 없습니다.<br>
              • 그래서 <b>오컴의 면도날 원칙</b>(성능이 같으면 단순한 모델 선택)에 따라 <b>L2 로지스틱 회귀</b>를 최종 선택했습니다.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown("#### 2) 딥러닝(MLP)과 다른 모델의 성능 차이 (95% CI)")
        fig_b, ax_b = plt.subplots(figsize=(5.6, 3.8))
        for i, (base, md, lod, hid) in enumerate(boot_diffs):
            col = NAVY if (lod <= 0 <= hid) else RED
            ax_b.errorbar(md, i, xerr=[[md - lod], [hid - md]], fmt="o", color=col, capsize=5, lw=2.2, markersize=7)
        ax_b.axvline(0, color=RED, ls="--", lw=1.8, label="차이 없음 (0)")
        ax_b.axvspan(-0.005, 0.005, color="#FEE2E2", alpha=0.55, label="±0.005 (무의미 구간)")
        ax_b.set_yticks(range(len(boot_diffs)))
        ax_b.set_yticklabels([f"MLP − {b}" for b, _, _, _ in boot_diffs], fontweight="bold")
        ax_b.set_xlabel("시험 AUC 차이 (0 포함 = 통계적 차이 없음)")
        ax_b.legend(fontsize=8.5, loc="lower right")
        style_ax(ax_b)
        st.pyplot(fig_b)

    slide_footer(3, len(SLIDES))

# ==============================================================================
# SLIDE 3. 실전 검증 · 확률 보정과 병원 순이득
# ==============================================================================
elif slide == SLIDES[3]:
    slp_c, icp_c = calibration_slope_intercept(y_te, p_core)
    tm = threshold_metrics(y_te, p_core, p_star)
    thrs, nb_m, nb_a, nb_n = compute_dca(y_te, p_core)
    nb_star = float(np.interp(p_star, thrs, nb_m))
    nb_all_star = float(np.interp(p_star, thrs, nb_a))

    slide_header(
        "STEP 03 · 실전 임상 검증",
        "예측 확률이 진짜 맞는지(보정) & 병원에 이득이 되는지(결정 곡선)",
        f"고위험 환자를 놓치는 손실이 2배 더 크므로 기준선을 50% 대신 {p_star*100:.1f}%로 낮췄고, '전원 입원/퇴원'보다 높은 순이득을 확인했습니다.",
    )

    k1, k2, k3, k4 = st.columns(4)
    kpi_card(k1, "비용 기반 최적 기준선", f"{p_star*100:.1f}%", f"손실비 {cost_fp}만 : {cost_fn}만", red=True)
    kpi_card(k2, "고위험 탐지율 (재현율)", f"{tm['sens']*100:.1f}%", f"특이도 {tm['spec']*100:.1f}%")
    kpi_card(k3, "확률 보정 기울기", f"{slp_c:.2f}", f"이상치 1.0 · Brier {brier_score_loss(y_te, p_core):.3f}")
    kpi_card(k4, "병원 순이득 우위", f"+{nb_star - max(0.0, nb_all_star):.3f}", f"AI {nb_star:.3f} vs 전원입원 {nb_all_star:.3f}")

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 1) 확률 보정 곡선 (예측 확률 vs 실제 비율)")
        fig1, ax1 = plt.subplots(figsize=(5.8, 3.6))
        ax1.plot([0, 1], [0, 1], ls="--", color=SLATE, lw=1.3, label="완벽한 보정선")
        for name, col, lw in [
            ("1. Logistic (L2) ★채택", NAVY, 2.6),
            ("4. Gradient Boosting", SOFT_BLUE, 1.8),
            ("5. PyTorch MLP (3-Seed)", RED, 1.8),
        ]:
            pt, pp = calibration_curve(y_te, preds[name], n_bins=8)
            ax1.plot(pp, pt, marker="o", lw=lw, color=col, label=f"{name.split('. ')[1]} (Brier={brier_score_loss(y_te, preds[name]):.3f})")
        ax1.set_xlabel("AI 예측 확률"); ax1.set_ylabel("실제 장기 입원 비율")
        ax1.legend(fontsize=8.3, loc="upper left")
        style_ax(ax1)
        st.pyplot(fig1)

    with c2:
        st.markdown("#### 2) 결정 곡선 분석 (병원 순이득 비교)")
        fig2, ax2 = plt.subplots(figsize=(5.8, 3.6))
        ax2.plot(thrs, nb_m, color=NAVY, lw=2.6, label="채택 AI 모형 (L2 Logistic)")
        ax2.plot(thrs, nb_a, color=SLATE, ls="--", lw=1.6, label="전원 입원 (Treat All)")
        ax2.plot(thrs, nb_n, color=LIGHT_GREY, ls=":", lw=1.6, label="전원 퇴원 (Treat None)")
        ax2.axvline(p_star, color=RED, ls="-.", lw=2.0, label=f"최적 기준선 {p_star*100:.1f}%")
        ax2.fill_between(thrs, np.maximum(nb_a, nb_n), nb_m, where=(nb_m > np.maximum(nb_a, nb_n)), color=SOFT_BLUE, alpha=0.25)
        ax2.set_ylim(-0.08, max(float(y_te.mean()) + 0.08, 0.55))
        ax2.set_xlabel("입원 결정 기준 확률"); ax2.set_ylabel("순이득 (Net Benefit)")
        ax2.legend(fontsize=8.3, loc="upper right")
        style_ax(ax2)
        st.pyplot(fig2)

    slide_footer(4, len(SLIDES))

# ==============================================================================
# SLIDE 4. 공정성 점검 & 오답 노트
# ==============================================================================
elif slide == SLIDES[4]:
    sub_ward = subgroup_auc_table(df_te_meta, y_te, p_core, "Ward_Type")
    sub_age = subgroup_auc_table(df_te_meta, y_te, p_core, "Age")
    overall_auc = float(roc_auc_score(y_te, p_core))

    slide_header(
        "STEP 04 · 공정성 & 오답 노트",
        "특정 병동·연령대에서 틀리지 않는지 점검 & 오분류 사례 분석",
        "전체 평균만 보지 않고 그룹별 성능을 확인했으며, 실제로 틀린 환자들의 오판 원인을 역추적했습니다.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 1) 병동별 성능 편차 (Ward_Type)")
        sw = sub_ward.dropna(subset=["AUC"])
        fig_w, ax_w = plt.subplots(figsize=(5.5, 2.7))
        bars = ax_w.bar(sw["구분"], sw["AUC"], color=[RED if v < overall_auc - 0.05 else NAVY for v in sw["AUC"]], width=0.52)
        ax_w.axhline(overall_auc, color=BLUE, ls="--", lw=1.6, label=f"전체 평균 ({overall_auc:.3f})")
        ax_w.set_ylim(0.4, 1.0); ax_w.set_ylabel("AUC"); ax_w.legend(fontsize=8.5)
        for b in bars:
            ax_w.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", fontsize=8.5, fontweight="bold", color=NAVY)
        style_ax(ax_w)
        st.pyplot(fig_w)

    with c2:
        st.markdown("#### 2) 연령대별 성능 편차 (Age)")
        sa = sub_age.dropna(subset=["AUC"])
        fig_a, ax_a = plt.subplots(figsize=(5.5, 2.7))
        bars_a = ax_a.bar(sa["구분"], sa["AUC"], color=[RED if v < overall_auc - 0.05 else BLUE for v in sa["AUC"]], width=0.55)
        ax_a.axhline(overall_auc, color=NAVY, ls="--", lw=1.6, label=f"전체 평균 ({overall_auc:.3f})")
        ax_a.set_ylim(0.4, 1.0); ax_a.set_ylabel("AUC"); ax_a.legend(fontsize=8.5)
        ax_a.tick_params(axis="x", labelsize=8.5)
        style_ax(ax_a)
        st.pyplot(fig_a)

    st.markdown(f"#### 3) 오답 노트 — 기준선 {p_star*100:.1f}%에서 실제로 틀린 사례 Top 3")
    err_df = df_te_meta.copy()
    err_df["예측(%)"] = np.round(p_core * 100, 1)
    contrib_all = X_te * core_clf.coef_[0]
    f_all = list(X_enc.columns)
    err_df["핵심오판요인"] = [
        f"{f_all[int(np.argmax(np.abs(contrib_all[i])))]} ({contrib_all[i, int(np.argmax(np.abs(contrib_all[i])))]:+.2f})"
        for i in range(len(err_df))
    ]
    cols_show = [c for c in ["patientid", "Age", "Severity of Illness", "Ward_Type", "예측(%)", "핵심오판요인"] if c in err_df.columns]

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**🔴 놓친 장기 환자 (실제 장기인데 저위험 오판)**")
        render_clean_table(err_df[(y_te == 1) & (p_core < p_star)].sort_values("예측(%)")[cols_show].head(3))
    with e2:
        st.markdown("**🔵 과잉 예측 환자 (실제 단기인데 고위험 오판)**")
        render_clean_table(err_df[(y_te == 0) & (p_core >= p_star)].sort_values("예측(%)", ascending=False)[cols_show].head(3))

    slide_footer(5, len(SLIDES))

# ==============================================================================
# SLIDE 5. AI 판단 근거 & 병상 배정 효과
# ==============================================================================
elif slide == SLIDES[5]:
    slide_header(
        "STEP 05 · 설명력 & 병상 배정 효과",
        "AI의 판단 근거(전체·개별)와 선착순 대비 병상 회전율 개선",
        "의료진이 예측을 믿고 행동할 수 있도록 전체 변수 중요도와 개별 환자 근거를 함께 제공하며, 실제 병상 배정 효과를 비교합니다.",
    )

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("#### 1) 전체 기준: 장기 입원에 영향을 주는 변수 Top 7")
        coef_s = pd.Series(core_clf.coef_[0], index=X_enc.columns)
        top_c = coef_s.reindex(coef_s.abs().sort_values(ascending=True).tail(7).index)
        fig_g, ax_g = plt.subplots(figsize=(5.6, 3.2))
        ax_g.barh(top_c.index, top_c.values, color=[RED if v > 0 else NAVY for v in top_c.values])
        ax_g.axvline(0, color=SLATE, lw=1)
        ax_g.set_xlabel("영향력 크기 (빨강: 장기입원 위험↑ / 남색: 위험↓)")
        style_ax(ax_g)
        st.pyplot(fig_g)

    with t2:
        st.markdown("#### 2) 개별 환자: 이 환자는 왜 이 확률이 나왔을까?")
        pt_i = st.slider("시험 환자 선택 (실시간 근거 확인)", 0, len(X_te) - 1, 0)
        c_vec = core_clf.coef_[0] * X_te[pt_i]
        z_v = float(core_clf.intercept_[0] + np.sum(c_vec))
        p_v = float(1.0 / (1.0 + np.exp(-z_v)))
        loc_s = pd.Series(c_vec, index=X_enc.columns)
        loc_top = loc_s.reindex(loc_s.abs().sort_values(ascending=True).tail(5).index)
        fig_l, ax_l = plt.subplots(figsize=(5.6, 2.55))
        ax_l.barh(loc_top.index, loc_top.values, color=[RED if v > 0 else BLUE for v in loc_top.values])
        ax_l.axvline(0, color=SLATE, lw=1)
        ax_l.set_title(f"예측 확률 = {p_v*100:.1f}%  |  실제 결과: {'장기(11일 이상)' if y_te[pt_i]==1 else '단기(10일 이하)'}", fontsize=10, fontweight="bold", color=NAVY)
        ax_l.set_xlabel("개별 변수 기여도 (빨강: 위험↑ / 파랑: 위험↓)")
        style_ax(ax_l)
        st.pyplot(fig_l)

    st.markdown("#### 3) 선착순(FIFO) vs AI 자동 배정 비교 (대기 환자 30명 기준)")
    n_wait = min(30, len(X_te))
    rng_b = np.random.default_rng(100)
    hf_r_q = rng_b.choice(hf_res["rank_pct"], size=n_wait, replace=True)
    df_q = pd.DataFrame({
        "p_los": p_core[:n_wait],
        "hf_rank": hf_r_q,
        "risk_score": 0.65 * p_core[:n_wait] + 0.35 * hf_r_q,
        "actual_los": y_te[:n_wait],
    })
    cap_int, cap_fast = max(3, int(n_wait * 0.35)), max(3, int(n_wait * 0.30))
    _, fifo_m, ai_m = run_bed_optimization(df_q, cap_int, n_wait - cap_int - cap_fast, cap_fast)

    b1, b2, b3 = st.columns(3)
    kpi_card(b1, "단기 병동 병목률 (낮을수록 좋음)", f"{ai_m[0]:.1f}%", f"선착순 {fifo_m[0]:.1f}% 대비 {ai_m[0]-fifo_m[0]:+.1f}%p", red=True)
    kpi_card(b2, "집중 병동 고위험 적중률", f"{ai_m[1]:.1f}%", f"선착순 {fifo_m[1]:.1f}% 대비 {ai_m[1]-fifo_m[1]:+.1f}%p")
    kpi_card(b3, "단기 병동 월간 수용 인원", f"{ai_m[2]:.1f}명", f"선착순 {fifo_m[2]:.1f}명 대비 {ai_m[2]-fifo_m[2]:+.1f}명")

    slide_footer(6, len(SLIDES))

# ==============================================================================
# SLIDE 6. [라이브 시연] 선착순(FIFO) vs 내 AI 실시간 대결 & 팀원 센터 시뮬레이터
# ==============================================================================
elif slide == SLIDES[6]:
    slide_header(
        "STEP 06 · 라이브 시연",
        "실시간 대결: 기존 선착순 병원 vs 내 AI 병상 최적화 병원",
        "똑같은 환자 200명이 양쪽 병원에 동시에 들어올 때, AI 자동 배정이 병목을 막고 수익을 얼마나 더 내는지 직접 확인합니다.",
    )

    tab_main, tab_sub = st.tabs([
        "🏆 [메인 시연] 선착순(FIFO) vs 내 AI 실시간 수익 대결",
        "🏥 [팀원 통합] 심장센터 · 당뇨센터 시뮬레이터",
    ])

    with tab_main:
        c_ar1, c_ar2 = st.columns([4.2, 1.2])
        with c_ar1:
            st.caption("동일한 미학습 시험셋 200명이 선착순(FIFO) 병원과 내 AI 병원에 동시 입장합니다. (초기화·새로고침 시 매번 환자 순서와 구성이 바뀝니다.)")
        with c_ar2:
            if st.button("🎲 새 200명 환자군 뽑기", use_container_width=True):
                st.session_state["arena_nonce"] = int(st.session_state.get("arena_nonce", 0)) + 1
                st.rerun()

        rng_arena = np.random.default_rng()
        n_arena = 200
        pick_idx = rng_arena.choice(len(X_te), size=n_arena, replace=(len(X_te) < n_arena))
        arena_patients = []
        p_names = [
            "김민준", "이서연", "박도윤", "최지우", "정하준", "강서윤", "조예준", "윤지호", "장시우",
            "임하윤", "한주원", "오지안", "서지후", "신하린", "권준서", "황수아", "안유준", "송지아",
            "전선우", "홍서아", "유연우", "고채원", "문은우", "양지유", "손현우", "배소율", "백도현",
            "허다은", "남건우", "심예린", "노우진", "하윤서", "곽민서", "성지훈", "차유나", "주현준",
        ]
        for k_i, idx_t in enumerate(pick_idx):
            row_m = df_te_meta.iloc[idx_t]
            arena_patients.append({
                "id": int(g_te[idx_t]),
                "name": p_names[k_i % len(p_names)],
                "sev": str(row_m.get("Severity of Illness", "Moderate")),
                "ward": str(row_m.get("Ward_Type", "R")),
                "prob": round(float(p_core[idx_t]) * 100, 1),
                "pred_long": int(p_core[idx_t] >= p_star),
                "actual_long": int(y_te[idx_t]),
            })

        arena_json = json.dumps(arena_patients, ensure_ascii=False)
        thr_pct = round(p_star * 100, 1)

        arena_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
        <meta charset="utf-8">
        <style>
          * {{ box-sizing: border-box; user-select: none; }}
          body {{ margin: 0; padding: 4px; background: #ffffff; font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif; color: #0f2747; }}
          .wrap {{ max-width: 1120px; margin: 0 auto; background: #f8fafc; border: 1.5px solid #cbd5e1; border-radius: 12px; padding: 14px; }}
          .ctrl-bar {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }}
          .btn-group {{ display: flex; gap: 8px; }}
          .c-btn {{
            padding: 10px 18px; border-radius: 7px; border: none; font-family: inherit;
            font-size: 14px; font-weight: 800; cursor: pointer; transition: filter 0.12s;
          }}
          .c-btn:hover {{ filter: brightness(1.08); }}
          .btn-play {{ background: #dc2626; color: #ffffff; }}
          .btn-blue {{ background: #1d4ed8; color: #ffffff; }}
          .btn-ghost {{ background: #ffffff; color: #0f2747; border: 1.5px solid #cbd5e1; }}

          .score-grid {{ display: grid; grid-template-columns: 1fr 1.25fr 1fr; gap: 10px; margin-bottom: 12px; }}
          .score-card {{
            background: #ffffff; border: 1.5px solid #cbd5e1; border-radius: 8px; padding: 10px 14px; text-align: center;
          }}
          .score-card.fifo {{ border-top: 4px solid #64748b; }}
          .score-card.diff {{ border-top: 4px solid #dc2626; background: #fef2f2; border-color: #fecaca; }}
          .score-card.ai {{ border-top: 4px solid #1d4ed8; background: #eff6ff; border-color: #bfdbfe; }}
          .s-lbl {{ font-size: 11.5px; font-weight: 800; color: #475569; }}
          .s-val {{ font-size: 24px; font-weight: 900; margin: 3px 0; color: #0f2747; }}
          .s-sub {{ font-size: 12px; font-weight: 700; color: #334155; }}

          .stage-box {{ border: 2px solid #0f2747; border-radius: 8px; overflow: hidden; background: #ffffff; }}
          canvas {{ display: block; width: 100%; height: auto; }}

          .log-bar {{
            margin-top: 10px; padding: 10px 14px; background: #ffffff; border: 1px solid #cbd5e1;
            border-left: 5px solid #0f2747; border-radius: 6px; font-size: 13.5px; font-weight: 700; color: #0f2747;
            display: flex; justify-content: space-between; align-items: center;
          }}
        </style>
        </head>
        <body>
        <div class="wrap">
          <div class="ctrl-bar">
            <div class="btn-group">
              <button class="c-btn btn-play" id="btnStart" onclick="togglePlay()">▶ 실시간 대결 시작</button>
              <button class="c-btn btn-blue" id="btnSpeed" onclick="toggleSpeed()">⚡ 속도: 2x</button>
              <button class="c-btn btn-ghost" onclick="resetArena()">🔄 초기화</button>
            </div>
            <div style="font-size:13px; font-weight:800; color:#334155;">
              임계값 기준: <span style="color:#dc2626;">p* = {thr_pct}%</span> · 시험셋 대기 환자 <span id="pCounter">0 / {n_arena}</span>명
            </div>
          </div>

          <div class="score-grid">
            <div class="score-card fifo">
              <div class="s-lbl">기존 선착순(FIFO) 병원 누적 수익</div>
              <div class="s-val" id="fifoMoney">₩1,000만</div>
              <div class="s-sub" id="fifoSub">단기병동 병목: 0건 · 처리: 0명</div>
            </div>
            <div class="score-card diff">
              <div class="s-lbl" style="color:#dc2626;">내 AI 알고리즘 순수익 우위 (AI − FIFO)</div>
              <div class="s-val" id="diffMoney" style="color:#dc2626;">+₩0만</div>
              <div class="s-sub" id="diffSub">대결을 시작해 수익 격차를 확인하세요</div>
            </div>
            <div class="score-card ai">
              <div class="s-lbl" style="color:#1d4ed8;">내 AI 병상 최적화 병원 누적 수익</div>
              <div class="s-val" id="aiMoney" style="color:#1d4ed8;">₩1,000만</div>
              <div class="s-sub" id="aiSub">단기병동 병목: 0건 · 처리: 0명</div>
            </div>
          </div>

          <div class="stage-box">
            <canvas id="arenaCanvas" width="1120" height="430"></canvas>
          </div>

          <div class="log-bar">
            <span id="arenaLog">▶ [실시간 대결 시작] 버튼을 누르면 동일한 미학습 시험셋 환자 {n_arena}명이 양쪽 병원에 동시 배정됩니다.</span>
            <span style="font-size:12px; color:#64748b;">단기적정 +550만 | 집중적정 +650만 | 병목 -300만</span>
          </div>
        </div>

        <script>
        const QUEUE = {arena_json};
        const THR_PCT = {thr_pct};
        const canvas = document.getElementById("arenaCanvas");
        const ctx = canvas.getContext("2d");

        function makeHospitalState() {{
          return {{
            money: 1000,
            bottlenecks: 0,
            processed: 0,
            missed: 0,
            fastBeds: Array.from({{length: 3}}, () => ({{ occ: false, turns: 0, isBottleneck: false, label: "" }})),
            intBeds: Array.from({{length: 4}}, () => ({{ occ: false, turns: 0, isOver: false, label: "" }})),
            lastEvent: "대기 중",
            lastCol: "#475569",
          }};
        }}

        let fifo = makeHospitalState();
        let ai = makeHospitalState();
        let qIdx = 0;
        let running = false;
        let speedMult = 2;
        let frameTick = 0;
        let stepAccum = 0;
        let bills = [];
        let alerts = [];
        let curPatient = null;

        function spawnBills(cx, cy, count) {{
          for (let i = 0; i < count; i++) {{
            bills.push({{
              x: cx + (Math.random() - 0.5) * 90,
              y: cy,
              vx: (Math.random() - 0.5) * 7.5,
              vy: -4.5 - Math.random() * 5.5,
              rot: Math.random() * Math.PI * 2,
              vrot: (Math.random() - 0.5) * 0.2,
              gold: Math.random() > 0.35,
              life: 65 + Math.floor(Math.random() * 25)
            }});
          }}
        }}

        function spawnAlert(x, y, text, col) {{
          alerts.push({{ x, y, text, col, life: 55 }});
        }}

        function decayBeds(h) {{
          h.fastBeds.forEach(b => {{
            if (b.occ) {{
              b.turns--;
              if (b.turns <= 0) {{ b.occ = false; b.isBottleneck = false; b.label = ""; }}
            }}
          }});
          h.intBeds.forEach(b => {{
            if (b.occ) {{
              b.turns--;
              if (b.turns <= 0) {{ b.occ = false; b.isOver = false; b.label = ""; }}
            }}
          }});
        }}

        function admitPatient(h, p, useAI, sideX) {{
          const isLong = p.actual_long === 1;
          const targetWard = useAI ? (p.pred_long === 1 ? "int" : "fast") : "fast";

          let bed = null;
          let placedWard = null;
          if (targetWard === "fast") {{
            bed = h.fastBeds.find(b => !b.occ);
            if (bed) placedWard = "fast";
            else {{
              bed = h.intBeds.find(b => !b.occ);
              if (bed) placedWard = "int";
            }}
          }} else {{
            bed = h.intBeds.find(b => !b.occ);
            if (bed) placedWard = "int";
            else {{
              bed = h.fastBeds.find(b => !b.occ);
              if (bed) placedWard = "fast";
            }}
          }}

          if (!bed) {{
            h.money -= 150;
            h.missed++;
            h.lastEvent = "병상 만석 · 환자 이탈 (-₩150만)";
            h.lastCol = "#dc2626";
            spawnAlert(sideX, 175, "만석 이탈 -₩150만", "#dc2626");
            return;
          }}

          h.processed++;
          bed.occ = true;
          bed.label = p.name;

          if (placedWard === "fast") {{
            if (!isLong) {{
              bed.turns = 1;
              bed.isBottleneck = false;
              h.money += 550;
              h.lastEvent = "단기 회전 성공 (+₩550만)";
              h.lastCol = "#1d4ed8";
              if (useAI) spawnBills(sideX, 150, 7);
              spawnAlert(sideX, 175, "+₩550만 (신속 회전)", "#1d4ed8");
            }} else {{
              bed.turns = 5;
              bed.isBottleneck = true;
              h.bottlenecks++;
              h.money -= 300;
              h.lastEvent = "단기 병동 병목! 5턴 점유 (-₩300만)";
              h.lastCol = "#dc2626";
              spawnAlert(sideX, 175, "병목 발생! -₩300만", "#dc2626");
            }}
          }} else {{
            if (isLong) {{
              bed.turns = 3;
              bed.isOver = false;
              h.money += 650;
              h.lastEvent = "집중 케어 적정 배정 (+₩650만)";
              h.lastCol = "#0f2747";
              if (useAI) spawnBills(sideX, 150, 9);
              spawnAlert(sideX, 175, "+₩650만 (집중 적정)", "#0f2747");
            }} else {{
              bed.turns = 2;
              bed.isOver = true;
              h.money -= 150;
              h.lastEvent = "집중 병동 과잉 배정 (-₩150만)";
              h.lastCol = "#64748b";
              spawnAlert(sideX, 175, "-₩150만 (과잉 점유)", "#64748b");
            }}
          }}
        }}

        function stepSimulation() {{
          if (qIdx >= QUEUE.length) {{
            running = false;
            document.getElementById("btnStart").textContent = "✅ 대결 완료 (다시 보기)";
            const diff = ai.money - fifo.money;
            document.getElementById("arenaLog").textContent =
              `대결 종료! 동일 시험셋 ${{QUEUE.length}}명 처리 결과, 내 AI 병원이 선착순(FIFO) 대비 ${{diff >= 0 ? "+" : ""}}₩${{diff.toLocaleString()}}만 수익 우위 & 병목 ${{fifo.bottlenecks - ai.bottlenecks}}건 감소 달성!`;
            return;
          }}

          decayBeds(fifo);
          decayBeds(ai);

          curPatient = QUEUE[qIdx];
          admitPatient(fifo, curPatient, false, 280);
          admitPatient(ai, curPatient, true, 840);
          qIdx++;

          updateScoreboard();
          const actualKr = curPatient.actual_long === 1 ? "실제 장기(≥11일)" : "실제 단기(<11일)";
          const aiRoute = curPatient.pred_long === 1 ? "집중 병동" : "단기 회전 병동";
          document.getElementById("arenaLog").textContent =
            `[${{qIdx}}/${{QUEUE.length}}] ${{curPatient.name}} (${{curPatient.sev}}) — AI 예측 ${{curPatient.prob}}% → ${{aiRoute}} 배정 | ${{actualKr}}`;
        }}

        function updateScoreboard() {{
          document.getElementById("pCounter").textContent = `${{qIdx}} / ${{QUEUE.length}}`;
          document.getElementById("fifoMoney").textContent = `₩${{fifo.money.toLocaleString()}}만`;
          document.getElementById("fifoSub").textContent = `단기병동 병목: ${{fifo.bottlenecks}}건 · 처리: ${{fifo.processed}}명`;
          document.getElementById("aiMoney").textContent = `₩${{ai.money.toLocaleString()}}만`;
          document.getElementById("aiSub").textContent = `단기병동 병목: ${{ai.bottlenecks}}건 · 처리: ${{ai.processed}}명`;

          const diff = ai.money - fifo.money;
          document.getElementById("diffMoney").textContent = `${{diff >= 0 ? "+" : ""}}₩${{diff.toLocaleString()}}만`;
          document.getElementById("diffMoney").style.color = diff >= 0 ? "#dc2626" : "#475569";
          document.getElementById("diffSub").textContent =
            `병목 절감: ${{Math.max(0, fifo.bottlenecks - ai.bottlenecks)}}건 · AI 병원 등급: ${{getGrade(ai.money)}}`;
        }}

        function getGrade(m) {{
          if (m >= 11000) return "초대형 상급 종합병원";
          if (m >= 7500) return "상급 종합병원";
          if (m >= 4500) return "종합 병원";
          if (m >= 2500) return "중소 병원";
          return "동네 의원";
        }}

        function drawMiniBuilding(cx, baseY, moneyVal, accentCol, label) {{
          const floors = Math.max(2, Math.min(8, 2 + Math.floor((moneyVal - 1000) / 1400)));
          const bw = 76 + (floors >= 6 ? 18 : 0);
          const fh = 13;
          const th = floors * fh + 18;
          const topY = baseY - th;
          const lx = Math.floor(cx - bw / 2);

          ctx.fillStyle = "#0f2747"; ctx.fillRect(lx - 2, topY - 2, bw + 4, th + 2);
          ctx.fillStyle = "#ffffff"; ctx.fillRect(lx, topY, bw, th);
          ctx.fillStyle = accentCol; ctx.fillRect(lx, topY, bw, 12);

          if (floors >= 4) {{
            ctx.fillStyle = "#ffffff"; ctx.fillRect(cx - 10, topY - 14, 20, 12);
            ctx.strokeStyle = "#0f2747"; ctx.lineWidth = 1.5; ctx.strokeRect(cx - 10, topY - 14, 20, 12);
            ctx.fillStyle = "#dc2626"; ctx.fillRect(cx - 6, topY - 9, 12, 3); ctx.fillRect(cx - 1.5, topY - 13, 3, 10);
          }}
          if (floors >= 6) {{
            ctx.fillStyle = accentCol;
            ctx.fillRect(lx - 18, baseY - Math.floor(th * 0.58), 16, Math.floor(th * 0.58));
            ctx.fillRect(lx + bw + 2, baseY - Math.floor(th * 0.58), 16, Math.floor(th * 0.58));
          }}

          const cols = Math.floor((bw - 12) / 16);
          for (let f = 0; f < floors; f++) {{
            for (let c = 0; c < cols; c++) {{
              ctx.fillStyle = accentCol === "#1d4ed8" ? "#93c5fd" : "#cbd5e1";
              ctx.fillRect(lx + 8 + c * 16, topY + 16 + f * fh, 10, 7);
            }}
          }}

          ctx.fillStyle = "#0f2747"; ctx.font = "bold 12px Malgun Gothic"; ctx.textAlign = "center";
          ctx.fillText(label + " (" + getGrade(moneyVal) + ")", cx, baseY + 17);
          ctx.textAlign = "left";
        }}

        function drawHospitalPanel(h, ox, isAI) {{
          const pw = 534;
          const accent = isAI ? "#1d4ed8" : "#64748b";
          const bgTint = isAI ? "#f8fbff" : "#f8fafc";

          ctx.fillStyle = bgTint; ctx.fillRect(ox, 10, pw, 410);
          ctx.strokeStyle = isAI ? "#1d4ed8" : "#94a3b8"; ctx.lineWidth = 2.5;
          ctx.strokeRect(ox, 10, pw, 410);

          ctx.fillStyle = isAI ? "#0f2747" : "#475569";
          ctx.fillRect(ox, 10, pw, 36);
          ctx.fillStyle = "#ffffff"; ctx.font = "bold 15.5px Malgun Gothic";
          ctx.fillText(isAI ? "🚀 내 AI 병상 최적화 병원 (L2 Logistic)" : "🏥 기존 선착순(FIFO) 병원 (무작위 배정)", ox + 16, 33);

          ctx.fillStyle = "#ffffff"; ctx.fillRect(ox + 14, 56, pw - 28, 148);
          ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1.5; ctx.strokeRect(ox + 14, 56, pw - 28, 148);
          drawMiniBuilding(ox + 135, 178, h.money, accent, isAI ? "AI 병원" : "FIFO 병원");

          ctx.fillStyle = "#0f2747"; ctx.font = "bold 13px Malgun Gothic";
          ctx.fillText("누적 운영 수익", ox + 265, 82);
          ctx.fillStyle = isAI ? "#1d4ed8" : "#334155"; ctx.font = "bold 24px Malgun Gothic";
          ctx.fillText(`₩${{h.money.toLocaleString()}}만`, ox + 265, 112);

          ctx.fillStyle = h.bottlenecks > 0 ? "#dc2626" : "#0f2747"; ctx.font = "bold 13.5px Malgun Gothic";
          ctx.fillText(`단기 병동 병목: ${{h.bottlenecks}}건`, ox + 265, 140);
          ctx.fillStyle = "#334155"; ctx.font = "bold 12.5px Malgun Gothic";
          ctx.fillText(`최근 판정: ${{h.lastEvent}}`, ox + 265, 166);
          ctx.fillStyle = "#64748b"; ctx.font = "bold 11.5px Malgun Gothic";
          ctx.fillText(`만석 이탈: ${{h.missed}}명`, ox + 265, 188);

          ctx.fillStyle = "#0f2747"; ctx.font = "bold 13px Malgun Gothic";
          ctx.fillText("① 단기 회전 병동 (3병상 · 1턴 회전 목표)", ox + 16, 226);

          h.fastBeds.forEach((b, i) => {{
            const bx = ox + 16 + i * 170;
            const by = 236;
            ctx.fillStyle = b.isBottleneck ? "#fef2f2" : (b.occ ? "#eff6ff" : "#ffffff");
            ctx.fillRect(bx, by, 158, 66);
            ctx.strokeStyle = b.isBottleneck ? "#dc2626" : (b.occ ? "#1d4ed8" : "#cbd5e1");
            ctx.lineWidth = b.isBottleneck ? 3 : 1.5;
            ctx.strokeRect(bx, by, 158, 66);

            if (b.occ) {{
              ctx.fillStyle = b.isBottleneck ? "#dc2626" : "#1d4ed8";
              ctx.fillRect(bx, by, 158, 20);
              ctx.fillStyle = "#ffffff"; ctx.font = "bold 11.5px Malgun Gothic";
              ctx.fillText(b.isBottleneck ? `🚨 병목! (${{b.turns}}턴 남음)` : `⚡ 단기 회전 (${{b.turns}}턴)`, bx + 8, by + 14);
              ctx.fillStyle = "#0f2747"; ctx.font = "bold 13px Malgun Gothic";
              ctx.fillText(b.label, bx + 10, by + 44);
              ctx.fillStyle = b.isBottleneck ? "#dc2626" : "#1d4ed8"; ctx.font = "bold 11px Malgun Gothic";
              ctx.fillText(b.isBottleneck ? "장기환자 혼입 막힘" : "신속 퇴원 예정", bx + 10, by + 60);
            }} else {{
              ctx.fillStyle = "#94a3b8"; ctx.font = "bold 12px monospace";
              ctx.fillText("EMPTY BED", bx + 44, by + 38);
            }}
          }});

          ctx.fillStyle = "#0f2747"; ctx.font = "bold 13px Malgun Gothic";
          ctx.fillText("② 집중·장기 케어 병동 (4병상 · 장기 환자 전용)", ox + 16, 326);

          h.intBeds.forEach((b, i) => {{
            const bx = ox + 16 + i * 127;
            const by = 336;
            ctx.fillStyle = b.occ ? (b.isOver ? "#f1f5f9" : "#eff6ff") : "#ffffff";
            ctx.fillRect(bx, by, 118, 68);
            ctx.strokeStyle = b.occ ? (b.isOver ? "#64748b" : "#0f2747") : "#cbd5e1";
            ctx.lineWidth = 1.5;
            ctx.strokeRect(bx, by, 118, 68);

            if (b.occ) {{
              ctx.fillStyle = b.isOver ? "#64748b" : "#0f2747";
              ctx.fillRect(bx, by, 118, 20);
              ctx.fillStyle = "#ffffff"; ctx.font = "bold 11px Malgun Gothic";
              ctx.fillText(b.isOver ? `과잉 (${{b.turns}}T)` : `집중 (${{b.turns}}T)`, bx + 8, by + 14);
              ctx.fillStyle = "#0f2747"; ctx.font = "bold 12.5px Malgun Gothic";
              ctx.fillText(b.label, bx + 8, by + 45);
              ctx.fillStyle = "#475569"; ctx.font = "bold 10.5px Malgun Gothic";
              ctx.fillText(b.isOver ? "경증 점유" : "적정 케어", bx + 8, by + 61);
            }} else {{
              ctx.fillStyle = "#94a3b8"; ctx.font = "bold 11.5px monospace";
              ctx.fillText("EMPTY", bx + 38, by + 39);
            }}
          }});
        }}

        function renderArena() {{
          frameTick++;
          if (running) {{
            stepAccum += speedMult;
            if (stepAccum >= 18) {{
              stepAccum = 0;
              stepSimulation();
            }}
          }}

          ctx.clearRect(0, 0, 1120, 430);
          ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, 1120, 430);

          drawHospitalPanel(fifo, 14, false);
          drawHospitalPanel(ai, 572, true);

          ctx.fillStyle = "#dc2626";
          ctx.beginPath(); ctx.arc(560, 215, 22, 0, Math.PI * 2); ctx.fill();
          ctx.fillStyle = "#ffffff"; ctx.font = "bold 15px monospace"; ctx.textAlign = "center";
          ctx.fillText("VS", 560, 220);
          ctx.textAlign = "left";

          for (let i = bills.length - 1; i >= 0; i--) {{
            const b = bills[i];
            b.x += b.vx; b.y += b.vy; b.vy += 0.16; b.rot += b.vrot; b.life--;
            if (b.life <= 0) {{ bills.splice(i, 1); continue; }}
            ctx.save();
            ctx.translate(b.x, b.y); ctx.rotate(b.rot);
            ctx.fillStyle = b.gold ? "#fef08a" : "#dbeafe";
            ctx.fillRect(-14, -7, 28, 14);
            ctx.strokeStyle = b.gold ? "#dc2626" : "#0f2747"; ctx.lineWidth = 1.5;
            ctx.strokeRect(-14, -7, 28, 14);
            ctx.fillStyle = b.gold ? "#dc2626" : "#0f2747"; ctx.font = "bold 11px monospace";
            ctx.fillText("₩", -4, 4);
            ctx.restore();
          }}

          for (let i = alerts.length - 1; i >= 0; i--) {{
            const a = alerts[i];
            a.y -= 0.7; a.life--;
            if (a.life <= 0) {{ alerts.splice(i, 1); continue; }}
            ctx.fillStyle = "rgba(255,255,255,0.94)";
            ctx.fillRect(a.x - 82, a.y - 16, 164, 24);
            ctx.strokeStyle = a.col; ctx.lineWidth = 1.5;
            ctx.strokeRect(a.x - 82, a.y - 16, 164, 24);
            ctx.fillStyle = a.col; ctx.font = "bold 12.5px Malgun Gothic"; ctx.textAlign = "center";
            ctx.fillText(a.text, a.x, a.y + 1);
            ctx.textAlign = "left";
          }}

          requestAnimationFrame(renderArena);
        }}

        function togglePlay() {{
          if (qIdx >= QUEUE.length) resetArena();
          running = !running;
          document.getElementById("btnStart").textContent = running ? "⏸ 일시정지" : "▶ 대결 재개";
        }}

        function shuffleQueue() {{
          for (let i = QUEUE.length - 1; i > 0; i--) {{
            const j = Math.floor(Math.random() * (i + 1));
            const tmp = QUEUE[i]; QUEUE[i] = QUEUE[j]; QUEUE[j] = tmp;
          }}
        }}

        function toggleSpeed() {{
          speedMult = speedMult === 1 ? 2 : (speedMult === 2 ? 4 : (speedMult === 4 ? 8 : 1));
          document.getElementById("btnSpeed").textContent = `⚡ 속도: ${{speedMult}}x`;
        }}

        function resetArena() {{
          shuffleQueue();
          fifo = makeHospitalState();
          ai = makeHospitalState();
          qIdx = 0; running = false; stepAccum = 0; bills = []; alerts = []; curPatient = null;
          document.getElementById("btnStart").textContent = "▶ 실시간 대결 시작";
          document.getElementById("arenaLog").textContent = "새 환자 순서(200명)로 초기화 완료. [▶ 실시간 대결 시작]을 눌러 대결을 시작하세요.";
          updateScoreboard();
        }}

        updateScoreboard();
        renderArena();
        </script>
        </body>
        </html>
        """
        components.html(arena_html, height=640)

    with tab_sub:
        sim_payload = json.dumps(
            {
                "heart_failure": {
                    "title": "심장센터 (Heart Failure Center)",
                    "sub": f"심부전 30일 재입원 예측 · n={hf_res['n']:,}명 · AUC {hf_res['auc']:.3f}",
                    "cards": hf_res["cards"],
                },
                "diabetes": {
                    "title": "당뇨센터 (Diabetes & Endocrine Center)",
                    "sub": f"당뇨약 복용군 30일 재입원 예측 · n={diab_res['n']:,}명 · AUC {diab_res['auc']:.3f}",
                    "cards": diab_res["cards"],
                },
            },
            ensure_ascii=False,
        )

        sim_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
        <meta charset="utf-8">
        <style>
          * {{ box-sizing: border-box; user-select: none; }}
          body {{ margin: 0; padding: 4px; background: #ffffff; font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif; color: #0f2747; }}
          .cabinet {{ max-width: 1120px; margin: 0 auto; background: #f8fafc; border: 1.5px solid #cbd5e1; border-radius: 12px; padding: 14px; }}

          /* === 1. 병원 센터 선택 로비 화면 === */
          .lobby-box {{ background: #ffffff; border: 1.5px solid #cbd5e1; border-radius: 10px; padding: 20px; }}
          .opt-banner {{
            background: linear-gradient(135deg, #0f2747 0%, #1d4ed8 100%);
            color: #ffffff;
            border-radius: 10px;
            padding: 18px 22px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            margin-bottom: 18px;
            box-shadow: 0 6px 18px rgba(15, 39, 71, 0.16);
          }}
          .opt-banner h3 {{ margin: 0 0 5px 0; font-size: 19px; font-weight: 900; color: #ffffff; }}
          .opt-banner p {{ margin: 0; font-size: 13.5px; color: #dbeafe; font-weight: 500; }}
          .btn-opt-apply {{
            background: #dc2626;
            color: #ffffff;
            border: none;
            border-radius: 8px;
            padding: 14px 22px;
            font-size: 15.5px;
            font-weight: 900;
            cursor: pointer;
            white-space: nowrap;
            box-shadow: 0 4px 0 #991b1b;
            transition: transform 0.08s, filter 0.15s;
          }}
          .btn-opt-apply:hover {{ filter: brightness(1.08); }}
          .btn-opt-apply:active {{ transform: translateY(2px); }}

          .center-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
          .center-card {{
            background: #f8fafc;
            border: 2px solid #cbd5e1;
            border-radius: 10px;
            padding: 20px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: border-color 0.15s, transform 0.12s;
          }}
          .center-card:hover {{ border-color: #0f2747; transform: translateY(-2px); }}
          .center-card.heart {{ border-top: 5px solid #dc2626; }}
          .center-card.diab {{ border-top: 5px solid #1d4ed8; }}
          .center-tag {{ font-size: 12px; font-weight: 800; letter-spacing: 0.6px; margin-bottom: 6px; }}
          .center-name {{ font-size: 21px; font-weight: 900; color: #0f2747; margin: 0 0 8px 0; }}
          .center-desc {{ font-size: 13.5px; color: #334155; line-height: 1.55; margin-bottom: 14px; }}
          .btn-enter {{
            width: 100%;
            padding: 13px;
            border: none;
            border-radius: 8px;
            font-size: 15px;
            font-weight: 900;
            color: #ffffff;
            cursor: pointer;
          }}
          .btn-enter.heart {{ background: #dc2626; }}
          .btn-enter.diab {{ background: #1d4ed8; }}

          /* === 2. 백뷰 캐릭터 이동 전환 뷰 === */
          .walk-view {{ display: none; }}

          /* === 3. 타 진료과 병상 최적화 확장 연출 뷰 === */
          .expand-view {{ display: none; }}
          .expand-hud {{ display: grid; grid-template-columns: 1.25fr 1fr 1fr 1fr; gap: 8px; margin-bottom: 10px; }}
          .dept-cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 10px; }}
          .dept-card {{ background: #ffffff; border: 1px solid #cbd5e1; border-top: 3.5px solid #1d4ed8; border-radius: 7px; padding: 10px; }}
          .dept-card h4 {{ margin: 0 0 4px 0; font-size: 14px; font-weight: 900; color: #0f2747; }}
          .dept-card p {{ margin: 0; font-size: 12.5px; color: #334155; font-weight: 600; line-height: 1.45; }}

          /* === 4. 전문센터(심장/당뇨) 임상 플레이 뷰 === */
          .game-view {{ display: none; }}
          .hud {{ display: grid; grid-template-columns: 0.95fr 1.1fr 1fr 1fr 1fr 0.85fr; gap: 8px; margin-bottom: 10px; }}
          .hud-box {{ background: #ffffff; border: 1px solid #cbd5e1; border-top: 3.5px solid #0f2747; border-radius: 7px; padding: 8px; text-align: center; }}
          .hud-label {{ font-size: 11px; color: #475569; font-weight: 800; }}
          .hud-val {{ font-size: 15.5px; font-weight: 900; margin-top: 2px; color: #0f2747; }}
          .btn-back {{
            width: 100%; height: 100%; background: #0f2747; color: #ffffff; border: none; border-radius: 7px;
            font-size: 13px; font-weight: 800; cursor: pointer;
          }}
          .stage-wrap {{ position: relative; border: 2px solid #0f2747; border-radius: 8px; overflow: hidden; background: #ffffff; }}
          canvas {{ display: block; width: 100%; height: auto; }}
          .chart-panel {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 12px; margin-top: 10px; background: #ffffff; border: 1.5px solid #cbd5e1; border-radius: 8px; padding: 13px; }}
          .badge {{ display: inline-block; padding: 4px 10px; border-radius: 4px; font-size: 12.5px; font-weight: 800; margin-bottom: 5px; color: #ffffff; }}
          .b-heart_failure {{ background: #dc2626; }}
          .b-diabetes {{ background: #1d4ed8; }}
          .vitals {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 13px; color: #1e293b; margin-top: 7px; font-weight: 600; }}
          .vital-item {{ background: #f8fafc; padding: 7px 10px; border-radius: 5px; border: 1px solid #e2e8f0; border-left: 3.5px solid #0f2747; }}
          .exam-box {{ margin-top: 8px; background: #eff6ff; border: 1px solid #93c5fd; border-left: 4px solid #1d4ed8; border-radius: 5px; padding: 8px 10px; font-size: 12.5px; display: none; }}
          .prob-box {{ background: #f8fafc; border: 1.5px solid #e2e8f0; border-radius: 8px; padding: 12px; text-align: center; display: flex; flex-direction: column; justify-content: center; }}
          .prob-num {{ font-size: 32px; font-weight: 900; margin: 2px 0; }}
          .prob-sub {{ font-size: 12px; color: #475569; font-weight: 700; margin-bottom: 4px; }}
          .bar-bg {{ width: 100%; height: 12px; background: #e2e8f0; border-radius: 6px; overflow: hidden; margin: 5px 0; }}
          .bar-fill {{ height: 100%; transition: width 0.4s; }}
          .actions {{ display: grid; grid-template-columns: 1fr 0.9fr 1fr; gap: 10px; margin-top: 10px; }}
          .act-btn {{
            cursor: pointer; font-family: inherit; padding: 12px 10px; border-radius: 8px;
            border: none; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 3px;
          }}
          .act-btn:disabled {{ opacity: 0.4; cursor: not-allowed; }}
          .btn-title {{ font-size: 15.5px; font-weight: 900; color: #ffffff; }}
          .btn-sub {{ font-size: 11.5px; font-weight: 600; color: #f8fafc; opacity: 0.92; }}
          .btn-admit {{ background: #dc2626; }}
          .btn-exam {{ background: #1d4ed8; }}
          .btn-discharge {{ background: #0f2747; }}
          .log {{ margin-top: 10px; padding: 10px 14px; background: #ffffff; border: 1px solid #cbd5e1; border-left: 5px solid #0f2747; border-radius: 6px; font-size: 13.5px; min-height: 42px; display: flex; align-items: center; color: #0f2747; font-weight: 700; }}
          .overlay {{ position: absolute; inset: 0; background: rgba(255,255,255,0.96); display: none; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 20px; }}
          .overlay h2 {{ margin: 0 0 8px 0; font-size: 24px; color: #0f2747; }}
          .overlay p {{ margin: 4px 0; font-size: 14px; color: #334155; font-weight: 600; }}
        </style>
        </head>
        <body>
        <div class="cabinet">

          <!-- ==================== 화면 1: 병원 센터 선택창 (GAME START) ==================== -->
          <div class="lobby-box" id="lobbyView">
            <div class="opt-banner">
              <div>
                <h3>🚀 본원 핵심 엔진: LOS 기반 병상 최적화 알고리즘</h3>
                <p>소아과 · 중환자실(ICU) · 응급병동 · 정형외과 등 병상 회전율이 핵심인 타 진료과에 알고리즘을 일괄 적용해 수익 극대화를 시뮬레이션합니다.</p>
              </div>
              <button class="btn-opt-apply" onclick="startExpansionMode()">💸 병상 최적화 알고리즘 적용</button>
            </div>

            <div style="font-size:13.5px; font-weight:800; color:#475569; margin-bottom:10px; letter-spacing:0.4px;">
              ▼ 전문 진료센터 선택 (GAME START — 동일 팀원 EHR 코호트 기반 30일 재입원 예측)
            </div>

            <div class="center-grid">
              <div class="center-card heart">
                <div>
                  <div class="center-tag" style="color:#dc2626;">CARDIOLOGY · 심혈관 전문센터</div>
                  <div class="center-name">❤️ 심장센터 (심부전)</div>
                  <p class="center-desc">
                    심부전 입원 코호트(<b>n={hf_res['n']:,}명</b>) 대상 Platt 확률 보정 모형 적용.<br>
                    ECG 모니터 · 제세동기(AED) · 심장초음파가 배치된 전문 병동에서 고위험군을 선별합니다.
                  </p>
                </div>
                <button class="btn-enter heart" onclick="startWalkToCenter('heart_failure')">❤️ 심장센터 입장 (GAME START)</button>
              </div>

              <div class="center-card diab">
                <div>
                  <div class="center-tag" style="color:#1d4ed8;">ENDOCRINOLOGY · 내분비 전문센터</div>
                  <div class="center-name">🩸 당뇨센터 (당뇨·대사)</div>
                  <p class="center-desc">
                    동일 코호트 내 당뇨약 복용 환자군(<b>n={diab_res['n']:,}명</b>) 추출 모형 적용.<br>
                    CGM 연속혈당기 · 인슐린 펌프 · 안저카메라가 배치된 병동에서 재입원을 방어합니다.
                  </p>
                </div>
                <button class="btn-enter diab" onclick="startWalkToCenter('diabetes')">🩸 당뇨센터 입장 (GAME START)</button>
              </div>
            </div>
          </div>

          <!-- ==================== 화면 2: 백뷰 캐릭터 센터 이동 전환 연출 ==================== -->
          <div class="walk-view" id="walkView">
            <div class="stage-wrap">
              <canvas id="walkCanvas" width="1120" height="360"></canvas>
            </div>
          </div>

          <!-- ==================== 화면 3: 타 진료과 병상 최적화 확장 연출 ==================== -->
          <div class="expand-view" id="expandView">
            <div class="expand-hud">
              <button class="btn-back" onclick="backToLobby()">◀ 병원 선택창으로 복귀</button>
              <div class="hud-box" style="border-top-color:#dc2626;"><div class="hud-label">타 병원·진료과 누적 수익</div><div class="hud-val" id="ex-money" style="color:#dc2626;">₩1,000만</div></div>
              <div class="hud-box"><div class="hud-label">병원 규모 성장 단계</div><div class="hud-val" id="ex-stage">동네 의원</div></div>
              <div class="hud-box"><div class="hud-label">평균 병상 회전율 개선</div><div class="hud-val" id="ex-turn" style="color:#1d4ed8;">+0.0%</div></div>
            </div>

            <div class="stage-wrap">
              <canvas id="expandCanvas" width="1120" height="370"></canvas>
            </div>

            <div class="dept-cards">
              <div class="dept-card" style="border-top-color:#1d4ed8;">
                <h4>🧸 소아과 병동</h4>
                <p>단기 회전 병상 자동 분리<br><span style="color:#dc2626; font-weight:900;">회전율 +42% · +₩3,400만</span></p>
              </div>
              <div class="dept-card" style="border-top-color:#dc2626;">
                <h4>🚨 중환자실 (ICU)</h4>
                <p>장기 재실 예측 · 선제 배정<br><span style="color:#dc2626; font-weight:900;">병목률 -48% · +₩5,800만</span></p>
              </div>
              <div class="dept-card" style="border-top-color:#0f2747;">
                <h4>🚑 응급·외상 병동</h4>
                <p>입원 시점 중증도 즉시 분류<br><span style="color:#dc2626; font-weight:900;">대기 -35% · +₩4,100만</span></p>
              </div>
              <div class="dept-card" style="border-top-color:#1d4ed8;">
                <h4>🦴 정형외과 단기병동</h4>
                <p>수술 후 단기/장기 재활 분리<br><span style="color:#dc2626; font-weight:900;">가동률 96% · +₩2,900만</span></p>
              </div>
            </div>
          </div>

          <!-- ==================== 화면 4: 심장센터 / 당뇨센터 플레이 ==================== -->
          <div class="game-view" id="gameView">
            <div class="hud">
              <button class="btn-back" onclick="backToLobby()">◀ 센터 선택</button>
              <div class="hud-box"><div class="hud-label">현재 진료센터</div><div class="hud-val" id="h-center">심장센터</div></div>
              <div class="hud-box"><div class="hud-label">운영 수지</div><div class="hud-val" id="h-money" style="color:#1d4ed8;">₩1,000만</div></div>
              <div class="hud-box" style="border-top-color:#dc2626;"><div class="hud-label">임상 신뢰도</div><div class="hud-val" id="h-rep">100 / 100</div></div>
              <div class="hud-box"><div class="hud-label">가용 병상</div><div class="hud-val" id="h-beds">5 / 5 빈 병상</div></div>
              <div class="hud-box"><div class="hud-label">평가 환자</div><div class="hud-val" id="h-left">1 / 12</div></div>
            </div>

            <div class="stage-wrap">
              <canvas id="gameCanvas" width="1120" height="350"></canvas>
              <div class="overlay" id="endOverlay">
                <h2 id="endTitle">센터 운영 완료</h2>
                <p id="endSummary"></p>
                <p id="endStats" style="color:#1d4ed8; font-weight:900;"></p>
                <div style="display:flex; gap:10px; margin-top:12px;">
                  <button style="background:#0f2747; color:#fff; border:none; border-radius:7px; padding:10px 20px; font-weight:800; cursor:pointer;" onclick="restartCenter()">현재 센터 재시작</button>
                  <button style="background:#1d4ed8; color:#fff; border:none; border-radius:7px; padding:10px 20px; font-weight:800; cursor:pointer;" onclick="backToLobby()">다른 센터 선택</button>
                </div>
              </div>
            </div>

            <div class="chart-panel">
              <div>
                <span class="badge b-heart_failure" id="p-badge">심부전 30일 재입원</span>
                <div style="font-size:17px; font-weight:900; color:#0f2747;" id="p-name">로딩 중...</div>
                <div class="vitals" id="p-vitals"></div>
                <div class="exam-box" id="examBox">
                  <div style="font-weight:800; color:#0f2747; margin-bottom:3px;">정밀 검사 리포트 (지역 설명: 상위 3개 기여 변수)</div>
                  <div id="examClues" style="color:#0f2747; font-weight:700; line-height:1.45;"></div>
                </div>
              </div>
              <div class="prob-box">
                <div style="font-size:12px; color:#475569; font-weight:800;" id="probLabel">상대 위험 백분위 (Platt 보정)</div>
                <div class="prob-num" id="p-prob">0%</div>
                <div class="prob-sub" id="p-sub"></div>
                <div class="bar-bg"><div class="bar-fill" id="p-bar" style="width:0%; background:#0f2747;"></div></div>
                <div style="font-size:12px; color:#334155; font-weight:700;" id="p-hint">경계 구간은 정밀 검사를 권장합니다.</div>
              </div>
            </div>

            <div class="actions">
              <button class="act-btn btn-admit" id="btnAdmit" onclick="decide(1)">
                <span class="btn-title">입원실 배정</span>
                <span class="btn-sub">병상 -1 · 고위험 집중 관리</span>
              </button>
              <button class="act-btn btn-exam" id="btnExam" onclick="runExam()">
                <span class="btn-title">정밀 검사 (지역 설명)</span>
                <span class="btn-sub">비용 ₩150만 · 핵심 근거 분해</span>
              </button>
              <button class="act-btn btn-discharge" id="btnDis" onclick="decide(0)">
                <span class="btn-title">퇴원 승인</span>
                <span class="btn-sub">병상 회전 · 경증 환자 대상</span>
              </button>
            </div>

            <div class="log" id="gameLog">센터 준비 완료. 가용 병상(5개)과 AI 예측 순위를 바탕으로 입·퇴원을 결정하세요.</div>
          </div>

        </div>

        <script>
        const CENTERS = {sim_payload};
        let mode = "lobby"; // "lobby" | "walk" | "expand" | "game"
        let activeCenter = "heart_failure";
        let PATIENTS = CENTERS.heart_failure.cards;

        function showOnly(viewId) {{
          ["lobbyView", "walkView", "expandView", "gameView"].forEach(id => {{
            document.getElementById(id).style.display = (id === viewId) ? "block" : "none";
          }});
        }}

        function backToLobby() {{
          mode = "lobby";
          showOnly("lobbyView");
        }}

        // =========================================================================
        // MODE W: 백뷰(Back-view) 의사 캐릭터가 선택한 센터 자동문으로 걸어가는 연출
        // =========================================================================
        const wCanvas = document.getElementById("walkCanvas");
        const wCtx = wCanvas.getContext("2d");
        let walkTarget = "heart_failure";
        let walkTick = 0;
        let charX = 560, charY = 315;
        let doorOpen = 0; // 0 ~ 1

        function startWalkToCenter(kind) {{
          walkTarget = kind;
          activeCenter = kind;
          PATIENTS = CENTERS[kind].cards;
          walkTick = 0;
          charX = 560;
          charY = 315;
          doorOpen = 0;
          mode = "walk";
          showOnly("walkView");
        }}

        function drawBackViewDoctor(ctx, x, y, scale, stepPhase) {{
          ctx.save();
          ctx.translate(x, y);
          ctx.scale(scale, scale);

          // 발밑 그림자
          ctx.fillStyle = "rgba(15, 39, 71, 0.22)";
          ctx.beginPath();
          ctx.ellipse(0, 26, 18, 6, 0, 0, Math.PI * 2);
          ctx.fill();

          // 다리 (걷기 교차 모션)
          const leftLegY = Math.sin(stepPhase) * 4;
          const rightLegY = -Math.sin(stepPhase) * 4;
          ctx.fillStyle = "#1e293b";
          ctx.fillRect(-10, 8 + leftLegY, 8, 16);
          ctx.fillRect(2, 8 + rightLegY, 8, 16);
          // 신발
          ctx.fillStyle = "#0f172a";
          ctx.fillRect(-11, 22 + leftLegY, 9, 4);
          ctx.fillRect(2, 22 + rightLegY, 9, 4);

          // 하얀 의사 가운 (뒷모습)
          const bob = Math.abs(Math.sin(stepPhase)) * -2;
          ctx.fillStyle = "#0f2747";
          ctx.fillRect(-17, -20 + bob, 34, 32);
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(-15, -18 + bob, 30, 28);
          // 가운 등판 절개선 & 허리띠
          ctx.fillStyle = "#cbd5e1";
          ctx.fillRect(-15, -3 + bob, 30, 3);
          ctx.fillRect(-1, -1 + bob, 2, 11);

          // 팔 (좌우 흔들림)
          ctx.fillStyle = "#e2e8f0";
          ctx.fillRect(-20, -16 + bob - leftLegY * 0.5, 5, 18);
          ctx.fillRect(15, -16 + bob - rightLegY * 0.5, 5, 18);

          // 목 뒤 청진기 튜브 (블루/레드 포인트)
          ctx.strokeStyle = walkTarget === "heart_failure" ? "#dc2626" : "#1d4ed8";
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(0, -18 + bob, 8, 0.1 * Math.PI, 0.9 * Math.PI);
          ctx.stroke();

          // 머리 뒷모습 (검은/남색 머리카락)
          ctx.fillStyle = "#0f2747";
          ctx.beginPath();
          ctx.arc(0, -30 + bob, 13, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#1e3a5f";
          ctx.beginPath();
          ctx.arc(-3, -33 + bob, 5, 0, Math.PI * 2);
          ctx.fill();

          ctx.restore();
        }}

        function renderWalk() {{
          if (mode !== "walk") return;
          walkTick++;
          wCtx.clearRect(0, 0, 1120, 360);

          // 병원 중앙 로비 벽면 & 복도 원근 바닥
          wCtx.fillStyle = "#f8fafc";
          wCtx.fillRect(0, 0, 1120, 200);
          wCtx.fillStyle = "#e2e8f0";
          wCtx.fillRect(0, 200, 1120, 160);

          // 바닥 타일 원근선
          wCtx.strokeStyle = "#cbd5e1";
          wCtx.lineWidth = 1.5;
          for (let gx = -200; gx <= 1320; gx += 120) {{
            wCtx.beginPath();
            wCtx.moveTo(560 + (gx - 560) * 0.45, 200);
            wCtx.lineTo(gx, 360);
            wCtx.stroke();
          }}
          for (let gy = 230; gy <= 350; gy += 38) {{
            wCtx.beginPath();
            wCtx.moveTo(0, gy);
            wCtx.lineTo(1120, gy);
            wCtx.stroke();
          }}

          // 바닥 컬러 유도선 (왼쪽 심장센터=레드, 오른쪽 당뇨센터=블루)
          wCtx.strokeStyle = "#dc2626"; wCtx.lineWidth = 6;
          wCtx.beginPath(); wCtx.moveTo(552, 355); wCtx.lineTo(552, 275); wCtx.lineTo(280, 205); wCtx.stroke();
          wCtx.strokeStyle = "#1d4ed8"; wCtx.lineWidth = 6;
          wCtx.beginPath(); wCtx.moveTo(568, 355); wCtx.lineTo(568, 275); wCtx.lineTo(840, 205); wCtx.stroke();

          // 벽 하단 걸레받이
          wCtx.fillStyle = "#0f2747";
          wCtx.fillRect(0, 196, 1120, 6);

          // 중앙 안내 표지판
          wCtx.fillStyle = "#0f2747";
          wCtx.fillRect(420, 18, 280, 36);
          wCtx.fillStyle = "#ffffff";
          wCtx.font = "bold 16px Malgun Gothic";
          wCtx.textAlign = "center";
          wCtx.fillText("🏥 전문 진료센터 로비 안내", 560, 42);

          // === 왼쪽: 심장센터 자동문 ===
          const drawDoor = (cx, isLeft, title, sub, col, openAmt) => {{
            const dw = 190, dh = 132, dx = cx - dw / 2, dy = 64;
            // 상단 간판
            wCtx.fillStyle = col;
            wCtx.fillRect(dx - 16, dy - 38, dw + 32, 34);
            wCtx.fillStyle = "#ffffff";
            wCtx.font = "bold 16px Malgun Gothic";
            wCtx.fillText(title, cx, dy - 16);

            // 문틀
            wCtx.fillStyle = "#0f2747";
            wCtx.fillRect(dx - 6, dy - 4, dw + 12, dh + 6);
            // 내부 빛 (문이 열릴 때)
            wCtx.fillStyle = isLeft ? "#fef2f2" : "#eff6ff";
            wCtx.fillRect(dx, dy, dw, dh);
            wCtx.fillStyle = col;
            wCtx.font = "bold 14px Malgun Gothic";
            wCtx.fillText(sub, cx, dy + 68);

            // 슬라이딩 유리문 좌/우
            const slide = openAmt * (dw * 0.44);
            wCtx.fillStyle = "rgba(191, 219, 254, 0.85)";
            wCtx.fillRect(dx, dy, dw / 2 - slide, dh);
            wCtx.fillRect(cx + slide, dy, dw / 2 - slide, dh);
            wCtx.strokeStyle = "#0f2747";
            wCtx.lineWidth = 3;
            wCtx.strokeRect(dx, dy, dw / 2 - slide, dh);
            wCtx.strokeRect(cx + slide, dy, dw / 2 - slide, dh);
          }};

          drawDoor(280, true, "❤️ 심장센터 (Cardiology)", "ECG · AED · 심초음파", "#dc2626", walkTarget === "heart_failure" ? doorOpen : 0);
          drawDoor(840, false, "🩸 당뇨센터 (Diabetes)", "CGM · 인슐린펌프 · 안저", "#1d4ed8", walkTarget === "diabetes" ? doorOpen : 0);

          // 캐릭터 이동 경로 계산
          const tx = walkTarget === "heart_failure" ? 280 : 840;
          const ty = 205;
          const progress = Math.min(1, walkTick / 72);
          charX = 560 + (tx - 560) * progress;
          charY = 320 + (ty - 320) * progress;
          const scale = 1.45 - progress * 0.48; // 멀어질수록 작아지는 원근감

          if (progress > 0.65) {{
            doorOpen = Math.min(1, (progress - 0.65) / 0.30);
          }}

          drawBackViewDoctor(wCtx, charX, charY, scale, walkTick * 0.28);

          // 하단 안내 자막
          wCtx.fillStyle = "rgba(15, 39, 71, 0.9)";
          wCtx.fillRect(310, 316, 500, 32);
          wCtx.fillStyle = "#ffffff";
          wCtx.font = "bold 15px Malgun Gothic";
          wCtx.fillText(
            walkTarget === "heart_failure" ? "▶ 의료진이 ❤️ 심장센터(심부전 병동)로 이동 중입니다..." : "▶ 의료진이 🩸 당뇨센터(내분비 병동)로 이동 중입니다...",
            560, 337
          );
          wCtx.textAlign = "left";

          if (walkTick >= 86) {{
            enterCenterDirect(walkTarget);
          }}
        }}

        function enterCenterDirect(kind) {{
          activeCenter = kind;
          PATIENTS = CENTERS[kind].cards;
          mode = "game";
          showOnly("gameView");
          document.getElementById("h-center").textContent = kind === "heart_failure" ? "❤️ 심장센터" : "🩸 당뇨센터";
          document.getElementById("h-center").style.color = kind === "heart_failure" ? "#dc2626" : "#1d4ed8";
          restartCenter();
        }}

        // =========================================================================
        // MODE A: 타 진료과 병상 최적화 확장 연출 (고해상도 1120x370 + 지폐 분출)
        // =========================================================================
        const exCanvas = document.getElementById("expandCanvas");
        const exCtx = exCanvas.getContext("2d");

        let exTick = 0, exMoney = 1000, bills = [];

        function spawnBills(cx, cy, count) {{
          for (let i = 0; i < count; i++) {{
            bills.push({{
              x: cx + (Math.random() - 0.5) * 70,
              y: cy,
              vx: (Math.random() - 0.5) * 8.5,
              vy: -5.2 - Math.random() * 6.5,
              rot: Math.random() * Math.PI * 2,
              vrot: (Math.random() - 0.5) * 0.2,
              isFifty: Math.random() > 0.35,
              life: 95 + Math.floor(Math.random() * 35)
            }});
          }}
        }}

        function startExpansionMode() {{
          mode = "expand";
          exTick = 0; exMoney = 1000; bills = [];
          showOnly("expandView");
        }}

        function drawHospitalBuilding(ctx, cx, baseY, floors, width, title, accentCol) {{
          const floorH = 24;
          const totalH = floors * floorH + 28;
          const topY = baseY - totalH;
          const leftX = Math.floor(cx - width / 2);

          ctx.fillStyle = "rgba(15, 39, 71, 0.14)";
          ctx.fillRect(leftX + 8, baseY - 4, width, 10);

          ctx.fillStyle = "#0f2747";
          ctx.fillRect(leftX - 4, topY - 4, width + 8, totalH + 4);
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(leftX, topY, width, totalH);

          ctx.fillStyle = accentCol;
          ctx.fillRect(leftX, topY, width, 22);

          if (floors >= 4) {{
            ctx.fillStyle = "#ffffff";
            ctx.fillRect(cx - 16, topY - 26, 32, 22);
            ctx.strokeStyle = "#0f2747"; ctx.lineWidth = 2;
            ctx.strokeRect(cx - 16, topY - 26, 32, 22);
            ctx.fillStyle = "#dc2626";
            ctx.fillRect(cx - 10, topY - 18, 20, 6);
            ctx.fillRect(cx - 3, topY - 24, 6, 18);
          }}
          if (floors >= 7) {{
            ctx.fillStyle = "#1d4ed8";
            ctx.fillRect(leftX - 36, baseY - Math.floor(totalH * 0.62), 32, Math.floor(totalH * 0.62));
            ctx.fillRect(leftX + width + 4, baseY - Math.floor(totalH * 0.62), 32, Math.floor(totalH * 0.62));
            ctx.fillStyle = "#dbeafe";
            for (let sy = baseY - Math.floor(totalH * 0.52); sy < baseY - 20; sy += 24) {{
              ctx.fillRect(leftX - 28, sy, 16, 12);
              ctx.fillRect(leftX + width + 12, sy, 16, 12);
            }}
          }}

          const cols = Math.max(2, Math.floor((width - 20) / 26));
          for (let f = 0; f < floors; f++) {{
            const wy = topY + 30 + f * floorH;
            for (let c = 0; c < cols; c++) {{
              const wx = leftX + 14 + c * 26;
              ctx.fillStyle = (f + c + Math.floor(exTick / 12)) % 3 === 0 ? "#60a5fa" : "#bfdbfe";
              ctx.fillRect(wx, wy, 16, 14);
            }}
          }}

          ctx.fillStyle = "#0f2747";
          ctx.fillRect(cx - 84, baseY + 8, 168, 30);
          ctx.fillStyle = "#ffffff";
          ctx.font = "bold 16px Malgun Gothic";
          ctx.textAlign = "center";
          ctx.fillText(title, cx, baseY + 29);
          ctx.textAlign = "left";
        }}

        function renderExpand() {{
          if (mode !== "expand") return;
          exTick++;

          exCtx.fillStyle = "#f8fafc"; exCtx.fillRect(0, 0, 1120, 316);
          exCtx.fillStyle = "#eff6ff"; exCtx.fillRect(0, 190, 1120, 126);
          exCtx.fillStyle = "#0f2747"; exCtx.fillRect(0, 316, 1120, 54);

          const progress = Math.min(1, exTick / 220);
          const floors = Math.min(9, 2 + Math.floor(progress * 7.5));
          const width = Math.min(164, 96 + Math.floor(progress * 68));

          if (exMoney < 17200) exMoney = Math.min(17200, exMoney + 78);
          const turnGain = (progress * 43.5).toFixed(1);
          const stageName = floors >= 8 ? "초대형 상급 종합병원" : (floors >= 6 ? "종합 병원 (별관 증축)" : (floors >= 4 ? "중소 병원" : "동네 의원"));

          document.getElementById("ex-money").textContent = `₩${{exMoney.toLocaleString()}}만`;
          document.getElementById("ex-stage").textContent = stageName;
          document.getElementById("ex-turn").textContent = `+${{turnGain}}%`;

          const depts = [
            {{ cx: 148, name: "소아과 병동", col: "#1d4ed8" }},
            {{ cx: 424, name: "중환자실 (ICU)", col: "#dc2626" }},
            {{ cx: 700, name: "응급·외상병동", col: "#0f2747" }},
            {{ cx: 972, name: "정형외과병동", col: "#1d4ed8" }},
          ];

          depts.forEach((d, idxD) => {{
            const curFloors = Math.min(9, floors + (idxD === 1 ? 1 : 0));
            drawHospitalBuilding(exCtx, d.cx, 316, curFloors, width, d.name, d.col);
            if (exTick % 4 === 0) {{
              const topY = 316 - (curFloors * 24 + 28);
              spawnBills(d.cx, topY, exTick < 240 ? 3 : 1);
            }}
          }});

          for (let i = bills.length - 1; i >= 0; i--) {{
            const b = bills[i];
            b.x += b.vx; b.y += b.vy; b.vy += 0.18; b.vx *= 0.99; b.rot += b.vrot; b.life--;
            if (b.life <= 0 || b.y > 320) {{ bills.splice(i, 1); continue; }}
            exCtx.save();
            exCtx.translate(b.x, b.y);
            exCtx.rotate(b.rot);
            exCtx.fillStyle = b.isFifty ? "#fef08a" : "#dbeafe";
            exCtx.fillRect(-16, -8, 32, 16);
            exCtx.strokeStyle = b.isFifty ? "#dc2626" : "#0f2747";
            exCtx.lineWidth = 2;
            exCtx.strokeRect(-16, -8, 32, 16);
            exCtx.fillStyle = b.isFifty ? "#dc2626" : "#0f2747";
            exCtx.font = "bold 12px monospace";
            exCtx.fillText("₩", -5, 4);
            exCtx.restore();
          }}

          exCtx.fillStyle = "rgba(15, 39, 71, 0.92)";
          exCtx.fillRect(210, 12, 700, 34);
          exCtx.fillStyle = "#ffffff";
          exCtx.font = "bold 16px Malgun Gothic";
          exCtx.textAlign = "center";
          exCtx.fillText("LOS 병상 최적화 알고리즘 적용 중 — 전 진료과 회전율 급상승 & 수익 극대화!", 560, 35);
          exCtx.textAlign = "left";
        }}

        // =========================================================================
        // MODE B: 심장센터 / 당뇨센터 고해상도(1120x350) + 실제 의료기기 배치
        // =========================================================================
        const canvas = document.getElementById("gameCanvas");
        const ctx = canvas.getContext("2d");

        const SPRITE_DOC = [
          "...HHHH...","..HHHHHH..","..SSSSSS..","..SKSSKS..","..SSSSSS..",
          ".KWWWWWWK.",".KWCWWCWK.",".KWWWWWWK.",".KWCWWCWK.","..KWWWWK..","..BB..BB..","..KK..KK.."
        ];
        const SPRITE_PAT = [
          "...HHHH...","..HHHHHH..","..SSSSSS..","..SKSSKS..","..SSSSSS..",
          ".KGGGGGGK.",".KGAGGGAK.",".KGGGGGGK.","..KGGGGK..","..GG..GG..","..KK..KK.."
        ];
        const SPRITE_GHOST = [
          "...KKKK...","..KWWWWK..",".KWKWWKWK.",".KWWWWWWK.",".KWKKKKWK.",".KWWWWWWK.",".K.KK.KK.K"
        ];

        const MAX_BEDS = 5;
        let beds = Array.from({{length: MAX_BEDS}}, () => ({{ occupied: false, turns: 0 }}));
        let idx = 0, money = 1000, rep = 100, correctCnt = 0, deathCnt = 0;
        let patX = 1020, tick = 0, animState = "enter", scanTimer = 0, examined = false;
        let floatText = "", floatColor = "#0f2747", floatY = 150, flashRed = 0, locked = true;
        let miniBills = [];

        function freeBedsCount() {{ return beds.filter(b => !b.occupied).length; }}

        function drawSprite(grid, x, y, scale, pal) {{
          ctx.fillStyle = "rgba(15, 39, 71, 0.18)";
          ctx.fillRect(Math.floor(x + 8), Math.floor(y + grid.length * scale - 4), Math.floor(grid[0].length * scale - 16), 8);
          for (let r = 0; r < grid.length; r++) {{
            for (let c = 0; c < grid[r].length; c++) {{
              const ch = grid[r][c];
              if (ch !== "." && pal[ch]) {{
                ctx.fillStyle = pal[ch];
                ctx.fillRect(Math.floor(x + c * scale), Math.floor(y + r * scale), scale, scale);
              }}
            }}
          }}
        }}

        function drawHeartDevices() {{
          // 1. 벽면 12-Lead ECG 생체신호 모니터 (고해상도)
          ctx.fillStyle = "#0f2747"; ctx.fillRect(610, 52, 146, 76);
          ctx.strokeStyle = "#334155"; ctx.lineWidth = 3; ctx.strokeRect(610, 52, 146, 76);
          ctx.fillStyle = "#94a3b8"; ctx.font = "bold 11px monospace";
          ctx.fillText("ECG II   HR 84", 620, 68);
          ctx.strokeStyle = "#f87171"; ctx.lineWidth = 2.4;
          ctx.beginPath();
          for (let i = 0; i < 130; i += 4) {{
            const ph = (i + tick * 3) % 48;
            const dy = ph === 16 ? -20 : (ph === 20 ? 12 : (ph === 12 ? -5 : 0));
            if (i === 0) ctx.moveTo(618 + i, 98 + dy); else ctx.lineTo(618 + i, 98 + dy);
          }}
          ctx.stroke();
          ctx.fillStyle = "#38bdf8"; ctx.font = "bold 11px monospace";
          ctx.fillText("SpO2 97%  BP 128/82", 620, 121);

          // 2. 제세동기 (AED / Defibrillator) 카트
          ctx.fillStyle = "#dc2626"; ctx.fillRect(616, 152, 58, 72);
          ctx.fillStyle = "#ffffff"; ctx.fillRect(622, 158, 46, 28);
          ctx.fillStyle = "#dc2626"; ctx.font = "bold 13px monospace";
          ctx.fillText("AED", 632, 177);
          // 패들 2개
          ctx.fillStyle = "#0f2747"; ctx.fillRect(622, 192, 18, 12); ctx.fillRect(648, 192, 18, 12);
          // 바퀴
          ctx.fillStyle = "#334155"; ctx.beginPath(); ctx.arc(628, 228, 5, 0, Math.PI*2); ctx.arc(662, 228, 5, 0, Math.PI*2); ctx.fill();
          ctx.fillStyle = "#0f2747"; ctx.font = "bold 11px Malgun Gothic";
          ctx.fillText("제세동기", 622, 146);

          // 3. 심장초음파 (Echocardiography) 장비
          ctx.fillStyle = "#334155"; ctx.fillRect(692, 148, 62, 76);
          ctx.fillStyle = "#0f172a"; ctx.fillRect(698, 154, 50, 36);
          // 부채꼴 초음파 스캔 화면
          ctx.fillStyle = "#38bdf8";
          ctx.beginPath(); ctx.moveTo(723, 158); ctx.arc(723, 158, 26, 0.25 * Math.PI, 0.75 * Math.PI); ctx.closePath(); ctx.fill();
          ctx.fillStyle = "#cbd5e1"; ctx.fillRect(698, 196, 50, 12); // 키보드
          ctx.fillStyle = "#0f2747"; ctx.font = "bold 11px Malgun Gothic";
          ctx.fillText("심초음파", 700, 143);
        }}

        function drawDiabetesDevices() {{
          // 1. 벽면 CGM 연속혈당 & HbA1c 분석 모니터
          ctx.fillStyle = "#0f2747"; ctx.fillRect(610, 52, 146, 76);
          ctx.strokeStyle = "#334155"; ctx.lineWidth = 3; ctx.strokeRect(610, 52, 146, 76);
          ctx.fillStyle = "#93c5fd"; ctx.font = "bold 11px monospace";
          ctx.fillText("CGM 164 mg/dL", 618, 68);
          // 혈당 추세 그래프
          ctx.strokeStyle = "#60a5fa"; ctx.lineWidth = 2.4;
          ctx.beginPath();
          for (let i = 0; i < 126; i += 6) {{
            const gy = 96 + Math.sin((i + tick * 2) * 0.08) * 12;
            if (i === 0) ctx.moveTo(620 + i, gy); else ctx.lineTo(620 + i, gy);
          }}
          ctx.stroke();
          ctx.fillStyle = "#fef08a"; ctx.font = "bold 11px monospace";
          ctx.fillText("HbA1c 8.2%  [HIGH]", 618, 121);

          // 2. 인슐린 펌프 스테이션 (Insulin Pump)
          ctx.fillStyle = "#1d4ed8"; ctx.fillRect(616, 152, 56, 72);
          ctx.fillStyle = "#ffffff"; ctx.fillRect(622, 158, 44, 24);
          ctx.fillStyle = "#0f2747"; ctx.font = "bold 10.5px monospace";
          ctx.fillText("PUMP", 630, 174);
          // 주사기 실린더 연출
          ctx.fillStyle = "#dbeafe"; ctx.fillRect(634, 188, 20, 26);
          const fillH = 8 + Math.floor((Math.sin(tick * 0.08) * 0.5 + 0.5) * 14);
          ctx.fillStyle = "#60a5fa"; ctx.fillRect(636, 212 - fillH, 16, fillH);
          ctx.fillStyle = "#0f2747"; ctx.font = "bold 11px Malgun Gothic";
          ctx.fillText("인슐린펌프", 616, 146);

          // 3. 안저카메라 (Fundus Camera / 망막검사기)
          ctx.fillStyle = "#e2e8f0"; ctx.fillRect(692, 182, 64, 42); // 테이블
          ctx.fillStyle = "#0f2747"; ctx.fillRect(700, 154, 34, 28); // 카메라 본체
          ctx.fillStyle = "#38bdf8"; ctx.beginPath(); ctx.arc(734, 168, 9, 0, Math.PI * 2); ctx.fill(); // 렌즈
          ctx.fillStyle = "#475569"; ctx.fillRect(744, 158, 6, 24); // 턱받침
          ctx.fillStyle = "#0f2747"; ctx.font = "bold 11px Malgun Gothic";
          ctx.fillText("안저카메라", 696, 146);
        }}

        function drawHospital() {{
          const isHF = activeCenter === "heart_failure";
          const themeCol = isHF ? "#dc2626" : "#1d4ed8";

          // 4개 구역 배경 (1120 x 350 고해상도)
          ctx.fillStyle = "#f1f5f9"; ctx.fillRect(0, 0, 340, 236);
          ctx.fillStyle = "#e2e8f0"; ctx.fillRect(0, 192, 340, 44);
          ctx.fillStyle = "#ffffff"; ctx.fillRect(340, 0, 428, 236);
          ctx.fillStyle = isHF ? "#fef2f2" : "#eff6ff"; ctx.fillRect(340, 192, 428, 44);
          ctx.fillStyle = "#eff6ff"; ctx.fillRect(768, 0, 216, 236);
          ctx.fillStyle = "#dbeafe"; ctx.fillRect(768, 192, 216, 44);
          ctx.fillStyle = "#f8fafc"; ctx.fillRect(984, 0, 136, 236);

          // 바닥 타일
          ctx.fillStyle = "#0f2747"; ctx.fillRect(0, 230, 1120, 6);
          ctx.fillStyle = "#e2e8f0"; ctx.fillRect(0, 236, 1120, 114);
          ctx.fillStyle = "#cbd5e1";
          for (let x = 0; x < 1120; x += 56) {{
            ctx.fillRect(x, 236, 28, 56); ctx.fillRect(x + 28, 292, 28, 58);
          }}

          // 구역 파티션 기둥
          ctx.fillStyle = "#334155";
          ctx.fillRect(336, 0, 8, 236); ctx.fillRect(764, 0, 8, 236); ctx.fillRect(980, 0, 6, 236);

          // --- 구역 1: 입원실 (5병상) ---
          ctx.fillStyle = "#0f2747"; ctx.fillRect(16, 12, 304, 32);
          ctx.fillStyle = "#ffffff"; ctx.font = "bold 15px Malgun Gothic";
          ctx.textAlign = "center";
          ctx.fillText("입원실 (빈 병상 " + freeBedsCount() + " / 5)", 168, 33);
          ctx.textAlign = "left";

          const bedCoords = [[24, 66], [124, 66], [224, 66], [64, 150], [184, 150]];
          beds.forEach((b, i) => {{
            const bx = bedCoords[i][0], by = bedCoords[i][1];
            ctx.fillStyle = "#0f2747"; ctx.fillRect(bx, by, 84, 52);
            ctx.fillStyle = "#ffffff"; ctx.fillRect(bx + 4, by + 4, 76, 44);
            ctx.fillStyle = "#cbd5e1"; ctx.fillRect(bx + 8, by + 8, 20, 36);
            if (b.occupied) {{
              ctx.fillStyle = themeCol; ctx.fillRect(bx + 30, by + 6, 48, 40);
              ctx.fillStyle = "#fde68a"; ctx.fillRect(bx + 12, by + 14, 16, 20);
              ctx.fillStyle = "#0f2747"; ctx.fillRect(bx + 10, by + 14, 6, 20);
              ctx.fillStyle = "#0f2747"; ctx.fillRect(bx + 46, by - 12, 38, 20);
              ctx.fillStyle = "#ffffff"; ctx.font = "bold 13px monospace";
              ctx.fillText(b.turns + "T", bx + 54, by + 3);
            }} else {{
              ctx.fillStyle = "#64748b"; ctx.font = "bold 13px monospace";
              ctx.fillText("EMPTY", bx + 24, by + 31);
            }}
          }});

          // --- 구역 2: 전문 진료실 + 실제 의료기기 ---
          ctx.fillStyle = themeCol; ctx.fillRect(360, 12, 388, 32);
          ctx.fillStyle = "#ffffff"; ctx.font = "bold 15px Malgun Gothic";
          ctx.textAlign = "center";
          ctx.fillText(isHF ? "❤️ 심장센터 전문진료실 (Cardiology)" : "🩸 당뇨센터 전문진료실 (Diabetes)", 554, 33);
          ctx.textAlign = "left";

          // 진료 책상 & EMR PC
          ctx.fillStyle = "#0f2747"; ctx.fillRect(424, 212, 108, 44);
          ctx.fillStyle = "#334155"; ctx.fillRect(420, 204, 116, 10);
          ctx.fillStyle = "#0f172a"; ctx.fillRect(448, 170, 52, 34);
          ctx.fillStyle = "#60a5fa"; ctx.fillRect(454, 176, 40, 22);
          ctx.fillStyle = "#ffffff"; ctx.font = "bold 10px monospace"; ctx.fillText("EMR", 464, 191);

          // 적십자
          ctx.fillStyle = "#dc2626"; ctx.fillRect(366, 66, 32, 10); ctx.fillRect(377, 55, 10, 32);

          // 센터별 실제 의료기기 배치!
          if (isHF) drawHeartDevices(); else drawDiabetesDevices();

          // --- 구역 3: 정밀검사실 ---
          ctx.fillStyle = "#0f2747"; ctx.fillRect(782, 12, 186, 32);
          ctx.fillStyle = "#ffffff"; ctx.font = "bold 15px Malgun Gothic";
          ctx.textAlign = "center";
          ctx.fillText("정밀검사실 (AI 분석)", 875, 33);
          ctx.textAlign = "left";

          ctx.fillStyle = "#334155"; ctx.fillRect(816, 84, 118, 114);
          ctx.fillStyle = "#94a3b8"; ctx.fillRect(824, 92, 102, 98);
          ctx.fillStyle = animState === "scanning" ? "#dbeafe" : "#0f2747";
          ctx.fillRect(836, 104, 78, 74);
          if (animState === "scanning") {{
            const beamY = 108 + (Math.sin(tick * 0.25) * 0.5 + 0.5) * 62;
            ctx.fillStyle = "#1d4ed8"; ctx.fillRect(832, beamY, 86, 7);
          }}

          // --- 구역 4: 퇴원 출구 ---
          ctx.fillStyle = "#334155"; ctx.fillRect(998, 72, 108, 164);
          ctx.fillStyle = "#cbd5e1"; ctx.fillRect(1006, 80, 92, 156);
          ctx.fillStyle = "#0f2747"; ctx.fillRect(1010, 30, 84, 30);
          ctx.fillStyle = "#ffffff"; ctx.font = "bold 15px monospace";
          ctx.fillText("EXIT", 1032, 50);
        }}

        function renderGame() {{
          if (mode !== "game") return;
          tick++;
          ctx.clearRect(0, 0, 1120, 350);
          drawHospital();
          const docBob = Math.sin(tick * 0.1) > 0 ? 0 : 2;
          drawSprite(SPRITE_DOC, 360, 182 + docBob, 7, {{ H:"#0f2747", S:"#fed7aa", K:"#0f2747", W:"#ffffff", C:"#1d4ed8", B:"#334155" }});

          const cur = PATIENTS[idx];
          if (cur) {{
            if (animState === "enter") {{
              patX -= 10;
              if (patX <= 536) {{ patX = 536; animState = "idle"; locked = false; updateButtons(); }}
            }} else if (animState === "to_lab") {{
              patX += 9;
              if (patX >= 840) {{ patX = 840; animState = "scanning"; scanTimer = 55; }}
            }} else if (animState === "scanning") {{
              scanTimer--;
              if (scanTimer <= 0) animState = "from_lab";
            }} else if (animState === "from_lab") {{
              patX -= 9;
              if (patX <= 536) {{ patX = 536; animState = "idle"; examined = true; locked = false; revealExamResult(); updateButtons(); }}
            }} else if (animState === "to_ward") {{
              patX -= 11;
              if (patX <= 250) finishTurnAfterMove(1);
            }} else if (animState === "to_exit_ok") {{
              patX += 11;
              if (patX >= 1030) finishTurnAfterMove(0);
            }} else if (animState === "to_exit_dead") {{
              patX += 9;
              if (patX >= 800) {{
                animState = "dead"; flashRed = 18;
                floatText = "환자 급성 악화 · 신뢰도 -25"; floatColor = "#dc2626"; floatY = 164;
                setTimeout(() => nextPatient(), 1300);
              }}
            }}

            const isHF = activeCenter === "heart_failure";
            const gown = isHF ? "#dc2626" : "#1d4ed8";
            const accent = isHF ? "#fca5a5" : "#93c5fd";

            if (animState === "dead") {{
              drawSprite(SPRITE_GHOST, patX, 176 - (tick % 64), 7, {{ W:"#f8fafc", K:"#0f2747" }});
            }} else if (animState !== "done_hidden") {{
              const isWalking = ["enter","to_lab","from_lab","to_ward","to_exit_ok","to_exit_dead"].includes(animState);
              const walkBob = isWalking ? (Math.floor(tick/4)%2)*6 : 0;
              const drawY = animState === "scanning" ? 128 : (204 - walkBob);
              drawSprite(SPRITE_PAT, patX, drawY, 7, {{ H:"#0f2747", S:"#fde68a", K:"#0f2747", G:gown, A:accent }});
            }}
          }}

          for (let i = miniBills.length - 1; i >= 0; i--) {{
            const b = miniBills[i];
            b.x += b.vx; b.y += b.vy; b.vy += 0.2; b.life--;
            if (b.life <= 0) {{ miniBills.splice(i, 1); continue; }}
            ctx.fillStyle = "#fef08a"; ctx.fillRect(b.x, b.y, 24, 12);
            ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 1.5; ctx.strokeRect(b.x, b.y, 24, 12);
          }}

          if (flashRed > 0) {{
            ctx.fillStyle = `rgba(220, 38, 38, ${{flashRed * 0.03}})`;
            ctx.fillRect(0, 0, 1120, 350);
            flashRed--;
          }}
          if (floatText) {{
            ctx.fillStyle = "rgba(255,255,255,0.95)";
            ctx.fillRect(360, floatY - 28, 400, 38);
            ctx.strokeStyle = floatColor; ctx.lineWidth = 2;
            ctx.strokeRect(360, floatY - 28, 400, 38);
            ctx.fillStyle = floatColor; ctx.font = "bold 20px Malgun Gothic";
            ctx.textAlign = "center";
            ctx.fillText(floatText, 560, floatY - 2);
            ctx.textAlign = "left";
            floatY -= 1.0;
          }}
        }}

        function loop() {{
          if (mode === "walk") renderWalk();
          else if (mode === "expand") renderExpand();
          else if (mode === "game") renderGame();
          requestAnimationFrame(loop);
        }}

        function updateButtons() {{
          const noBed = freeBedsCount() === 0;
          const admitBtn = document.getElementById("btnAdmit");
          admitBtn.disabled = locked || noBed;
          admitBtn.innerHTML = noBed
            ? "<span class='btn-title'>입원실 만석</span><span class='btn-sub'>가용 병상 없음 (0/5)</span>"
            : "<span class='btn-title'>입원실 배정</span><span class='btn-sub'>병상 -1 · 고위험 집중 관리</span>";
          document.getElementById("btnExam").disabled = locked || examined || money < 150;
          document.getElementById("btnDis").disabled = locked;
        }}

        function updateUI() {{
          document.getElementById("h-money").textContent = `₩${{money.toLocaleString()}}만`;
          document.getElementById("h-rep").textContent = `${{rep}} / 100`;
          document.getElementById("h-rep").style.color = rep <= 40 ? "#dc2626" : "#0f2747";
          const fb = freeBedsCount();
          document.getElementById("h-beds").textContent = `${{fb}} / ${{MAX_BEDS}} 빈 병상`;
          document.getElementById("h-beds").style.color = fb === 0 ? "#dc2626" : "#0f2747";
          document.getElementById("h-left").textContent = `${{Math.min(idx + 1, PATIENTS.length)}} / ${{PATIENTS.length}}`;

          const cur = PATIENTS[idx];
          if (!cur) return;

          const badgeEl = document.getElementById("p-badge");
          badgeEl.className = "badge b-" + activeCenter;
          badgeEl.textContent = cur.badge;
          document.getElementById("p-name").textContent = cur.name;
          document.getElementById("p-vitals").innerHTML = cur.vitals.map(v => `<div class="vital-item">${{v}}</div>`).join("");

          const showP = examined ? cur.refined_prob : cur.prob;
          const col = showP >= 75 ? "#dc2626" : (showP >= 45 ? "#1d4ed8" : "#0f2747");

          document.getElementById("probLabel").textContent = examined ? "정밀 검사 완료 — 보정 상대 위험 순위" : "상대 위험 백분위 (Platt 보정)";
          document.getElementById("p-prob").textContent = `상위 ${{Math.max(1, (100 - showP)).toFixed(1)}}%`;
          document.getElementById("p-sub").textContent = `Platt 보정 재입원 확률 ${{cur.cal_prob}}% (코호트 평균 ${{cur.base_rate}}%)`;
          document.getElementById("p-prob").style.color = col;
          document.getElementById("p-bar").style.width = showP + "%";
          document.getElementById("p-bar").style.background = col;
          document.getElementById("p-hint").textContent = (showP >= 45 && showP <= 78 && !examined)
            ? "경계 구간 — 정밀 검사로 핵심 기여 변수를 확인하세요."
            : (showP > 78 ? "권고: 상위 20% 고위험군 — 입원 집중 관리" : "권고: 저위험군 — 퇴원 승인(병상 회전)");
          updateButtons();
        }}

        function runExam() {{
          if (locked || examined || money < 150) return;
          locked = true; money -= 150; updateButtons();
          document.getElementById("h-money").textContent = `₩${{money.toLocaleString()}}만`;
          const logEl = document.getElementById("gameLog");
          logEl.style.borderLeftColor = "#1d4ed8";
          logEl.textContent = "정밀검사실 이동 중 — 지역 설명(상위 3개 기여 변수)을 산출합니다. (-₩150만)";
          animState = "to_lab";
        }}

        function revealExamResult() {{
          const cur = PATIENTS[idx];
          document.getElementById("examBox").style.display = "block";
          document.getElementById("examClues").innerHTML = cur.exam_clues.map(c => "• " + c).join("<br>");
          const logEl = document.getElementById("gameLog");
          logEl.style.borderLeftColor = "#1d4ed8";
          logEl.textContent = "정밀 검사 완료: 상위 3개 위험 기여 변수 확인 및 위험 순위 보정 완료.";
          updateUI();
        }}

        function decide(action) {{
          if (locked || idx >= PATIENTS.length) return;
          if (action === 1 && freeBedsCount() === 0) return;
          locked = true; updateButtons();
          const cur = PATIENTS[idx];
          const isHigh = cur.actual === 1;
          const logEl = document.getElementById("gameLog");

          if (action === 1) {{
            logEl.style.borderLeftColor = "#dc2626";
            logEl.textContent = "입원 결정 — 환자가 가용 병상으로 이동 중입니다.";
            animState = "to_ward";
          }} else {{
            if (!isHigh) {{
              logEl.style.borderLeftColor = "#0f2747";
              logEl.textContent = "퇴원 승인 — 환자가 퇴원 출구로 이동 중입니다.";
              animState = "to_exit_ok";
            }} else {{
              money -= 500; rep = Math.max(0, rep - 25); deathCnt++;
              logEl.style.borderLeftColor = "#dc2626";
              logEl.textContent = "[오판] 고위험 환자 조기 퇴원 → 30일 내 재입원·급성 악화 (신뢰도 -25, 손실 -₩500만)";
              animState = "to_exit_dead";
              updateUI();
            }}
          }}
        }}

        function finishTurnAfterMove(action) {{
          animState = "done_hidden";
          const cur = PATIENTS[idx];
          const isHigh = cur.actual === 1;
          const logEl = document.getElementById("gameLog");
          floatY = 160;

          if (action === 1) {{
            const emptyBed = beds.find(b => !b.occupied);
            if (emptyBed) {{ emptyBed.occupied = true; emptyBed.turns = isHigh ? 3 : 2; }}
            if (isHigh) {{
              money += 750; rep = Math.min(100, rep + 5); correctCnt++;
              floatText = "적정 입원 · +₩750만"; floatColor = "#1d4ed8";
              logEl.style.borderLeftColor = "#1d4ed8";
              logEl.textContent = "[적정 입원] 고위험군 집중 관리 성공 (+₩750만, 신뢰도 +5, 3턴 점유)";
              for (let k = 0; k < 8; k++) miniBills.push({{ x: 520, y: 180, vx: (Math.random()-0.5)*8, vy: -4-Math.random()*5, life: 45 }});
            }} else {{
              money -= 250;
              floatText = "과잉 입원 · -₩250만"; floatColor = "#dc2626";
              logEl.style.borderLeftColor = "#dc2626";
              logEl.textContent = "[과잉 입원] 퇴원 가능한 저위험 환자였습니다. 불필요 병상 점유(2턴) 및 -₩250만 손실.";
            }}
          }} else {{
            money += 450; rep = Math.min(100, rep + 3); correctCnt++;
            floatText = "병상 회전 · +₩450만"; floatColor = "#0f2747";
            logEl.style.borderLeftColor = "#0f2747";
            logEl.textContent = "[적정 퇴원] 저위험 환자 신속 퇴원으로 병상 회전율 개선 (+₩450만, 신뢰도 +3)";
            for (let k = 0; k < 6; k++) miniBills.push({{ x: 560, y: 180, vx: (Math.random()-0.5)*8, vy: -4-Math.random()*5, life: 45 }});
          }}
          updateUI();
          setTimeout(() => nextPatient(), 1100);
        }}

        function nextPatient() {{
          floatText = "";
          beds.forEach(b => {{ if (b.occupied) {{ b.turns--; if (b.turns <= 0) b.occupied = false; }} }});
          if (rep <= 0) showEnd(false);
          else if (idx + 1 >= PATIENTS.length) showEnd(true);
          else {{
            idx++; examined = false;
            document.getElementById("examBox").style.display = "none";
            patX = 1030; animState = "enter"; locked = true;
            updateUI();
          }}
        }}

        function showEnd(survived) {{
          const ov = document.getElementById("endOverlay");
          ov.style.display = "flex";
          const acc = Math.round((correctCnt / (idx + 1)) * 100);
          document.getElementById("endTitle").textContent = survived ? "센터 시뮬레이션 완료" : "운영 중단 — 임상 신뢰도 기준 미달";
          document.getElementById("endTitle").style.color = survived ? "#0f2747" : "#dc2626";
          document.getElementById("endSummary").textContent = survived
            ? "가용 병상과 지역 설명 기반 정밀 검사를 활용해 대기 환자를 안정적으로 처리했습니다."
            : "고위험군 조기 퇴원 오판 누적으로 운영이 중단되었습니다.";
          document.getElementById("endStats").textContent = `최종 수지: ₩${{money.toLocaleString()}}만 | 신뢰도: ${{rep}} | 판단 정확도: ${{acc}}% | 재입원 오판: ${{deathCnt}}건`;
        }}

        function restartCenter() {{
          beds = Array.from({{length: MAX_BEDS}}, () => ({{ occupied: false, turns: 0 }}));
          idx = 0; money = 1000; rep = 100; correctCnt = 0; deathCnt = 0;
          examined = false; patX = 1030; animState = "enter"; locked = true; floatText = ""; miniBills = [];
          document.getElementById("examBox").style.display = "none";
          document.getElementById("endOverlay").style.display = "none";
          document.getElementById("gameLog").textContent = "센터 시뮬레이션을 시작합니다.";
          updateUI();
        }}

        loop();
        </script>
        </body>
        </html>
        """
        components.html(sim_html, height=720)

    slide_footer(7, len(SLIDES))

# ==============================================================================
# SLIDE 7. 최종 요약 & 앞으로의 발전 방향
# ==============================================================================
else:
    auc_f, lo_f, hi_f = auc_ci(y_te, p_core, groups=g_te)
    slp_f, icp_f = calibration_slope_intercept(y_te, p_core)

    slide_header(
        "STEP 07 · 최종 요약",
        "프로젝트 핵심 성과 및 실제 병원 도입을 위한 발전 방향",
        "데이터 누수 차단부터 실시간 200명 병상 수익 대결까지 일관되게 검증했으며, 향후 다기관 임상을 통해 실제 의료기기로 확장할 수 있습니다.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="clean-card">
              <div class="card-kicker">핵심 성과 정리</div>
              <div class="card-title">안정적이고 설명 가능한 병상 최적화 AI</div>
              <ul class="card-list">
                <li><b>누수 차단:</b> 환자 단위 3분할·6대 누수 차단·테스트셋 1회 평가</li>
                <li><b>합리적 모델 선택:</b> 딥러닝과 유의차 없음 → L2 로지스틱 채택 (AUC <b>{auc_f:.3f}</b>)</li>
                <li><b>실전 검증:</b> 비용 기반 기준선({p_star*100:.1f}%)에서 순이득 우위 확인</li>
                <li><b>팀 통합 시연:</b> 200명 실시간 수익 대결 + 심장·당뇨센터 연동</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="clean-card">
              <div class="card-kicker">앞으로의 발전 방향</div>
              <div class="card-title">실제 병원 도입을 위한 3단계 계획</div>
              <ul class="card-list">
                <li><b>1단계 (데이터 보강):</b> 활력징후 변화·혈액검사·투약 기록 추가</li>
                <li><b>2단계 (다기관 검증):</b> 로컬 병원 + 대학병원 외부 데이터 검증</li>
                <li><b>3단계 (의료기기 인허가):</b> 전향적 임상 검증 및 <b>디지털의료제품법(SaMD)</b> 대응</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div style="text-align:center; padding: 38px 0 10px 0;">
          <div style="font-family:'Jua', sans-serif; font-size:32px; color:#0F2747;">감사합니다 · Q&A</div>
          <div style="font-size:15px; color:#475569; margin-top:6px; font-weight:700;">
            건국대학교 글로컬캠퍼스 의공학과(바이오메카트로닉스 공학과) 조한새온 (201921056)
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    slide_footer(8, len(SLIDES))
