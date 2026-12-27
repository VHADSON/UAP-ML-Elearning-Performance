import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
import shap
import plotly.graph_objects as go

# ==========================================
# Konfigurasi Halaman
# ==========================================
st.set_page_config(
    page_title="ELearn Analytics — UAP ML E-Learning Performance",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# Google Fonts & Custom CSS
# ==========================================
st.markdown(
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">'
    '<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200" rel="stylesheet" />'
    '<style>'
    'html, body, [class*="css"], .stApp {'
    '  font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif;'
    '  background-color: #F3F6F4;'
    '  color: #1F2A24;'
    '}'
    '#MainMenu, footer, header[data-testid="stHeader"] { background: transparent; }'
    '.block-container {'
    '  padding: 1.35rem 2.2rem 2.6rem 2.2rem;'
    '  max-width: 1420px;'
    '}'

    '/* === Sidebar Gradasi 3 Warna + Tanpa Scroll === */'
    '@keyframes sidebarGradient {'
    '  0%   { background-position: 50% 0%; }'
    '  50%  { background-position: 50% 100%; }'
    '  100% { background-position: 50% 0%; }'
    '}'
    '@keyframes sidebarGlow {'
    '  0%, 100% { transform: translateY(0px) scale(1); opacity: 0.45; }'
    '  50%      { transform: translateY(20px) scale(1.1); opacity: 0.7; }'
    '}'
    'section[data-testid="stSidebar"] {'
    '  background: linear-gradient(180deg, #0E2318 0%, #1E4A35 48%, #0C1F16 100%);'
    '  background-size: 100% 240%;'
    '  animation: sidebarGradient 11s ease-in-out infinite;'
    '  border-right: none !important;'
    '  position: relative;'
    '  overflow: hidden !important;'
    '}'
    'section[data-testid="stSidebar"]::before {'
    '  content: "";'
    '  position: absolute;'
    '  top: -60px; left: -60px;'
    '  width: 220px; height: 220px;'
    '  border-radius: 50%;'
    '  background: radial-gradient(circle, rgba(93, 189, 142, 0.28) 0%, rgba(93, 189, 142, 0) 70%);'
    '  animation: sidebarGlow 8s ease-in-out infinite;'
    '  pointer-events: none;'
    '}'
    'section[data-testid="stSidebar"]::after {'
    '  content: "";'
    '  position: absolute;'
    '  bottom: -70px; right: -70px;'
    '  width: 240px; height: 240px;'
    '  border-radius: 50%;'
    '  background: radial-gradient(circle, rgba(239, 166, 83, 0.16) 0%, rgba(239, 166, 83, 0) 70%);'
    '  animation: sidebarGlow 10s ease-in-out infinite reverse;'
    '  pointer-events: none;'
    '}'
    'section[data-testid="stSidebar"] > div,'
    'section[data-testid="stSidebar"] [data-testid="stSidebarContent"],'
    'section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {'
    '  overflow: hidden !important;'
    '  scrollbar-width: none !important;'
    '  position: relative;'
    '  z-index: 2;'
    '}'
    'section[data-testid="stSidebar"] *::-webkit-scrollbar {'
    '  display: none !important;'
    '}'
    'section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {'
    '  padding: 1rem 14px 1rem 14px !important;'
    '}'
    'section[data-testid="stSidebar"] * { color: #EBF3EE !important; }'

    '/* === Navigasi Sidebar Normal & Bersih === */'
    'section[data-testid="stSidebar"] .stRadio > div,'
    'section[data-testid="stSidebar"] .stRadio [role="radiogroup"] {'
    '  display: flex !important;'
    '  flex-direction: column !important;'
    '  gap: 8px !important;'
    '  width: 100% !important;'
    '}'
    'section[data-testid="stSidebar"] .stRadio label {'
    '  display: flex !important;'
    '  align-items: center !important;'
    '  width: 100% !important;'
    '  margin: 0 !important;'
    '  padding: 11px 14px !important;'
    '  border-radius: 12px !important;'
    '  background: rgba(255, 255, 255, 0.04) !important;'
    '  border: 1px solid rgba(255, 255, 255, 0.07) !important;'
    '  cursor: pointer !important;'
    '  transition: all 0.2s ease !important;'
    '}'
    'section[data-testid="stSidebar"] .stRadio label > div:first-child { display: none !important; }'
    'section[data-testid="stSidebar"] .stRadio label > div:last-child {'
    '  display: flex !important;'
    '  align-items: center !important;'
    '  gap: 11px !important;'
    '}'
    'section[data-testid="stSidebar"] .stRadio label p {'
    '  margin: 0 !important;'
    '  font-size: 0.82rem !important;'
    '  font-weight: 600 !important;'
    '  letter-spacing: 0.03em !important;'
    '  color: #EBF3EE !important;'
    '}'
    'section[data-testid="stSidebar"] .stRadio label:hover {'
    '  background: rgba(142, 209, 178, 0.14) !important;'
    '  border-color: rgba(142, 209, 178, 0.35) !important;'
    '}'
    'section[data-testid="stSidebar"] .stRadio label:has(input:checked) {'
    '  background: linear-gradient(90deg, rgba(114, 198, 158, 0.3) 0%, rgba(114, 198, 158, 0.12) 100%) !important;'
    '  border-color: rgba(142, 209, 178, 0.6) !important;'
    '  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.16) !important;'
    '}'
    'section[data-testid="stSidebar"] .stRadio label:has(input:checked) p {'
    '  color: #FFFFFF !important;'
    '  font-weight: 700 !important;'
    '}'
    'section[data-testid="stSidebar"] .stRadio label > div:last-child::before {'
    '  font-family: "Material Symbols Outlined";'
    '  font-size: 20px;'
    '  font-weight: 400;'
    '  color: #E2B463;'
    '  line-height: 1;'
    '  display: inline-block;'
    '  flex-shrink: 0;'
    '}'
    'section[data-testid="stSidebar"] .stRadio [role="radiogroup"] > label:nth-child(1) > div:last-child::before { content: "home"; }'
    'section[data-testid="stSidebar"] .stRadio [role="radiogroup"] > label:nth-child(2) > div:last-child::before { content: "psychology"; }'
    'section[data-testid="stSidebar"] .stRadio [role="radiogroup"] > label:nth-child(3) > div:last-child::before { content: "monitoring"; }'
    'section[data-testid="stSidebar"] .stRadio [role="radiogroup"] > label:nth-child(4) > div:last-child::before { content: "history"; }'
    'section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {'
    '  background: rgba(255, 255, 255, 0.08) !important;'
    '  border: 1px solid rgba(142, 209, 178, 0.28) !important;'
    '  border-radius: 12px !important;'
    '  backdrop-filter: blur(8px);'
    '}'

    '/* === Animasi Kartu, Bar, & Status === */'
    '@keyframes fadeUp {'
    '  from { opacity: 0; transform: translateY(14px); }'
    '  to   { opacity: 1; transform: translateY(0); }'
    '}'
    '@keyframes fillBar { from { width: 0%; } }'
    '@keyframes pulseDot {'
    '  0%, 100% { transform: scale(1); opacity: 1; }'
    '  50%      { transform: scale(1.4); opacity: 0.6; }'
    '}'
    '@keyframes shimmer {'
    '  0%   { background-position: -200% 0; }'
    '  100% { background-position: 200% 0; }'
    '}'
    '@keyframes floatIcon {'
    '  0%, 100% { transform: translateY(0); }'
    '  50%      { transform: translateY(-2.5px); }'
    '}'

    '.ms-icon {'
    '  font-family: "Material Symbols Outlined";'
    '  font-weight: 400; font-style: normal; font-size: 20px;'
    '  line-height: 1; display: inline-block; vertical-align: middle;'
    '  -webkit-font-smoothing: antialiased;'
    '}'

    '.topbar {'
    '  display: flex; align-items: center; justify-content: space-between;'
    '  margin-bottom: 1.1rem;'
    '}'
    '.search-pill {'
    '  background: #FFFFFF; border: 1px solid #E4EAE6; border-radius: 999px;'
    '  padding: 9px 18px; display: flex; align-items: center; gap: 10px;'
    '  color: #7D8B83; font-size: 0.87rem; width: 350px;'
    '  box-shadow: 0 2px 8px rgba(29, 58, 42, 0.03);'
    '  transition: all 0.25s ease;'
    '}'
    '.search-pill:hover {'
    '  border-color: #8FB8A2;'
    '  box-shadow: 0 4px 14px rgba(29, 58, 42, 0.08);'
    '}'
    '.profile-group { display: flex; align-items: center; gap: 12px; }'
    '.icon-circle {'
    '  width: 38px; height: 38px; border-radius: 50%;'
    '  background: #FFFFFF; border: 1px solid #E4EAE6;'
    '  display: flex; align-items: center; justify-content: center;'
    '  color: #3D4F45; transition: all 0.2s ease;'
    '}'
    '.icon-circle:hover { transform: scale(1.06); border-color: #1D3A2A; }'
    '.avatar-circle {'
    '  width: 38px; height: 38px; border-radius: 50%;'
    '  background: linear-gradient(135deg, #1D3A2A 0%, #3E7D5C 100%);'
    '  color: #FFFFFF; font-weight: 700; font-size: 0.8rem;'
    '  display: flex; align-items: center; justify-content: center;'
    '  box-shadow: 0 4px 12px rgba(29, 58, 42, 0.25);'
    '}'

    '.page-title { font-size: 1.75rem; font-weight: 700; color: #19241E; margin: 0; letter-spacing: -0.02em; }'
    '.page-subtitle { font-size: 0.9rem; color: #6B7A72; margin: 3px 0 1.2rem 0; }'

    '.dash-card {'
    '  background: #FFFFFF; border: 1px solid #E6ECE8; border-radius: 18px;'
    '  padding: 1.2rem 1.35rem; box-shadow: 0 2px 10px rgba(29, 58, 42, 0.035);'
    '  height: 100%; animation: fadeUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;'
    '  transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;'
    '  position: relative; overflow: hidden;'
    '}'
    '.dash-card:hover {'
    '  transform: translateY(-4px);'
    '  border-color: #C4D8CC;'
    '  box-shadow: 0 12px 26px rgba(29, 58, 42, 0.09);'
    '}'
    '.dash-card:hover .kpi-icon { animation: floatIcon 1.2s ease-in-out infinite; color: #1D3A2A; }'

    '.kpi-label { display: flex; align-items: center; gap: 7px; font-size: 0.82rem; font-weight: 500; color: #6E7D75; margin-bottom: 0.65rem; }'
    '.kpi-value { font-size: 1.85rem; font-weight: 700; color: #19241E; line-height: 1.15; letter-spacing: -0.025em; }'
    '.kpi-trend { font-size: 0.76rem; color: #2A7D5B; font-weight: 600; margin-top: 0.45rem; }'
    '.kpi-trend.muted { color: #7D8B83; font-weight: 500; }'

    '.card-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.85rem; }'
    '.card-title { font-size: 1rem; font-weight: 600; color: #1C2721; display: flex; align-items: center; gap: 8px; }'
    '.card-kicker { font-size: 0.75rem; color: #829189; font-weight: 500; }'

    '.alert-row { display: flex; align-items: flex-start; gap: 12px; padding: 11px 8px; border-bottom: 1px solid #F0F3F1; border-radius: 10px; transition: background 0.2s ease; }'
    '.alert-row:hover { background: #F7FAF8; }'
    '.alert-row:last-child { border-bottom: none; }'
    '.alert-icon-box { width: 36px; height: 36px; min-width: 36px; border-radius: 10px; display: flex; align-items: center; justify-content: center; }'
    '.bg-rose { background: #FDECEC; color: #C84B4B; }'
    '.bg-amber { background: #FEF4E4; color: #C97A1B; }'
    '.bg-sky { background: #EAF2F8; color: #366C91; }'
    '.alert-title { font-size: 0.85rem; font-weight: 600; color: #1F2A24; }'
    '.alert-desc { font-size: 0.76rem; color: #77867E; margin-top: 2px; }'

    '.clean-table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }'
    '.clean-table th { text-align: left; font-size: 0.76rem; font-weight: 500; color: #84928B; padding: 10px 12px; border-bottom: 1px solid #EDF1EF; }'
    '.clean-table td { padding: 12px; border-bottom: 1px solid #F3F6F4; color: #24302A; vertical-align: middle; transition: background 0.2s ease; }'
    '.clean-table tbody tr:hover td { background: #F7FAF8; }'
    '.clean-table tr:last-child td { border-bottom: none; }'

    '.status-pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; }'
    '.pill-dot { width: 6px; height: 6px; border-radius: 50%; animation: pulseDot 2s ease-in-out infinite; }'
    '.pill-pass { background: #E6F4EE; color: #1E6448; } .pill-pass .pill-dot { background: #1E6448; }'
    '.pill-distinction { background: #EAF2F8; color: #2D6288; } .pill-distinction .pill-dot { background: #2D6288; }'
    '.pill-withdrawn { background: #FEF4E4; color: #B86E14; } .pill-withdrawn .pill-dot { background: #B86E14; }'
    '.pill-fail { background: #FDECEC; color: #B93F3F; } .pill-fail .pill-dot { background: #B93F3F; }'

    '.mini-bar-bg { width: 88px; height: 7px; background: #ECF0EE; border-radius: 999px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 8px; }'
    '.mini-bar-fill { height: 100%; border-radius: 999px; background-size: 200% 100%; animation: fillBar 1s cubic-bezier(0.22, 1, 0.36, 1) both, shimmer 3s linear infinite; }'

    '.stButton > button[kind="primary"] {'
    '  background: linear-gradient(90deg, #1D3A2A 0%, #2F6649 100%) !important;'
    '  color: #FFFFFF !important; border: none !important; border-radius: 12px !important;'
    '  padding: 0.68rem 1.4rem !important; font-weight: 600 !important;'
    '  transition: all 0.25s ease !important;'
    '}'
    '.stButton > button[kind="primary"]:hover {'
    '  transform: translateY(-2px);'
    '  box-shadow: 0 8px 20px rgba(29, 58, 42, 0.28);'
    '}'

    'div[data-testid="stVerticalBlockBorderWrapper"] {'
    '  background: #FFFFFF; border: 1px solid #E6ECE8 !important;'
    '  border-radius: 18px !important; padding: 0.55rem 0.75rem !important;'
    '  box-shadow: 0 2px 10px rgba(29, 58, 42, 0.035);'
    '  animation: fadeUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;'
    '}'

    '/* Tombol Segmented Control Hijau */'
    'div[data-testid="stSegmentedControl"] button[aria-checked="true"],'
    'div[data-testid="stSegmentedControl"] button[data-active="true"],'
    'button[kind="segmented_controlActive"] {'
    '  background-color: #E6F4EE !important;'
    '  color: #1D3A2A !important;'
    '  border-color: #1D3A2A !important;'
    '  font-weight: 600 !important;'
    '}'
    '</style>',
    unsafe_allow_html=True
)

# ==========================================
# Load Model Artifacts (Cached)
# ==========================================
@st.cache_resource
def load_artifacts():
    model_dir = "models"
    xgb_model = joblib.load(os.path.join(model_dir, "xgb_model.pkl"))
    mlp_model = tf.keras.models.load_model(os.path.join(model_dir, "mlp_model.keras"))
    preprocessor = joblib.load(os.path.join(model_dir, "preprocessor.pkl"))
    label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))
    feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))
    return xgb_model, mlp_model, preprocessor, label_encoder, feature_names

xgb_model, mlp_model, preprocessor, label_encoder, feature_names = load_artifacts()
class_names = label_encoder.classes_

CLASS_COLORS = {
    "Pass": "#1D3A2A",
    "Distinction": "#4A8B71",
    "Withdrawn": "#EFA653",
    "Fail": "#D95D5D"
}

if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ==========================================
# Komponen Visualisasi Animasi (SVG + JS)
# ==========================================
def render_animated_spline_chart(mode="Semua"):
    show_xgb = mode in ["Semua", "XGBoost"]
    show_mlp = mode in ["Semua", "MLP"]
    html = f"""
<!DOCTYPE html>
<html>
<head>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; font-family: 'Plus Jakarta Sans', sans-serif; }}
  body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; }}
  .wrap {{ position: relative; width: 100%; height: 270px; padding: 8px 6px 4px 6px; }}
  svg {{ width: 100%; height: 100%; overflow: visible; }}
  .line-draw {{
    stroke-dasharray: 1100;
    stroke-dashoffset: 1100;
    animation: drawLine 1.4s cubic-bezier(0.22, 1, 0.36, 1) forwards;
  }}
  .line-flow {{
    stroke-dasharray: 10 10;
    animation: flowDash 1.8s linear infinite;
  }}
  .dot-pulse {{
    transform-origin: center;
    transform-box: fill-box;
    animation: dotBeat 2.2s ease-in-out infinite;
    cursor: pointer;
    transition: r 0.2s ease;
  }}
  .dot-hit {{ cursor: pointer; }}
  .area-fade {{
    opacity: 0;
    animation: areaIn 1.4s ease forwards;
  }}
  @keyframes drawLine {{ to {{ stroke-dashoffset: 0; }} }}
  @keyframes flowDash {{ to {{ stroke-dashoffset: -40; }} }}
  @keyframes dotBeat {{
    0%, 100% {{ transform: scale(1); opacity: 0.45; }}
    50% {{ transform: scale(1.9); opacity: 0; }}
  }}
  @keyframes areaIn {{ to {{ opacity: 1; }} }}
  .tooltip {{
    position: absolute;
    background: #192A21;
    color: #FFFFFF;
    padding: 8px 12px;
    border-radius: 10px;
    font-size: 12px;
    pointer-events: none;
    opacity: 0;
    transform: translate(-50%, -115%);
    transition: opacity 0.16s ease, left 0.12s ease, top 0.12s ease;
    box-shadow: 0 8px 20px rgba(0,0,0,0.22);
    white-space: nowrap;
    z-index: 10;
  }}
  .legend {{
    display: flex; gap: 16px; justify-content: flex-end; font-size: 12px; color: #4A5A52;
    margin-bottom: 2px;
  }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; font-weight: 500; }}
  .lg-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
</style>
</head>
<body>
<div class="wrap" id="chartWrap">
  <div class="legend">
    {"<span><i class='lg-dot' style='background:#1D3A2A'></i>XGBoost</span>" if show_xgb else ""}
    {"<span><i class='lg-dot' style='background:#54A07B'></i>MLP (FNN)</span>" if show_mlp else ""}
  </div>
  <div class="tooltip" id="tip"></div>
  <svg id="svg" viewBox="0 0 640 215"></svg>
</div>
<script>
  const labels = ["Accuracy", "Precision", "Recall", "F1-Weighted", "F1-Macro"];
  const xgb = [66.85, 65.45, 66.85, 61.65, 44.76];
  const mlp = [66.33, 64.37, 66.33, 61.14, 44.02];
  const showXgb = {str(show_xgb).lower()};
  const showMlp = {str(show_mlp).lower()};

  const W = 640, H = 215, padL = 48, padR = 32, padT = 18, padB = 34;
  const minY = 40, maxY = 72;
  const xPos = i => padL + (i * (W - padL - padR) / (labels.length - 1));
  const yPos = v => padT + (maxY - v) * (H - padT - padB) / (maxY - minY);

  function smoothPath(vals) {{
    let pts = vals.map((v, i) => [xPos(i), yPos(v)]);
    let d = `M ${{pts[0][0]}} ${{pts[0][1]}}`;
    for (let i = 0; i < pts.length - 1; i++) {{
      let p0 = pts[i], p1 = pts[i+1];
      let cx = (p0[0] + p1[0]) / 2;
      d += ` C ${{cx}} ${{p0[1]}}, ${{cx}} ${{p1[1]}}, ${{p1[0]}} ${{p1[1]}}`;
    }}
    return d;
  }}

  const svg = document.getElementById("svg");
  const tip = document.getElementById("tip");
  const wrap = document.getElementById("chartWrap");

  let markup = `
    <defs>
      <linearGradient id="xgbArea" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#1D3A2A" stop-opacity="0.22"/>
        <stop offset="100%" stop-color="#1D3A2A" stop-opacity="0.0"/>
      </linearGradient>
      <linearGradient id="mlpArea" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#54A07B" stop-opacity="0.20"/>
        <stop offset="100%" stop-color="#54A07B" stop-opacity="0.0"/>
      </linearGradient>
    </defs>
  `;

  [40, 50, 60, 70].forEach(g => {{
    let y = yPos(g);
    markup += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#ECF0EE" stroke-width="1"/>`;
    markup += `<text x="${{padL-10}}" y="${{y+4}}" font-size="11" fill="#829189" text-anchor="end">${{g}}%</text>`;
  }});

  labels.forEach((lbl, i) => {{
    markup += `<text x="${{xPos(i)}}" y="${{H-10}}" font-size="11.5" font-weight="500" fill="#5D6C64" text-anchor="middle">${{lbl}}</text>`;
  }});

  if (showXgb) {{
    let p = smoothPath(xgb);
    let area = p + ` L ${{xPos(labels.length - 1)}} ${{H-padB}} L ${{xPos(0)}} ${{H-padB}} Z`;
    markup += `<path class="area-fade" d="${{area}}" fill="url(#xgbArea)"/>`;
    markup += `<path class="line-draw" d="${{p}}" fill="none" stroke="#1D3A2A" stroke-width="3.2" stroke-linecap="round"/>`;
    markup += `<path class="line-flow" d="${{p}}" fill="none" stroke="#9CE0BF" stroke-width="2" stroke-opacity="0.65"/>`;
  }}

  if (showMlp) {{
    let p = smoothPath(mlp);
    let area = p + ` L ${{xPos(labels.length - 1)}} ${{H-padB}} L ${{xPos(0)}} ${{H-padB}} Z`;
    markup += `<path class="area-fade" d="${{area}}" fill="url(#mlpArea)"/>`;
    markup += `<path class="line-draw" d="${{p}}" fill="none" stroke="#54A07B" stroke-width="2.8" stroke-linecap="round"/>`;
    markup += `<path class="line-flow" d="${{p}}" fill="none" stroke="#D8F3E5" stroke-width="1.6" stroke-opacity="0.7"/>`;
  }}

  function addDots(vals, color, name) {{
    vals.forEach((v, i) => {{
      let x = xPos(i), y = yPos(v);
      markup += `<circle class="dot-pulse" cx="${{x}}" cy="${{y}}" r="7" fill="${{color}}" style="animation-delay:${{i*0.25}}s"/>`;
      markup += `<circle class="dot-hit" data-name="${{name}}" data-label="${{labels[i]}}" data-val="${{v.toFixed(2)}}" cx="${{x}}" cy="${{y}}" r="6" fill="#FFFFFF" stroke="${{color}}" stroke-width="2.8"/>`;
    }});
  }}
  if (showXgb) addDots(xgb, "#1D3A2A", "XGBoost");
  if (showMlp) addDots(mlp, "#54A07B", "MLP (FNN)");

  svg.innerHTML = markup;

  svg.querySelectorAll(".dot-hit").forEach(dot => {{
    dot.addEventListener("mouseenter", () => {{
      dot.setAttribute("r", "8.5");
      const rect = svg.getBoundingClientRect();
      const wrapRect = wrap.getBoundingClientRect();
      const cx = (parseFloat(dot.getAttribute("cx")) / W) * rect.width + (rect.left - wrapRect.left);
      const cy = (parseFloat(dot.getAttribute("cy")) / H) * rect.height + (rect.top - wrapRect.top);
      tip.innerHTML = `<b>${{dot.dataset.name}}</b> &bull; ${{dot.dataset.label}}<br><span style="color:#9CE0BF;font-weight:700">${{dot.dataset.val}}%</span>`;
      tip.style.left = cx + "px";
      tip.style.top = cy + "px";
      tip.style.opacity = 1;
    }});
    dot.addEventListener("mouseleave", () => {{
      dot.setAttribute("r", "6");
      tip.style.opacity = 0;
    }});
  }});
</script>
</body>
</html>
"""
    components.html(html, height=275)


def render_animated_donut(items, center_top="34.8K", center_sub="Data Uji"):
    data_json = json.dumps(items)
    html = f"""
<!DOCTYPE html>
<html>
<head>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; font-family: 'Plus Jakarta Sans', sans-serif; }}
  body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; }}
  .box {{ display: flex; flex-direction: column; align-items: center; }}
  .donut-wrap {{ position: relative; width: 205px; height: 205px; display: flex; align-items: center; justify-content: center; }}
  svg {{ width: 205px; height: 205px; transform: rotate(-90deg); overflow: visible; }}
  .ring-spin {{
    transform-origin: 100px 100px;
    animation: slowOrbit 18s linear infinite;
  }}
  @keyframes slowOrbit {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
  .seg {{
    fill: none;
    cursor: pointer;
    transition: stroke-width 0.25s cubic-bezier(0.22, 1, 0.36, 1), filter 0.25s ease;
    stroke-linecap: butt;
  }}
  .seg:hover {{
    stroke-width: 30;
    filter: drop-shadow(0 0 8px rgba(29, 58, 42, 0.28));
  }}
  .center-txt {{
    position: absolute; text-align: center; pointer-events: none;
    transition: transform 0.2s ease;
  }}
  .c-top {{ font-size: 20px; font-weight: 700; color: #19241E; line-height: 1.1; }}
  .c-sub {{ font-size: 11px; color: #7D8B83; margin-top: 2px; font-weight: 500; }}
  .legend {{
    width: 100%; display: grid; grid-template-columns: 1fr 1fr;
    gap: 8px 16px; margin-top: 10px; padding: 0 8px; font-size: 12.5px; color: #2B3932;
  }}
  .lg-item {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 3px 6px; border-radius: 7px; cursor: pointer;
    transition: background 0.2s ease, transform 0.2s ease;
  }}
  .lg-item:hover {{ background: #F2F6F4; transform: translateX(2px); }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; }}
</style>
</head>
<body>
<div class="box">
  <div class="donut-wrap">
    <svg viewBox="0 0 200 200" id="dsvg">
      <circle class="ring-spin" cx="100" cy="100" r="87" fill="none" stroke="#DCE6E0" stroke-width="1.5" stroke-dasharray="6 10"/>
    </svg>
    <div class="center-txt" id="ctxt">
      <div class="c-top" id="ctop">{center_top}</div>
      <div class="c-sub" id="csub">{center_sub}</div>
    </div>
  </div>
  <div class="legend" id="dleg"></div>
</div>
<script>
  const items = {data_json};
  const total = items.reduce((s, x) => s + x.value, 0);
  const r = 68, C = 2 * Math.PI * r;
  const svg = document.getElementById("dsvg");
  const ctop = document.getElementById("ctop");
  const csub = document.getElementById("csub");
  const leg = document.getElementById("dleg");

  let offset = 0;
  items.forEach(it => {{
    const pct = (it.value / total) * 100;
    const len = (it.value / total) * C;
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("class", "seg");
    circle.setAttribute("cx", "100");
    circle.setAttribute("cy", "100");
    circle.setAttribute("r", r);
    circle.setAttribute("stroke", it.color);
    circle.setAttribute("stroke-width", "24");
    circle.setAttribute("stroke-dasharray", `${{Math.max(len - 2.5, 0)}} ${{C}}`);
    circle.setAttribute("stroke-dashoffset", -offset);
    offset += len;

    const focus = () => {{
      ctop.textContent = pct.toFixed(2) + "%";
      csub.textContent = it.label;
      ctop.style.color = it.color;
    }};
    const reset = () => {{
      ctop.textContent = "{center_top}";
      csub.textContent = "{center_sub}";
      ctop.style.color = "#19241E";
    }};
    circle.addEventListener("mouseenter", focus);
    circle.addEventListener("mouseleave", reset);
    svg.appendChild(circle);

    const row = document.createElement("div");
    row.className = "lg-item";
    row.innerHTML = `<span><i class="dot" style="background:${{it.color}}"></i>${{it.label}}</span><b>${{pct.toFixed(2)}}%</b>`;
    row.addEventListener("mouseenter", () => {{
      circle.setAttribute("stroke-width", "30");
      focus();
    }});
    row.addEventListener("mouseleave", () => {{
      circle.setAttribute("stroke-width", "24");
      reset();
    }});
    leg.appendChild(row);
  }});
</script>
</body>
</html>
"""
    components.html(html, height=282)


# ==========================================
# Sidebar Navigasi
# ==========================================
with st.sidebar:
    st.markdown(
        '<div style="display:flex; align-items:center; gap:10px; margin-bottom:1.1rem; padding: 0 2px;">'
        '<div style="width:38px; height:38px; border-radius:11px; background:linear-gradient(135deg,#3A815C 0%,#1E4A35 100%); display:flex; align-items:center; justify-content:center; box-shadow:0 4px 14px rgba(0,0,0,0.28);">'
        '<span class="ms-icon" style="color:#FFFFFF; font-size:21px;">school</span>'
        '</div>'
        '<div>'
        '<div style="font-weight:700; font-size:0.98rem; letter-spacing:-0.01em; color:#FFFFFF;">ELearn Analytics</div>'
        '<div style="font-size:0.7rem; color:#A8C9B7;">OULAD Performance</div>'
        '</div></div>',
        unsafe_allow_html=True
    )

    st.markdown('<div style="font-size:0.68rem; text-transform:uppercase; letter-spacing:0.08em; color:#8FB5A1; margin-bottom:4px; padding-left:2px;">Menu Utama</div>', unsafe_allow_html=True)
    menu = st.radio(
        "Navigasi",
        ["Dashboard", "Prediksi Mahasiswa", "Evaluasi Model", "Riwayat Simulasi"],
        label_visibility="collapsed"
    )

    st.markdown('<div style="height:0.8rem;"></div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.68rem; text-transform:uppercase; letter-spacing:0.08em; color:#8FB5A1; margin-bottom:4px; padding-left:2px;">Model Aktif</div>', unsafe_allow_html=True)
    selected_model = st.selectbox(
        "Pilih Model",
        ["XGBoost", "Feedforward NN (MLP)"],
        label_visibility="collapsed"
    )

    st.markdown(
        '<div style="margin-top:1.1rem; padding:12px; border-radius:12px; background:rgba(255,255,255,0.06); border:1px solid rgba(142,209,178,0.22); backdrop-filter:blur(8px);">'
        '<div style="display:flex; align-items:center; gap:6px; font-size:0.78rem; font-weight:600; color:#FFFFFF;">'
        '<span class="ms-icon" style="font-size:15px; color:#8ED1B2;">database</span> Dataset OULAD'
        '</div>'
        '<div style="font-size:0.72rem; color:#C1D8CB; margin-top:4px; line-height:1.45;">'
        '173.912 baris asesmen<br>20 kolom &rarr; 57 fitur proses<br>80:20 Stratified Split'
        '</div></div>',
        unsafe_allow_html=True
    )

# ==========================================
# Top Bar
# ==========================================
st.markdown(
    f'<div class="topbar">'
    f'<div class="search-pill"><span class="ms-icon" style="font-size:18px; color:#8A9891;">search</span><span>OULAD E-Learning Performance Analytics...</span></div>'
    f'<div class="profile-group">'
    f'<div class="icon-circle" title="Model: {selected_model}"><span class="ms-icon" style="font-size:19px;">notifications</span></div>'
    f'<div class="avatar-circle" title="UAP Machine Learning">ML</div>'
    f'</div></div>',
    unsafe_allow_html=True
)

# ==========================================
# Helper Prediksi & Pill
# ==========================================
def run_prediction(input_df, model_choice):
    X_input_proc = preprocessor.transform(input_df)
    if model_choice == "XGBoost":
        proba = xgb_model.predict_proba(X_input_proc)[0]
    else:
        proba = mlp_model.predict(X_input_proc, verbose=0)[0]

    pred_idx = int(np.argmax(proba))
    pred_label = str(class_names[pred_idx])
    confidence = float(proba[pred_idx] * 100)

    explainer = shap.TreeExplainer(xgb_model)
    shap_vals = explainer.shap_values(X_input_proc)
    if isinstance(shap_vals, list):
        vals_for_class = shap_vals[pred_idx][0]
    else:
        vals_for_class = shap_vals[0, :, pred_idx]

    shap_df = pd.DataFrame({
        "Fitur": feature_names,
        "SHAP Value": vals_for_class,
        "Abs SHAP": np.abs(vals_for_class)
    }).sort_values("Abs SHAP", ascending=False).head(8).sort_values("SHAP Value")

    return {
        "model": model_choice,
        "pred_label": pred_label,
        "confidence": confidence,
        "proba": proba,
        "shap_df": shap_df
    }

def status_pill_html(label):
    cls_map = {
        "Pass": "pill-pass",
        "Distinction": "pill-distinction",
        "Withdrawn": "pill-withdrawn",
        "Fail": "pill-fail"
    }
    return f'<span class="status-pill {cls_map.get(label, "pill-pass")}"><span class="pill-dot"></span>{label}</span>'

def make_cm_labels(cm):
    row_sum = cm.sum(axis=1, keepdims=True)
    pct = cm / row_sum * 100
    return [[f"{cm[i, j]:,}<br>({pct[i, j]:.1f}%)" for j in range(cm.shape[1])] for i in range(cm.shape[0])]

# ==========================================
# HALAMAN 1: DASHBOARD
# ==========================================
if menu == "Dashboard":
    st.markdown('<div class="page-title">Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Ringkasan performa model dan distribusi hasil belajar mahasiswa pada platform e-learning.</div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown('<div class="dash-card"><div class="kpi-label"><span class="ms-icon kpi-icon" style="font-size:17px;">table_rows</span> Total Data Latih &amp; Uji</div><div class="kpi-value">173,912</div><div class="kpi-trend">20 kolom &rarr; 57 fitur proses</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown('<div class="dash-card"><div class="kpi-label"><span class="ms-icon kpi-icon" style="font-size:17px;">monitoring</span> Akurasi XGBoost</div><div class="kpi-value">66.85%</div><div class="kpi-trend">+0.52% (+179 benar) vs MLP</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown('<div class="dash-card"><div class="kpi-label"><span class="ms-icon kpi-icon" style="font-size:17px;">neurology</span> Akurasi MLP (FNN)</div><div class="kpi-value">66.33%</div><div class="kpi-trend muted">F1-Weighted 61.14% | Macro 44.02%</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="dash-card"><div class="kpi-label"><span class="ms-icon kpi-icon" style="font-size:17px;">history</span> Simulasi Sesi Ini</div><div class="kpi-value">{len(st.session_state.history)}</div><div class="kpi-trend muted">Model aktif: {selected_model}</div></div>', unsafe_allow_html=True)

    st.markdown('<div style="height:1.1rem;"></div>', unsafe_allow_html=True)

    c_left, c_right = st.columns([1.65, 1])
    with c_left:
        with st.container(border=True):
            h1, h2 = st.columns([1.35, 1])
            with h1:
                st.markdown('<div class="card-kicker">Evaluasi Uji — 34,783 sampel</div><div class="card-title">Perbandingan Metrik Model</div>', unsafe_allow_html=True)
            with h2:
                chart_view = st.segmented_control("Tampilan", ["Semua", "XGBoost", "MLP"], default="Semua", label_visibility="collapsed")
            render_animated_spline_chart(chart_view or "Semua")

    with c_right:
        with st.container(border=True):
            st.markdown('<div class="card-title" style="margin-bottom:2px;">Distribusi Kelas Target</div><div class="card-kicker" style="margin-bottom:4px;">Total 173,912 data (proporsi identik di Train &amp; Test)</div>', unsafe_allow_html=True)
            render_animated_donut([
                {"label": "Pass", "value": 106021, "color": "#1D3A2A"},
                {"label": "Fail", "value": 28466, "color": "#D95D5D"},
                {"label": "Distinction", "value": 26330, "color": "#4A8B71"},
                {"label": "Withdrawn", "value": 13095, "color": "#EFA653"}
            ], center_top="173.9K", center_sub="Total Data")

    st.markdown('<div style="height:1.1rem;"></div>', unsafe_allow_html=True)

    b_left, b_right = st.columns([1.4, 1])
    with b_left:
        st.markdown(
            '<div class="dash-card">'
            '<div class="card-header"><div class="card-title"><span class="ms-icon" style="color:#4A8B71;">insights</span> Performa per Kelas (XGBoost)</div><span class="card-kicker">Test Set — 34,783 baris</span></div>'
            '<table class="clean-table"><thead><tr><th>Kelas Target</th><th>Support (%)</th><th>Precision</th><th>Recall</th><th>F1-Score</th></tr></thead><tbody>'
            '<tr><td><span class="status-pill pill-pass"><span class="pill-dot"></span>Pass</span></td><td>21,205 (60.96%)</td><td>0.68</td><td><span class="mini-bar-bg"><span class="mini-bar-fill" style="width:94%; background:linear-gradient(90deg,#1D3A2A,#3D7A59,#1D3A2A);"></span></span>0.94</td><td><b>0.79</b></td></tr>'
            '<tr><td><span class="status-pill pill-distinction"><span class="pill-dot"></span>Distinction</span></td><td>5,266 (15.14%)</td><td>0.67</td><td><span class="mini-bar-bg"><span class="mini-bar-fill" style="width:26%; background:linear-gradient(90deg,#4A8B71,#7AC1A3,#4A8B71);"></span></span>0.26</td><td><b>0.38</b></td></tr>'
            '<tr><td><span class="status-pill pill-fail"><span class="pill-dot"></span>Fail</span></td><td>5,693 (16.37%)</td><td>0.60</td><td><span class="mini-bar-bg"><span class="mini-bar-fill" style="width:26%; background:linear-gradient(90deg,#D95D5D,#EE8B8B,#D95D5D);"></span></span>0.26</td><td><b>0.37</b></td></tr>'
            '<tr><td><span class="status-pill pill-withdrawn"><span class="pill-dot"></span>Withdrawn</span></td><td>2,619 (7.53%)</td><td>0.57</td><td><span class="mini-bar-bg"><span class="mini-bar-fill" style="width:17%; background:linear-gradient(90deg,#EFA653,#F7CB8B,#EFA653);"></span></span>0.17</td><td><b>0.26</b></td></tr>'
            '</tbody></table></div>',
            unsafe_allow_html=True
        )
    with b_right:
        st.markdown(
            '<div class="dash-card">'
            '<div class="card-header"><div class="card-title"><span class="ms-icon" style="color:#C97A1B;">campaign</span> Catatan Analisis Utama</div></div>'
            '<div class="alert-row"><div class="alert-icon-box bg-rose"><span class="ms-icon" style="font-size:18px;">warning</span></div><div><div class="alert-title">Bias Kelas Mayoritas (Imbalance)</div><div class="alert-desc">Pass mendominasi 60.96% data. F1-Weighted (61.65%) jauh di atas F1-Macro (44.76%).</div></div></div>'
            '<div class="alert-row"><div class="alert-icon-box bg-amber"><span class="ms-icon" style="font-size:18px;">schedule</span></div><div><div class="alert-title">Pengaruh date_submitted (SHAP)</div><div class="alert-desc">Fitur terkuat untuk Withdrawn (unggul di atas score karena nilai Withdrawn sering masih tinggi).</div></div></div>'
            '<div class="alert-row"><div class="alert-icon-box bg-sky"><span class="ms-icon" style="font-size:18px;">analytics</span></div><div><div class="alert-title">score &amp; date Mendominasi Global</div><div class="alert-desc">SHAP global XGBoost dipimpin oleh score, date_submitted, dan date (tenggat waktu).</div></div></div>'
            '</div>',
            unsafe_allow_html=True
        )

# ==========================================
# HALAMAN 2: PREDIKSI MAHASISWA
# ==========================================
elif menu == "Prediksi Mahasiswa":
    st.markdown('<div class="page-title">Prediksi Mahasiswa</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-subtitle">Masukkan parameter asesmen dan profil mahasiswa untuk prediksi menggunakan model <b>{selected_model}</b>.</div>', unsafe_allow_html=True)

    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="card-title" style="margin-bottom:8px;"><span class="ms-icon" style="color:#1D3A2A;">assignment</span> Data Asesmen</div>', unsafe_allow_html=True)
            score = st.slider("Skor Asesmen (score)", 0.0, 100.0, 75.0, 1.0)
            date_submitted = st.number_input("Hari Pengumpulan (date_submitted)", -10, 600, 20)
            date = st.number_input("Tenggat Waktu (date)", 0, 300, 25)
            weight = st.number_input("Bobot Asesmen (weight)", 0.0, 100.0, 20.0, 1.0)
            assessment_type = st.selectbox("Tipe Asesmen", ["TMA", "CMA", "Exam"])
            is_banked = st.selectbox("Nilai Dialihkan (is_banked)", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)")

        with col2:
            st.markdown('<div class="card-title" style="margin-bottom:8px;"><span class="ms-icon" style="color:#4A8B71;">menu_book</span> Data Modul</div>', unsafe_allow_html=True)
            code_module = st.selectbox("Kode Modul", ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"])
            code_presentation = st.selectbox("Semester Presentasi", ["2013B", "2013J", "2014B", "2014J"])
            module_presentation_length = st.number_input("Durasi Modul (hari)", 200, 300, 268)
            studied_credits = st.number_input("SKS Diambil (studied_credits)", 30, 655, 60, 10)
            num_of_prev_attempts = st.number_input("Percobaan Sebelumnya", 0, 6, 0)

        with col3:
            st.markdown('<div class="card-title" style="margin-bottom:8px;"><span class="ms-icon" style="color:#366C91;">person</span> Profil Mahasiswa</div>', unsafe_allow_html=True)
            gender = st.selectbox("Jenis Kelamin", ["M", "F"])
            age_band = st.selectbox("Rentang Usia", ["0-35", "35-55", "55<="])
            highest_education = st.selectbox("Pendidikan Terakhir", ["HE Qualification", "A Level or Equivalent", "Lower Than A Level", "Post Graduate Qualification", "No Formal quals"])
            imd_band = st.selectbox("Indeks Ekonomi (imd_band)", ["0-10%", "10-20", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"])
            region = st.selectbox("Wilayah (region)", ["East Anglian Region", "Scotland", "North Western Region", "South East Region", "West Midlands Region", "Wales", "North Region", "South Region", "Ireland", "South West Region", "East Midlands Region", "Yorkshire Region", "London Region"])
            disability = st.selectbox("Disabilitas", ["N", "Y"])

        btn_col, _ = st.columns([1, 2.5])
        with btn_col:
            predict_clicked = st.button("Jalankan Prediksi", type="primary", use_container_width=True)

    input_df = pd.DataFrame([{
        "date_submitted": date_submitted, "is_banked": is_banked, "score": score,
        "date": date, "weight": weight, "num_of_prev_attempts": num_of_prev_attempts,
        "studied_credits": studied_credits, "module_presentation_length": module_presentation_length,
        "code_module": code_module, "code_presentation": code_presentation,
        "assessment_type": assessment_type, "gender": gender, "region": region,
        "highest_education": highest_education, "imd_band": imd_band,
        "age_band": age_band, "disability": disability
    }])

    if predict_clicked:
        res = run_prediction(input_df, selected_model)
        st.session_state.last_result = res
        st.session_state.history.insert(0, {
            "Modul": code_module, "Skor": score, "Pengumpulan (hr)": date_submitted,
            "Model": selected_model, "Prediksi": res["pred_label"], "Confidence": res["confidence"]
        })

    if st.session_state.last_result is not None:
        res = st.session_state.last_result
        st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
        r1, r2 = st.columns([1, 1.35])
        with r1:
            with st.container(border=True):
                st.markdown(
                    f'<div class="card-kicker">Hasil Klasifikasi</div>'
                    f'<div style="display:flex; align-items:center; justify-content:space-between; margin:6px 0 6px 0;">'
                    f'<div style="font-size:1.75rem; font-weight:700; color:#19241E;">{res["pred_label"]}</div>'
                    f'{status_pill_html(res["pred_label"])}</div>'
                    f'<div style="font-size:0.84rem; color:#6B7A72; margin-bottom:4px;">Model: <b>{res["model"]}</b></div>',
                    unsafe_allow_html=True
                )
                donut_items = [
                    {"label": str(c), "value": float(p * 100), "color": CLASS_COLORS.get(str(c), "#4A8B71")}
                    for c, p in zip(class_names, res["proba"])
                ]
                render_animated_donut(donut_items, center_top=f"{res['confidence']:.1f}%", center_sub=res["pred_label"])

        with r2:
            with st.container(border=True):
                st.markdown(f'<div class="card-title"><span class="ms-icon" style="color:#1D3A2A;">psychology</span> Explainable AI (SHAP)</div><div class="card-kicker" style="margin-bottom:8px;">Kontribusi 8 fitur teratas terhadap kelas <b>{res["pred_label"]}</b> (model XGBoost)</div>', unsafe_allow_html=True)
                shap_df = res["shap_df"]
                bar_colors = ["#D95D5D" if v < 0 else "#1D3A2A" for v in shap_df["SHAP Value"]]
                fig_shap = go.Figure(go.Bar(
                    x=shap_df["SHAP Value"], y=shap_df["Fitur"], orientation="h",
                    marker=dict(color=bar_colors),
                    hovertemplate="<b>%{y}</b><br>SHAP Value: %{x:.4f}<extra></extra>"
                ))
                fig_shap.add_vline(x=0, line_width=1, line_dash="dash", line_color="#9AA7A0")
                fig_shap.update_layout(
                    height=315, margin=dict(l=10, r=15, t=10, b=20),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(gridcolor="#EFF3F1", title="Dampak (Hijau = Mendukung, Merah = Menekan)"),
                    yaxis=dict(showgrid=False), font=dict(family="Plus Jakarta Sans", size=11.5, color="#37463E")
                )
                st.plotly_chart(fig_shap, use_container_width=True, config={"displayModeBar": False})

# ==========================================
# HALAMAN 3: EVALUASI MODEL
# ==========================================
elif menu == "Evaluasi Model":
    st.markdown('<div class="page-title">Evaluasi Model &amp; Transparansi Data</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Perbandingan metrik lengkap, Confusion Matrix (jumlah &amp; persen per baris), serta verifikasi EDA &amp; Preprocessing.</div>', unsafe_allow_html=True)

    # Ringkasan Perbandingan Model
    st.markdown(
        '<div class="dash-card" style="margin-bottom:1.1rem;">'
        '<div class="card-header"><div class="card-title"><span class="ms-icon" style="color:#1D3A2A;">leaderboard</span> Ringkasan Perbandingan Model</div><span class="card-kicker">Selisih Akurasi XGBoost vs MLP: <b>+0.52% (+179 prediksi benar)</b></span></div>'
        '<table class="clean-table"><thead><tr>'
        '<th>Model</th><th>Accuracy</th><th>Precision (W)</th><th>Recall (W)</th><th>F1-Weighted</th><th>F1-Macro</th><th>Prediksi Benar</th>'
        '</tr></thead><tbody>'
        '<tr><td><b>XGBoost</b> <span class="status-pill pill-pass" style="margin-left:6px;"><span class="pill-dot"></span>Terbaik</span></td><td><b>66.85%</b></td><td><b>65.45%</b></td><td><b>66.85%</b></td><td><b>61.65%</b></td><td><b>44.76%</b></td><td><b>23,251 / 34,783</b></td></tr>'
        '<tr><td><b>Feedforward NN (MLP)</b></td><td>66.33%</td><td>64.37%</td><td>66.33%</td><td>61.14%</td><td>44.02%</td><td>23,072 / 34,783</td></tr>'
        '</tbody></table></div>',
        unsafe_allow_html=True
    )

    cm_xgb = np.array([
        [1388, 12, 3861, 5],
        [51, 1506, 3937, 199],
        [602, 552, 19918, 133],
        [42, 439, 1699, 439]
    ])
    cm_mlp = np.array([
        [1434, 33, 3790, 9],
        [39, 1357, 3976, 321],
        [514, 686, 19832, 173],
        [54, 414, 1702, 449]
    ])
    cm_labels = ["Distinction", "Fail", "Pass", "Withdrawn"]

    m1, m2 = st.columns(2)
    with m1:
        with st.container(border=True):
            st.markdown('<div class="card-title"><span class="ms-icon" style="color:#1D3A2A;">grid_on</span> Confusion Matrix — XGBoost</div><div class="card-kicker">Benar: 23,251 / 34,783 (66.85%) &bull; Persen = proporsi per baris aktual</div>', unsafe_allow_html=True)
            fig_cm1 = go.Figure(data=go.Heatmap(
                z=cm_xgb, x=cm_labels, y=cm_labels,
                colorscale=[[0, "#F2F7F4"], [0.5, "#68A387"], [1, "#1D3A2A"]],
                text=make_cm_labels(cm_xgb), texttemplate="%{text}",
                hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z:,}<extra></extra>"
            ))
            fig_cm1.update_layout(height=360, margin=dict(l=10, r=10, t=18, b=10), paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(autorange="reversed", title="Aktual"), xaxis=dict(title="Prediksi"), font=dict(family="Plus Jakarta Sans", size=11.5))
            st.plotly_chart(fig_cm1, use_container_width=True, config={"displayModeBar": False})

    with m2:
        with st.container(border=True):
            st.markdown('<div class="card-title"><span class="ms-icon" style="color:#4A8B71;">grid_on</span> Confusion Matrix — MLP (FNN)</div><div class="card-kicker">Benar: 23,072 / 34,783 (66.33%) &bull; Best Epoch: 25 / 25</div>', unsafe_allow_html=True)
            fig_cm2 = go.Figure(data=go.Heatmap(
                z=cm_mlp, x=cm_labels, y=cm_labels,
                colorscale=[[0, "#F2F7F4"], [0.5, "#7FB3A1"], [1, "#2A6F58"]],
                text=make_cm_labels(cm_mlp), texttemplate="%{text}",
                hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z:,}<extra></extra>"
            ))
            fig_cm2.update_layout(height=360, margin=dict(l=10, r=10, t=18, b=10), paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(autorange="reversed", title="Aktual"), xaxis=dict(title="Prediksi"), font=dict(family="Plus Jakarta Sans", size=11.5))
            st.plotly_chart(fig_cm2, use_container_width=True, config={"displayModeBar": False})

    st.markdown('<div style="height:1.1rem;"></div>', unsafe_allow_html=True)

    # Baris Transparansi EDA & Preprocessing
    e1, e2, e3 = st.columns([1, 1.35, 1.15])
    with e1:
        st.markdown(
            '<div class="dash-card">'
            '<div class="card-header"><div class="card-title"><span class="ms-icon" style="color:#C97A1B;">cleaning_services</span> Missing Values</div><span class="card-kicker">Sebelum Imputasi</span></div>'
            '<table class="clean-table"><thead><tr><th>Kolom</th><th>Kosong</th><th>%</th><th>Strategi</th></tr></thead><tbody>'
            '<tr><td><code>score</code></td><td>173</td><td>0.10%</td><td>Median</td></tr>'
            '<tr><td><code>date</code></td><td>2,865</td><td>1.65%</td><td>Median</td></tr>'
            '<tr><td><code>imd_band</code></td><td>7,697</td><td>4.43%</td><td>Modus</td></tr>'
            '</tbody></table>'
            '<div style="font-size:0.75rem; color:#6E7D75; margin-top:10px; line-height:1.45;">'
            '<b>date:</b> Median 129 | Mean 130.6<br>'
            '<b>date_submitted:</b> Median 116 | Mean 116.0 (ekor outlier s.d. ~hari 600)'
            '</div></div>',
            unsafe_allow_html=True
        )
    with e2:
        st.markdown(
            '<div class="dash-card">'
            '<div class="card-header"><div class="card-title"><span class="ms-icon" style="color:#1D3A2A;">pie_chart</span> Verifikasi Stratified Split (80:20)</div><span class="card-kicker">57 fitur pasca-encoding</span></div>'
            '<table class="clean-table"><thead><tr><th>Kelas</th><th>Train (139,129)</th><th>Test (34,783)</th></tr></thead><tbody>'
            '<tr><td><b>Distinction</b></td><td>21,064 (15.14%)</td><td>5,266 (15.14%)</td></tr>'
            '<tr><td><b>Fail</b></td><td>22,773 (16.37%)</td><td>5,693 (16.37%)</td></tr>'
            '<tr><td><b>Pass</b></td><td>84,816 (60.96%)</td><td>21,205 (60.96%)</td></tr>'
            '<tr><td><b>Withdrawn</b></td><td>10,476 (7.53%)</td><td>2,619 (7.53%)</td></tr>'
            '</tbody></table></div>',
            unsafe_allow_html=True
        )
    with e3:
        st.markdown(
            '<div class="dash-card">'
            '<div class="card-header"><div class="card-title"><span class="ms-icon" style="color:#366C91;">bar_chart</span> Top 5 Fitur Global (SHAP)</div><span class="card-kicker">XGBoost (500 sampel)</span></div>'
            '<div class="alert-row"><div class="alert-icon-box bg-sky"><b style="font-size:0.85rem;">1</b></div><div><div class="alert-title"><code>score</code></div><div class="alert-desc">Paling dominan membedakan Distinction &amp; Fail.</div></div></div>'
            '<div class="alert-row"><div class="alert-icon-box bg-amber"><b style="font-size:0.85rem;">2</b></div><div><div class="alert-title"><code>date_submitted</code></div><div class="alert-desc">Indikator utama untuk prediksi kelas Withdrawn.</div></div></div>'
            '<div class="alert-row"><div class="alert-icon-box bg-rose"><b style="font-size:0.85rem;">3</b></div><div><div class="alert-title"><code>date</code>, <code>highest_education</code>, <code>weight</code></div><div class="alert-desc">Tenggat waktu, pendidikan &lt; A Level, dan bobot tugas.</div></div></div>'
            '</div>',
            unsafe_allow_html=True
        )

# ==========================================
# HALAMAN 4: RIWAYAT SIMULASI
# ==========================================
elif menu == "Riwayat Simulasi":
    st.markdown('<div class="page-title">Riwayat Simulasi</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Daftar hasil prediksi yang telah dijalankan selama sesi ini.</div>', unsafe_allow_html=True)

    if len(st.session_state.history) == 0:
        st.markdown(
            '<div class="dash-card" style="text-align:center; padding:3rem 1rem;">'
            '<span class="ms-icon" style="font-size:40px; color:#9FB0A7;">inbox</span>'
            '<div style="font-weight:600; font-size:1rem; margin-top:8px; color:#2C3A33;">Belum ada simulasi</div>'
            '<div style="font-size:0.84rem; color:#7A8981; margin-top:4px;">Buka menu Prediksi Mahasiswa untuk mulai menjalankan simulasi pertama.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        rows_list = []
        for h in st.session_state.history:
            conf = float(h["Confidence"])
            bar_color = CLASS_COLORS.get(h["Prediksi"], "#1D3A2A")
            rows_list.append(
                f'<tr>'
                f'<td><b>{h["Modul"]}</b></td>'
                f'<td>{h["Skor"]:.1f}</td>'
                f'<td>Hari ke-{h["Pengumpulan (hr)"]}</td>'
                f'<td>{h["Model"]}</td>'
                f'<td>{status_pill_html(h["Prediksi"])}</td>'
                f'<td><span class="mini-bar-bg"><span class="mini-bar-fill" style="width:{conf:.0f}%; background:{bar_color};"></span></span>{conf:.1f}%</td>'
                f'</tr>'
            )
        rows_html = "".join(rows_list)
        st.markdown(
            '<div class="dash-card">'
            '<table class="clean-table"><thead><tr>'
            '<th>Modul</th><th>Skor</th><th>Pengumpulan</th><th>Model</th><th>Hasil Prediksi</th><th>Confidence</th>'
            f'</tr></thead><tbody>{rows_html}</tbody></table></div>',
            unsafe_allow_html=True
        )
        st.markdown('<div style="height:0.8rem;"></div>', unsafe_allow_html=True)
        if st.button("Hapus Riwayat Sesi"):
            st.session_state.history = []
            st.rerun()