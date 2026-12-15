"""
PneumoLite — Aplikasi Klasifikasi Pneumonia pada Citra X-Ray Dada
Berbasis CNN Ringan dengan Depthwise Separable Convolution dan Magnitude Pruning

Penelitian Dosen Pemula (PDP) BIMA 2026 — Universitas Mikroskil
Jalankan:  streamlit run app.py
"""

import os
import sys
import math
import time
import tempfile
import threading
import importlib
import inspect
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# =========================================================
# KONFIGURASI — SESUAIKAN DENGAN NOTEBOOK ANDA
# =========================================================
FOLDER_APP = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(FOLDER_APP, "dsc_p50_s42.keras")   # model DSC + pruning 50%, seed 42 (eksperimen revisi, Zenodo v2)

# Urutan kelas HARUS sama dengan urutan label saat training.
# Cek di notebook: train_generator.class_indices  atau  urutan LabelEncoder.
CLASS_NAMES = ["Normal", "Pneumonia Bakteri", "Pneumonia Virus"]   # label 0, 1, 2 sesuai naskah (Bagian 2.2)

IMG_SIZE = 224          # ukuran input model (224x224)
NORMALIZE = True        # True -> piksel dibagi 255

# Sesuai naskah revisi Sinkron (v12.6): Tabel 3 (akurasi) dan Tabel 5 (efisiensi, seed 42)
HASIL_EKSPERIMEN = [
    # model, akurasi, keterangan akurasi, parameter, ukuran gzip, dipakai
    ("CNN baseline", "77,48%", "rata-rata 5 kali latih", "422.563", "1.532 KB", False),
    ("CNN + DSC", "75,53%", "rata-rata 5 kali latih", "80.268", "291 KB", False),
    ("DSC + pruning 50%", "73,38%", "rata-rata 5 kali latih", "80.268", "178 KB", True),
    ("DSC + pruning 70%", "69,28%", "rata-rata 5 kali latih", "80.268", "124 KB", False),
    ("ResNet50", "77,78%", "1 kali latih", "23.850.371", "85.876 KB", False),
    ("MobileNetV2", "77,53%", "1 kali latih", "± 2,42 juta", "–", False),
]
# Pemeriksaan kelayakan foto (lapis 2). File dibuat dengan buat_ood_stats.py di Colab; opsional.
OOD_PATH = os.path.join(FOLDER_APP, "ood_stats.npz")
AKURASI_MODEL_DIPAKAI = "76,4%"   # DSC + pruning 50%, seed 42 (selisih -0,36 poin dari DSC + ft0 = 76,79%)

PENCIPTA = [
    ("Arisman", "Universitas Mikroskil"),
    ("Nuraina", "Universitas Mikroskil"),
    ("Kelvin", "Universitas Mikroskil"),
]
PENDAMPING = [   # pendampingan akademik, di luar tim pelaksana BIMA
    ("Frans Mikael Sinaga", "Universitas Pelita Harapan"),
    ("Nurhayati", "Universitas Mikroskil"),
]

KELAS_INFO = {
    "Normal": {
        "warna": "#30D158", "grad": "linear-gradient(135deg,#34C759 0%,#2FC6A8 55%,#30B0C7 100%)",
        "ikon": "✓", "teks": "Model tidak mendeteksi pola pneumonia pada foto ini. Hasil ini bukan jaminan bahwa paru-paru sehat.",
    },
    "Pneumonia Bakteri": {
        "warna": "#FF9F0A", "grad": "linear-gradient(135deg,#FFB340 0%,#FF8A1F 50%,#FF5E3A 100%)",
        "ikon": "!", "teks": "Model mengenali pola yang menyerupai pneumonia bakteri pada foto ini. Mohon konsultasikan dengan dokter.",
    },
    "Pneumonia Virus": {
        "warna": "#FF375F", "grad": "linear-gradient(135deg,#FF5E7E 0%,#FF375F 45%,#BF5AF2 100%)",
        "ikon": "!", "teks": "Model mengenali pola yang menyerupai pneumonia virus pada foto ini. Mohon konsultasikan dengan dokter.",
    },
}

# =========================================================
# TAMPILAN — gaya "Liquid Glass" iOS
# =========================================================
st.set_page_config(page_title="PneumoLite", page_icon="🫁", layout="centered",
                   initial_sidebar_state="collapsed")

CSS = """
<style>
@property --p { syntax: '<number>'; inherits: false; initial-value: 0; }

:root{
  --font: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif;
  --text:#111114; --sub:#3C3C43; --muted:#6E6E73; --blue:#0A84FF; --indigo:#5E5CE6;
  --glass: rgba(255,255,255,.52); --glass-hi: rgba(255,255,255,.80);
  --radius: 28px;
  --shadow: 0 1px 1px rgba(0,0,0,.03), 0 12px 40px -8px rgba(40,60,140,.18);
}
html{ font-size:18px; }
html, body, .stApp, button, input, textarea{ font-family: var(--font) !important; -webkit-font-smoothing: antialiased; }
.stApp p, .stApp li, .stApp label{ font-size:1.05rem; line-height:1.6; }

/* ---------- Latar: gradasi hidup yang bergerak perlahan ---------- */
.stApp{ background:#EEF2FA; color:var(--text); }
.stApp::before, .stApp::after{
  content:""; position:fixed; z-index:0; pointer-events:none; border-radius:50%; filter: blur(70px); opacity:.85;
}
.stApp::before{
  width:62vmax; height:62vmax; top:-22vmax; left:-18vmax;
  background: radial-gradient(circle at 30% 30%, #7CC4FF 0%, #5E5CE6 45%, transparent 70%);
  animation: drift1 22s ease-in-out infinite alternate;
}
.stApp::after{
  width:58vmax; height:58vmax; bottom:-24vmax; right:-20vmax;
  background: radial-gradient(circle at 60% 40%, #FF9ECF 0%, #BF5AF2 40%, #64D2FF 75%, transparent 80%);
  animation: drift2 26s ease-in-out infinite alternate;
}
@keyframes drift1{ to{ transform: translate(12vmax, 10vmax) scale(1.12); } }
@keyframes drift2{ to{ transform: translate(-10vmax, -12vmax) scale(1.08); } }
[data-testid="stAppViewContainer"], [data-testid="stMain"]{ position:relative; z-index:1; background:transparent; }
header[data-testid="stHeader"]{ background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"]{ visibility:hidden; height:0; }
.block-container{ max-width: 880px; padding: 1.4rem 1rem 5rem 1rem; }

/* ---------- Animasi muncul ---------- */
@keyframes rise{ from{ opacity:0; transform: translateY(14px) scale(.985); } to{ opacity:1; transform:none; } }
.glass, .result, .note, .tile, .hero{ animation: rise .55s cubic-bezier(.2,.8,.2,1) both; }

/* ---------- Kaca cair ---------- */
.glass{
  position:relative; background: var(--glass);
  -webkit-backdrop-filter: blur(30px) saturate(190%); backdrop-filter: blur(30px) saturate(190%);
  border-radius: var(--radius); box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,.95);
  padding: 1.4rem 1.5rem; margin-bottom: 1.1rem;
}
.glass::before{   /* bingkai berkilau */
  content:""; position:absolute; inset:0; border-radius:inherit; padding:1.2px; pointer-events:none;
  background: linear-gradient(140deg, rgba(255,255,255,.95), rgba(255,255,255,.15) 40%, rgba(255,255,255,.6) 100%);
  -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
  -webkit-mask-composite: xor; mask-composite: exclude;
}

/* ---------- Hero ---------- */
.hero{ text-align:center; padding: .8rem 0 1.4rem 0; }
.app-icon{
  width:84px; height:84px; margin:0 auto .9rem auto; border-radius:22px;
  display:flex; align-items:center; justify-content:center; font-size:44px; position:relative;
  background: linear-gradient(150deg,#6AD1FF 0%,#0A84FF 50%,#5E5CE6 100%);
  box-shadow: 0 18px 40px -10px rgba(10,132,255,.6), inset 0 2px 2px rgba(255,255,255,.55), inset 0 -6px 14px rgba(0,0,40,.18);
}
.app-icon::after{ content:""; position:absolute; inset:4px 8px 50% 8px; border-radius:18px 18px 40% 40%;
  background: linear-gradient(180deg, rgba(255,255,255,.55), rgba(255,255,255,0)); }
.hero h1{
  font-size:2.6rem; font-weight:800; letter-spacing:-.035em; margin:0; line-height:1.05; padding:0;
  background: linear-gradient(120deg,#0B1B3F 0%,#2A3BA8 55%,#7A3FD6 100%);
  -webkit-background-clip:text; background-clip:text; color:transparent;
}
.hero .sub{ margin:.5rem auto 0 auto; max-width:30rem; color:var(--sub); font-size:1.12rem; line-height:1.5; }
.pill{
  display:inline-flex; align-items:center; gap:8px; padding:7px 14px; border-radius:999px;
  font-size:.95rem; font-weight:600; margin-top:.9rem; color:var(--sub);
  background: var(--glass-hi); -webkit-backdrop-filter: blur(20px); backdrop-filter: blur(20px);
  box-shadow: 0 4px 14px rgba(0,0,0,.06), inset 0 1px 0 #fff;
}
.dot{ width:9px; height:9px; border-radius:50%; display:inline-block; box-shadow:0 0 0 4px rgba(48,209,88,.18); }

/* ---------- Tab: kapsul kaca melayang ---------- */
.stTabs [role="tablist"]{
  position: sticky; top: .6rem; z-index: 50;
  display:flex; gap:4px; padding:5px; border-radius:999px; border:none !important; margin-bottom:1.2rem;
  background: rgba(255,255,255,.55);
  -webkit-backdrop-filter: blur(26px) saturate(200%); backdrop-filter: blur(26px) saturate(200%);
  box-shadow: 0 10px 30px -10px rgba(40,60,140,.25), inset 0 1px 0 rgba(255,255,255,.95);
  overflow-x:auto; scrollbar-width:none;
}
.stTabs [role="tablist"]::-webkit-scrollbar{ display:none; }
.stTabs [role="tablist"]::before, .stTabs [role="tablist"]::after{ display:none !important; }
.stTabs hr, .stTabs [data-testid="stTabsBorder"]{ display:none !important; }
.stTabs [role="tab"]{
  flex:1 1 0; display:flex; align-items:center; justify-content:center; gap:8px;
  min-height:52px; padding:0 14px !important; margin:0 !important; border-radius:999px;
  white-space:nowrap; background:transparent; border:none !important; cursor:pointer;
  transition: background .35s cubic-bezier(.2,.8,.2,1), box-shadow .35s, transform .2s;
}
.stTabs [role="tab"]:active{ transform: scale(.96); }
.stTabs [role="tab"] p{ font-weight:600 !important; font-size:1.02rem !important; color:var(--sub) !important; margin:0; }
.stTabs [role="tab"]::before{ font-size:1.15rem; line-height:1; }
.stTabs [role="tab"]:nth-child(1)::before{ content:"🩺"; }
.stTabs [role="tab"]:nth-child(2)::before{ content:"🗂️"; }
.stTabs [role="tab"]:nth-child(3)::before{ content:"🔬"; }
.stTabs [role="tab"]:nth-child(4)::before{ content:"ℹ️"; }
.stTabs [role="tab"][aria-selected="true"]{
  background: #fff !important;
  box-shadow: 0 6px 16px -4px rgba(10,60,160,.25), inset 0 1px 0 #fff;
}
.stTabs [role="tab"][aria-selected="true"] p{ color: var(--blue) !important; }
.stTabs .react-aria-SelectionIndicator,
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{ display:none !important; }
.stTabs [role="tabpanel"]{ padding-top:0 !important; }

/* ---------- Judul langkah ---------- */
.step-head{ display:flex; align-items:center; gap:12px; margin:.2rem 0 .8rem .2rem; }
.step-head .num{
  width:38px; height:38px; border-radius:12px; flex:0 0 38px; display:flex; align-items:center; justify-content:center;
  color:#fff; font-weight:800; font-size:1.1rem;
  background: linear-gradient(150deg,#6AD1FF,#0A84FF 60%,#5E5CE6); box-shadow: 0 8px 18px -6px rgba(10,132,255,.6);
}
.step-head .t{ font-size:1.3rem; font-weight:700; letter-spacing:-.015em; }

/* ---------- Pengunggah foto ---------- */
[data-testid="stFileUploader"] > label{ display:none !important; }
[data-testid="stFileUploaderDropzone"]{
  display:flex; flex-direction:column; align-items:center; justify-content:center; gap:.85rem; text-align:center;
  min-height: 230px; padding: 1.6rem 1.2rem !important; border-radius: var(--radius) !important;
  background: var(--glass) !important; border: none !important;
  -webkit-backdrop-filter: blur(30px) saturate(190%); backdrop-filter: blur(30px) saturate(190%);
  box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,.95), inset 0 0 0 1.5px rgba(10,132,255,.18);
  transition: transform .25s ease, box-shadow .25s ease;
}
[data-testid="stFileUploaderDropzone"]:hover{ transform: translateY(-2px); box-shadow: 0 18px 46px -12px rgba(10,132,255,.35), inset 0 0 0 1.5px rgba(10,132,255,.35); }
[data-testid="stFileUploaderDropzone"]::before{
  content:"🫁"; font-size:2.6rem; width:84px; height:84px; border-radius:26px;
  display:flex; align-items:center; justify-content:center;
  background: linear-gradient(150deg, rgba(106,209,255,.35), rgba(94,92,230,.25));
  box-shadow: inset 0 1px 0 rgba(255,255,255,.9); align-self:center; margin:0 auto;
}
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"])::before,
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderFile"])::before{ display:none; }
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"]){ min-height:auto; }
[data-testid="stFileUploaderDropzone"] button:not([kind="minimal"]){
  font-size:0 !important; min-height:58px; min-width:230px; border-radius:999px !important; border:none !important;
  background: linear-gradient(180deg,#4AA6FF 0%,#0A84FF 55%,#0071E3 100%) !important; color:#fff !important;
  box-shadow: 0 12px 26px -8px rgba(10,132,255,.65), inset 0 1px 0 rgba(255,255,255,.5);
  transition: transform .15s ease;
}
[data-testid="stFileUploaderDropzone"] button:not([kind="minimal"]):active{ transform: scale(.96); }
[data-testid="stFileUploaderDropzone"] button:not([kind="minimal"]) *{ display:none !important; }
[data-testid="stFileUploaderDropzone"] button:not([kind="minimal"])::after{ content:"📷  Pilih Foto"; font-size:1.15rem; font-weight:700; color:#fff; }
[data-testid="stFileUploaderDropzone"] button[aria-label="Add files"]{ min-width:200px; min-height:52px; padding:0 1.2rem !important; }
[data-testid="stFileUploaderDropzone"] button[aria-label="Add files"]::after{ content:"🔄  Ganti Foto"; font-size:1.05rem; }
[data-testid="stFileUploaderDropzone"] > div{ display:flex; flex-wrap:wrap; justify-content:center; align-items:center; gap:.8rem; width:100%; }
[data-testid="stFileUploaderDropzoneInstructions"] *{ display:none !important; }
[data-testid="stFileUploaderDropzoneInstructions"]::after{
  content:"Tekan tombol di atas untuk memilih foto rontgen dari galeri atau penyimpanan perangkat.";
  display:block; max-width:24rem; margin:0 auto; text-align:center; font-size:1.02rem; color:var(--sub); line-height:1.5;
}
[data-testid="stFileChip"]{ background: rgba(255,255,255,.85); border-radius:16px; padding:.45rem .7rem; box-shadow: 0 4px 12px rgba(0,0,0,.06); }
[data-testid="stFileChip"] *, [data-testid="stFileUploaderFile"] *{ font-size:1rem !important; }
[data-testid="stSpinner"] *{ font-size:1.1rem !important; }

/* ---------- Tombol umum ---------- */
.stButton>button, .stDownloadButton>button{
  border-radius: 999px; font-weight:700; padding:.75rem 1.3rem; min-height:56px; font-size:1.08rem; border:none;
  background: rgba(255,255,255,.75); color: var(--text);
  -webkit-backdrop-filter: blur(20px); backdrop-filter: blur(20px);
  box-shadow: 0 6px 18px -8px rgba(0,0,0,.2), inset 0 1px 0 #fff;
  transition: transform .15s ease, box-shadow .2s ease;
}
.stButton>button[kind="primary"]{
  background: linear-gradient(180deg,#4AA6FF 0%,#0A84FF 55%,#0071E3 100%); color:#fff;
  box-shadow: 0 12px 26px -8px rgba(10,132,255,.65), inset 0 1px 0 rgba(255,255,255,.5);
}
.stButton>button:hover, .stDownloadButton>button:hover{ transform: translateY(-1px); }
.stButton>button:active, .stDownloadButton>button:active{ transform: scale(.97); }

/* ---------- Foto ---------- */
[data-testid="stImage"] img{ border-radius: var(--radius); box-shadow: 0 22px 48px -16px rgba(0,0,40,.45); }

/* ---------- Kartu hasil ---------- */
.result{
  position:relative; overflow:hidden; border-radius: 32px; padding: 1.5rem; color:#fff;
  box-shadow: 0 26px 50px -18px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.55);
  margin-bottom: 1.1rem;
}
.result::before{ content:""; position:absolute; width:240px; height:240px; right:-70px; top:-90px; border-radius:50%;
  background: radial-gradient(circle, rgba(255,255,255,.45), transparent 65%); }
.result::after{ content:""; position:absolute; inset:0 0 58% 0;
  background: linear-gradient(180deg, rgba(255,255,255,.28), rgba(255,255,255,0)); pointer-events:none; }
.result .lbl{ font-size:.9rem; font-weight:700; opacity:.92; text-transform:uppercase; letter-spacing:.08em; position:relative; }
.result .kelas{ font-size:2.1rem; font-weight:800; letter-spacing:-.03em; line-height:1.1; margin:.35rem 0 .45rem 0; position:relative; }
.result .desc{ font-size:1.12rem; line-height:1.5; opacity:.97; position:relative; }
.result .wrap{ display:flex; align-items:center; gap:1.3rem; position:relative; }
.ring{
  --p:0; width:132px; height:132px; flex:0 0 132px; border-radius:50%; position:relative;
  background: conic-gradient(#fff calc(var(--p) * 1%), rgba(255,255,255,.25) 0);
  -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 13px), #000 calc(100% - 12px));
          mask: radial-gradient(farthest-side, transparent calc(100% - 13px), #000 calc(100% - 12px));
  animation: fillring 1.2s cubic-bezier(.2,.8,.2,1) forwards;
}
@keyframes fillring{ from{ --p:0; } to{ --p: var(--target); } }
.ring-box{ position:relative; width:132px; height:132px; flex:0 0 132px; }
.ring-box .val{ position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.ring-box .val b{ font-size:2rem; font-weight:800; letter-spacing:-.03em; line-height:1; }
.ring-box .val span{ font-size:.8rem; font-weight:600; opacity:.9; margin-top:4px; }

/* ---------- Bar kemungkinan ---------- */
.prob{ margin:.4rem 0 1.05rem 0; }
.prob .top{ display:flex; justify-content:space-between; align-items:center; font-size:1.1rem; font-weight:600; margin-bottom:8px; }
.prob .top .v{ color:var(--sub); font-variant-numeric: tabular-nums; font-weight:700; }
.prob .top .n{ display:flex; align-items:center; gap:10px; }
.prob .top .n i{ width:12px; height:12px; border-radius:4px; display:inline-block; }
.track{ height:16px; border-radius:999px; background: rgba(120,120,140,.14); overflow:hidden; box-shadow: inset 0 1px 2px rgba(0,0,0,.06); }
.fill{ height:100%; border-radius:999px; transform-origin:left; animation: grow 1s cubic-bezier(.2,.8,.2,1) both;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.5); }
@keyframes grow{ from{ transform: scaleX(0); } to{ transform: scaleX(1); } }

/* ---------- Teks & info ---------- */
.section-title{ font-size:1.4rem; font-weight:800; letter-spacing:-.02em; line-height:1.25; margin:0 0 .9rem 0; }
.muted{ color:var(--sub); font-size:1.02rem; }
.note{
  display:flex; gap:14px; align-items:flex-start;
  border-radius:24px; padding:1.05rem 1.15rem; font-size:1.05rem; line-height:1.55; margin-bottom:1.1rem;
  background: rgba(255,244,225,.75); -webkit-backdrop-filter: blur(20px); backdrop-filter: blur(20px);
  box-shadow: 0 10px 30px -14px rgba(255,140,0,.45), inset 0 1px 0 rgba(255,255,255,.9);
}
.note .ic{ flex:0 0 40px; height:40px; border-radius:13px; display:flex; align-items:center; justify-content:center;
  font-size:1.2rem; background: linear-gradient(150deg,#FFC861,#FF9F0A); color:#fff; box-shadow: 0 6px 14px -4px rgba(255,159,10,.6); }
.note.info{ background: rgba(228,240,255,.75); box-shadow: 0 10px 30px -14px rgba(10,132,255,.45), inset 0 1px 0 rgba(255,255,255,.9); }
.note.info .ic{ background: linear-gradient(150deg,#6AD1FF,#0A84FF); box-shadow: 0 6px 14px -4px rgba(10,132,255,.6); }

/* ---------- Kartu langkah (cara pakai) ---------- */
.tiles{ display:grid; grid-template-columns: repeat(3,1fr); gap:12px; margin-bottom:1.1rem; }
.tile{
  border-radius:24px; padding:1.1rem; background: var(--glass);
  -webkit-backdrop-filter: blur(26px) saturate(180%); backdrop-filter: blur(26px) saturate(180%);
  box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,.95);
}
.tiles.two{ grid-template-columns: repeat(2,1fr); }
.tile:nth-child(2){ animation-delay:.08s; } .tile:nth-child(3){ animation-delay:.16s; }
.tile .ic{ width:52px; height:52px; border-radius:16px; display:flex; align-items:center; justify-content:center;
  font-size:1.6rem; margin-bottom:.7rem; box-shadow: inset 0 1px 0 rgba(255,255,255,.8); }
.tile .t{ font-weight:700; font-size:1.1rem; letter-spacing:-.01em; }
.tile .d{ font-size:1rem; color:var(--sub); margin-top:.25rem; line-height:1.45; }

/* ---------- Daftar ala iOS ---------- */
.list{ border-radius:22px; overflow:hidden; background: rgba(255,255,255,.7); box-shadow: inset 0 1px 0 #fff; }
.list .item{ display:flex; justify-content:space-between; align-items:center; gap:12px;
  padding:1rem 1.15rem; border-bottom: .5px solid rgba(60,60,67,.15); font-size:1.08rem; line-height:1.45; }
.list .item:last-child{ border-bottom:none; }
.list .item .r{ color:var(--muted); text-align:right; font-variant-numeric: tabular-nums; }
.list .item.hl{ background: linear-gradient(90deg, rgba(10,132,255,.12), rgba(94,92,230,.06)); }
.badge{ font-size:.8rem; font-weight:700; color:#fff; padding:3px 10px; border-radius:999px; margin-left:8px; vertical-align:2px;
  background: linear-gradient(150deg,#4AA6FF,#0A84FF); }
.av{ width:40px; height:40px; border-radius:50%; flex:0 0 40px; display:inline-flex; align-items:center; justify-content:center;
  color:#fff; font-weight:700; margin-right:12px; background: linear-gradient(150deg,#6AD1FF,#5E5CE6); }

/* ---------- Statistik ---------- */
.stats{ display:grid; grid-template-columns: repeat(auto-fit,minmax(130px,1fr)); gap:10px; }
.stat{ background: rgba(255,255,255,.72); border-radius:20px; padding:.95rem; box-shadow: inset 0 1px 0 #fff; }
.stat .v{ font-size:1.6rem; font-weight:800; letter-spacing:-.03em; }
.stat .k{ font-size:.95rem; color:var(--muted); font-weight:500; margin-top:2px; }

/* ---------- Lain-lain ---------- */
[data-testid="stExpander"]{ border:none !important; border-radius:22px !important; overflow:hidden;
  background: var(--glass); -webkit-backdrop-filter: blur(24px); backdrop-filter: blur(24px);
  box-shadow: var(--shadow), inset 0 1px 0 #fff; }
[data-testid="stExpander"] summary p{ font-size:1.08rem !important; font-weight:600; }
[data-testid="stDataFrame"]{ border-radius:16px; overflow:hidden; }
[data-testid="stProgress"] > div > div{ border-radius:999px; }
.footer{ text-align:center; color:var(--muted); font-size:.95rem; margin-top:1.8rem; }

/* ---------- Layar persiapan (pertama kali dibuka) ---------- */
.boot{ max-width:640px; margin: .5rem auto 1.2rem auto; }
.boot .head{ display:flex; align-items:center; gap:14px; margin-bottom:.9rem; }
.boot .spin{ width:44px; height:44px; border-radius:50%; flex:0 0 44px;
  border:4px solid rgba(10,132,255,.18); border-top-color:#0A84FF; animation: spin 1s linear infinite; }
.boot .spin.ok{ animation:none; border-color:#30D158; background:#30D158; color:#fff; display:flex; align-items:center;
  justify-content:center; font-weight:800; font-size:1.3rem; }
@keyframes spin{ to{ transform: rotate(360deg); } }
.boot .ttl{ font-size:1.3rem; font-weight:800; letter-spacing:-.015em; line-height:1.25; }
.boot .stl{ font-size:1rem; color:var(--sub); line-height:1.45; }
.boot .bar{ height:16px; border-radius:999px; background: rgba(120,120,140,.16); overflow:hidden; margin:.4rem 0 .35rem 0; }
.boot .bar > div{ height:100%; border-radius:999px;
  background: linear-gradient(90deg,#6AD1FF,#0A84FF 60%,#5E5CE6); box-shadow: inset 0 1px 0 rgba(255,255,255,.5); }
.boot .pct{ display:flex; justify-content:space-between; font-size:.95rem; color:var(--sub); font-weight:600; margin-bottom:.9rem; }
.boot .lib{ display:flex; align-items:center; gap:12px; padding:.7rem .9rem; border-bottom:.5px solid rgba(60,60,67,.15); }
.boot .lib:last-child{ border-bottom:none; }
.boot .lib .st{ width:28px; height:28px; flex:0 0 28px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  font-size:.9rem; font-weight:800; color:#fff; background: rgba(120,120,140,.25); }
.boot .lib.done .st{ background:#30D158; }
.boot .lib.run .st{ background: transparent; border:3px solid rgba(10,132,255,.2); border-top-color:#0A84FF; animation: spin .9s linear infinite; }
.boot .lib .nm{ font-weight:700; font-size:1.05rem; }
.boot .lib .ds{ font-size:.92rem; color:var(--sub); line-height:1.35; }
.boot .lib .inf{ margin-left:auto; text-align:right; font-size:.9rem; color:var(--muted); white-space:nowrap; font-variant-numeric: tabular-nums; }
.boot .lib.wait{ opacity:.55; }

/* ---------- Pratinjau foto sebelum diproses ---------- */
.ready .nm{ font-weight:700; font-size:1.1rem; word-break:break-all; }
.ready .meta{ color:var(--sub); font-size:1rem; margin-top:.2rem; }

/* ---------- Pilihan sumber foto & kamera ---------- */
[data-testid="stButtonGroup"], [data-testid="stButtonGroup"] > div, .stElementContainer:has([data-testid="stButtonGroup"]){ width:100% !important; max-width:100% !important; }
[data-testid="stButtonGroup"]{ margin-bottom:.4rem; }
[data-testid="stButtonGroup"] > div{ width:100%; display:flex; gap:4px; padding:5px; border-radius:999px;
  background: rgba(255,255,255,.55); -webkit-backdrop-filter: blur(24px); backdrop-filter: blur(24px);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.95), 0 8px 24px -12px rgba(40,60,140,.25); }
[data-testid="stButtonGroup"] button{ flex:1 1 0; min-height:52px; border-radius:999px !important; border:none !important;
  background: transparent !important; box-shadow:none !important; }
[data-testid="stButtonGroup"] button p{ font-size:1.05rem !important; font-weight:700 !important; color:var(--sub) !important; }
[data-testid="stButtonGroup"] button[kind$="Active"], [data-testid="stButtonGroup"] button[aria-checked="true"]{
  background:#fff !important; box-shadow: 0 6px 16px -4px rgba(10,60,160,.25) !important; }
[data-testid="stButtonGroup"] button[kind$="Active"] p, [data-testid="stButtonGroup"] button[aria-checked="true"] p{ color:var(--blue) !important; }
[data-testid="stCameraInput"]{ border-radius: var(--radius); overflow:hidden; background: var(--glass);
  box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,.95); padding:.6rem; }
[data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img{ border-radius:22px; }
[data-testid="stCameraInputButton"]{ width:100%; min-height:56px; border-radius:999px !important; border:none !important; font-size:0 !important;
  background: linear-gradient(180deg,#4AA6FF 0%,#0A84FF 55%,#0071E3 100%) !important; color:#fff !important; margin-top:.6rem;
  box-shadow: 0 12px 26px -8px rgba(10,132,255,.65); }
[data-testid="stCameraInputButton"]::after{ content:"📸  Ambil Foto"; font-size:1.15rem; font-weight:700; color:#fff; }
[data-testid="stCameraInput"]:has(img) [data-testid="stCameraInputButton"]::after{ content:"🔄  Foto Ulang"; }
[data-testid="stCameraInputWebcamStyledBox"]{ position:relative; }
[data-testid="stCameraInputWebcamStyledBox"]::after{
  content:""; position:absolute; top:50%; left:50%; height:90%; aspect-ratio:1/1; transform:translate(-50%,-50%);
  border:3px dashed rgba(255,255,255,.9); border-radius:18px; box-shadow:0 0 0 9999px rgba(0,0,0,.35); pointer-events:none; }
[data-testid="stCameraInputWebcamStyledBox"]::before{
  content:"Posisikan foto rontgen di dalam kotak"; position:absolute; top:4%; left:50%; transform:translateX(-50%); z-index:2;
  color:#fff; font-weight:700; font-size:.95rem; text-shadow:0 1px 3px rgba(0,0,0,.6); white-space:nowrap; pointer-events:none; }
[data-testid="stCameraInputSwitchButton"] button{ width:48px; height:48px; border-radius:50% !important;
  background: rgba(0,0,0,.45) !important; -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px); }
[data-testid="stCameraInputSwitchButton"] svg{ width:26px; height:26px; }

/* ---------- Ketentuan penggunaan ---------- */
.terms{ display:flex; flex-direction:column; gap:10px; }
.term{ display:flex; gap:14px; align-items:flex-start; padding:1rem 1.1rem; border-radius:20px;
  background: rgba(255,255,255,.72); box-shadow: inset 0 1px 0 #fff; }
.term .ti{ flex:0 0 44px; height:44px; border-radius:14px; display:flex; align-items:center; justify-content:center;
  font-size:1.3rem; background: linear-gradient(150deg, rgba(106,209,255,.35), rgba(94,92,230,.25)); }
.term .tt{ font-weight:700; font-size:1.08rem; margin-bottom:.15rem; }
.term .td{ font-size:1rem; color:var(--sub); line-height:1.5; }
[data-testid="stCheckbox"]{ background: var(--glass); border-radius:20px; padding:.9rem 1rem; margin:.2rem 0 .6rem 0;
  box-shadow: var(--shadow), inset 0 1px 0 #fff; }
[data-testid="stCheckbox"] label p{ font-size:1.05rem !important; font-weight:600; }
[data-testid="stCheckbox"] label > span:first-child, [data-testid="stCheckbox"] [data-baseweb="checkbox"] > span{ transform: scale(1.25); }
.stButton>button:disabled{ opacity:.45; }

/* ---------- Jendela pop-up (dialog) ---------- */
[role="dialog"]{
  border-radius: 30px !important; border:none !important;
  background: rgba(255,255,255,.80) !important;
  -webkit-backdrop-filter: blur(34px) saturate(190%); backdrop-filter: blur(34px) saturate(190%);
  box-shadow: 0 40px 90px -20px rgba(20,30,80,.45), inset 0 1px 0 rgba(255,255,255,.95) !important;
  animation: pop .38s cubic-bezier(.2,.9,.25,1.15) both;
}
@keyframes pop{ from{ opacity:0; transform: translateY(18px) scale(.94); } to{ opacity:1; transform:none; } }
[role="dialog"] h2, [role="dialog"] [data-testid="stDialogTitle"] *{ font-size:1.35rem !important; font-weight:800 !important; letter-spacing:-.015em; }
div[data-baseweb="modal"] > div:first-child, [data-testid="stDialog"] > div:first-child{ -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px); }
[role="dialog"] .result{ margin-bottom:.8rem; }
[role="dialog"] .glass{ background: rgba(255,255,255,.6); margin-bottom:.8rem; }
[role="dialog"] [data-testid="stImage"] img{ max-height:300px; object-fit:contain; }
[role="dialog"] .stButton>button p{ font-size:1.1rem !important; font-weight:700 !important; }
.stButton>button p{ font-size:1.08rem !important; font-weight:700 !important; }

/* Kartu kecil "foto siap" di halaman */
.mini{ display:flex; align-items:center; gap:14px; }
.mini .th{ width:64px; height:64px; flex:0 0 64px; border-radius:16px; background:#000 center/cover no-repeat;
  box-shadow: 0 8px 18px -8px rgba(0,0,40,.5); }
.mini .nm{ font-weight:700; font-size:1.05rem; word-break:break-all; line-height:1.3; }
.mini .meta{ color:var(--sub); font-size:.95rem; }

/* ===================== Smartphone ===================== */
@media (max-width: 640px){
  html{ font-size:17px; }
  .block-container{ padding: .8rem .8rem 7.5rem .8rem; }
  .hero{ padding:.4rem 0 1rem 0; }
  .hero h1{ font-size:2.15rem; }
  .app-icon{ width:74px; height:74px; font-size:38px; border-radius:20px; }

  /* Tab bar melayang di bawah layar, seperti aplikasi iPhone */
  .stTabs [role="tablist"]{
    position: fixed; top:auto; bottom: 14px; left: 12px; right: 12px; margin:0;
    padding:6px; border-radius:30px; overflow:visible;
    background: rgba(255,255,255,.68);
    box-shadow: 0 18px 40px -12px rgba(20,30,80,.35), inset 0 1px 0 rgba(255,255,255,.95);
  }
  .stTabs [role="tab"]{ flex-direction:column; gap:3px; min-height:62px; padding:0 2px !important; border-radius:24px; }
  .stTabs [role="tab"]::before{ font-size:1.35rem; }
  .stTabs [role="tab"] p{ font-size:.8rem !important; }

  .glass{ padding:1.15rem; border-radius:24px; }
  .result{ padding:1.25rem; border-radius:28px; }
  .result .wrap{ flex-direction:column; align-items:flex-start; gap:1rem; }
  .result .kelas{ font-size:1.8rem; }
  .ring, .ring-box{ width:116px; height:116px; flex-basis:116px; }
  .tiles, .tiles.two{ grid-template-columns: 1fr; gap:10px; }
  [data-testid="stImage"] img{ max-height:360px; object-fit:contain; }
  [role="dialog"] [data-testid="stImage"] img{ max-height:220px; }
  .tile{ display:flex; gap:14px; align-items:center; }
  .tile .ic{ margin:0; flex:0 0 52px; }
  .stats{ gap:8px; } .stat{ padding:.75rem .65rem; } .stat .v{ font-size:1.3rem; } .stat .k{ font-size:.85rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# =========================================================
# FUNGSI MODEL
# =========================================================
@st.cache_resource(show_spinner="Memuat model…")
def load_model(path: str):
    # Pruning di penelitian ini memakai mask sendiri (bukan tensorflow-model-optimization),
    # jadi model cukup dimuat langsung dengan Keras.
    import tensorflow as tf

    model = tf.keras.models.load_model(path, compile=False)
    model.predict(np.zeros((1,) + tuple(model.input_shape[1:]), dtype=np.float32), verbose=0)  # pemanasan
    return model


def info_model(model):
    total = model.count_params()
    nol, semua = 0, 0
    for w in model.get_weights():
        if w.ndim > 1:
            nol += int(np.sum(w == 0))
            semua += w.size
    return total, (nol / semua if semua else None)


def preprocess(img: Image.Image, model) -> np.ndarray:
    """Sama dengan notebook penelitian (load_image): grayscale, tf.image.resize bilinear 224x224, dibagi 255."""
    import tensorflow as tf

    channels = model.input_shape[-1]
    img = ImageOps.exif_transpose(img)
    arr = np.asarray(img.convert("L") if channels == 1 else img.convert("RGB"), dtype=np.uint8)
    if channels == 1:
        arr = arr[..., np.newaxis]
    arr = tf.image.resize(arr, [IMG_SIZE, IMG_SIZE]).numpy().astype(np.float32)
    if NORMALIZE:
        arr = arr / 255.0
    return arr[np.newaxis, ...]


def predict(model, img: Image.Image):
    x = preprocess(img, model)
    t0 = time.perf_counter()
    prob = model.predict(x, verbose=0)[0]
    latensi = (time.perf_counter() - t0) * 1000
    if prob.min() < 0 or abs(prob.sum() - 1) > 1e-3:  # output masih logit
        e = np.exp(prob - prob.max())
        prob = e / e.sum()
    return prob, latensi


def pct(x, d=1):
    return f"{x*100:.{d}f}".replace(".", ",")


def fmt_angka(n):
    return f"{n:,}".replace(",", ".")


def html(s):
    # baris diratakan agar Markdown tidak membaca HTML sebagai blok kode
    st.markdown("\n".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def note(teks, jenis="warn"):
    ikon = "!" if jenis == "warn" else "i"
    kelas = "note" if jenis == "warn" else "note info"
    html(f'<div class="{kelas}"><div class="ic"><b>{ikon}</b></div><div>{teks}</div></div>')


def step_head(no, judul):
    html(f'<div class="step-head"><div class="num">{no}</div><div class="t">{judul}</div></div>')


# =========================================================
# KETENTUAN PENGGUNAAN — wajib disetujui sebelum mengakses aplikasi
# =========================================================
KETENTUAN = [
    ("🔬", "Prototipe penelitian",
     "PneumoLite adalah luaran Penelitian Dosen Pemula (PDP) BIMA 2026 pada tingkat kesiapterapan teknologi (TKT) 3 (pembuktian konsep). Aplikasi ini <b>bukan alat kesehatan "
     "dan bukan alat diagnosis</b>. Hasilnya tidak boleh dijadikan dasar keputusan medis."),
    ("📊", "Keterbatasan akurasi",
     "Akurasi model pada data uji sekitar 73–76%, dan pneumonia virus merupakan kategori yang paling sering keliru. "
     "Model dilatih dengan foto rontgen anak usia 1–5 tahun dari satu rumah sakit dan belum divalidasi pada data "
     "lain, termasuk pasien dewasa."),
    ("🔒", "Privasi data",
     "Foto diproses sementara di memori server dan <b>tidak disimpan</b>. Riwayat pemeriksaan hanya tersedia selama "
     "sesi browser. <b>Jangan mengunggah foto yang memuat identitas pasien</b> (nama, nomor rekam medis, atau tanggal lahir)."),
    ("⚖️", "Tanggung jawab",
     "Pengguna bertanggung jawab atas penggunaan hasil aplikasi. Tim peneliti tidak bertanggung jawab atas keputusan "
     "yang diambil berdasarkan hasil pemeriksaan. Untuk kepastian, konsultasikan kepada dokter."),
    ("©️", "Hak cipta",
     "Aplikasi dan model merupakan karya tim peneliti Universitas Mikroskil. Cantumkan sumber apabila aplikasi atau "
     "hasilnya digunakan dalam publikasi."),
]


def html_ketentuan():
    item = "".join(
        f'<div class="term"><div class="ti">{ikon}</div><div><div class="tt">{judul}</div><div class="td">{isi}</div></div></div>'
        for ikon, judul, isi in KETENTUAN)
    return f'<div class="terms">{item}</div>'


if not st.session_state.get("setuju", False):
    html("""
    <div class="hero">
      <div class="app-icon">🫁</div>
      <h1>PneumoLite</h1>
      <div class="sub">Klasifikasi pneumonia dari foto rontgen dada secara cepat dan mudah.</div>
    </div>
    """)
    html(f"""
    <div class="glass">
      <div class="section-title">Ketentuan Penggunaan</div>
      <p class="muted" style="margin:0 0 1rem 0">Mohon baca ketentuan berikut sebelum menggunakan aplikasi.</p>
      {html_ketentuan()}
    </div>
    """)
    centang = st.checkbox("Saya telah membaca, memahami, dan menyetujui ketentuan penggunaan di atas.", key="centang_setuju")
    if st.button("Setuju dan Masuk", type="primary", use_container_width=True, disabled=not centang):
        st.session_state.setuju = True
        st.rerun()
    html('<div class="footer">PneumoLite · Universitas Mikroskil · 2026</div>')
    st.stop()


# =========================================================
# MEMUAT MODEL
# =========================================================
if "model_upload" not in st.session_state:
    st.session_state.model_upload = None
if "riwayat" not in st.session_state:
    st.session_state.riwayat = []

model_path = st.session_state.model_upload or (DEFAULT_MODEL_PATH if os.path.exists(DEFAULT_MODEL_PATH) else None)


def versi(nama_modul):
    try:
        return getattr(sys.modules[nama_modul], "__version__", "")
    except KeyError:
        return ""


def layar_persiapan(path):
    """Tampil hanya saat server baru menyala: memuat library satu per satu dengan bar kemajuan.
    Menjelaskan bahwa yang lama adalah library TensorFlow, bukan file model."""
    ukuran_model = os.path.getsize(path) / (1024 * 1024)
    langkah = [
        {"nm": "NumPy", "ds": "Komputasi numerik", "modul": "numpy"},
        {"nm": "Pillow", "ds": "Pembacaan dan penyesuaian ukuran foto", "modul": "PIL"},
        {"nm": "pandas", "ds": "Pengelolaan tabel riwayat", "modul": "pandas"},
        {"nm": "TensorFlow", "ds": "Kerangka kerja kecerdasan buatan (± 500 MB); tahap terlama", "modul": "tensorflow"},
        {"nm": "Keras", "ds": "Pembacaan arsitektur jaringan saraf konvolusional (CNN)", "modul": "keras"},
        {"nm": f"Model {os.path.basename(path)}", "ds": f"Model hasil penelitian ({ukuran_model:.1f} MB)".replace(".", ","), "modul": None},
        {"nm": "Pemanasan model", "ds": "Inferensi uji agar pemeriksaan pertama berjalan cepat", "modul": None},
    ]
    for l in langkah:
        l["status"], l["info"] = "wait", ""
    kotak = st.empty()
    mulai = time.time()

    def gambar(frac, judul, sub, selesai=False):
        baris = ""
        for l in langkah:
            ikon = "✓" if l["status"] == "done" else ""
            baris += (f'<div class="lib {l["status"]}"><div class="st">{ikon}</div><div><div class="nm">{l["nm"]}</div>'
                      f'<div class="ds">{l["ds"]}</div></div><div class="inf">{l["info"]}</div></div>')
        spin = '<div class="spin ok">✓</div>' if selesai else '<div class="spin"></div>'
        kotak.markdown(
            f'<div class="glass boot"><div class="head">{spin}<div><div class="ttl">{judul}</div>'
            f'<div class="stl">{sub}</div></div></div>'
            f'<div class="bar"><div style="width:{frac*100:.0f}%"></div></div>'
            f'<div class="pct"><span>{frac*100:.0f}%</span><span>{time.time()-mulai:.0f} detik</span></div>'
            f'<div class="list">{baris}</div></div>', unsafe_allow_html=True)

    judul = "Menyiapkan Aplikasi"
    sub = ("Server sedang memuat pustaka pendukung ke memori. Proses ini <b>hanya terjadi sekali</b> saat aplikasi "
           "pertama kali dijalankan; pemeriksaan selanjutnya akan jauh lebih cepat. Waktu terlama digunakan untuk "
           "memuat TensorFlow, bukan model penelitian (± 1 MB). Tidak ada data yang diunduh ke perangkat Anda.")
    bobot = [0.03, 0.03, 0.04, 0.62, 0.10, 0.12, 0.06]   # perkiraan porsi waktu tiap langkah
    awal = 0.0
    for i, l in enumerate(langkah):
        l["status"] = "run"
        t0 = time.time()
        if l["modul"] == "tensorflow":
            hasil = {}

            def kerja():
                try:
                    importlib.import_module("tensorflow")
                except Exception as e:  # noqa: BLE001
                    hasil["err"] = e

            th = threading.Thread(target=kerja, daemon=True)
            th.start()
            while th.is_alive():
                el = time.time() - t0
                l["info"] = f"{el:.0f} dtk…"
                gambar(awal + bobot[i] * (1 - math.exp(-el / 10)), judul, sub)
                time.sleep(0.25)
            if "err" in hasil:
                raise hasil["err"]
        elif l["modul"]:
            gambar(awal, judul, sub)
            importlib.import_module(l["modul"])
        elif l["nm"].startswith("Model"):
            gambar(awal, judul, sub)
            load_model(path)          # membuka file .keras (sudah termasuk pemanasan, lalu disimpan di memori)
        else:
            gambar(awal, judul, sub)  # pemanasan sudah dilakukan di load_model
        awal += bobot[i]
        l["status"] = "done"
        v = versi(l["modul"]) if l["modul"] else ""
        l["info"] = (f"v{v} · " if v else "") + f"{time.time()-t0:.1f} dtk".replace(".", ",")
        gambar(awal, judul, sub)
    gambar(1.0, "Aplikasi Siap Digunakan",
           f"Seluruh pustaka dan model berhasil dimuat dalam {time.time()-mulai:.0f} detik. "
           "Pemeriksaan berikutnya tidak memerlukan proses ini lagi.", selesai=True)
    time.sleep(1.6)
    kotak.empty()


model, model_err, total_param, sparsity = None, None, None, None
if model_path:
    try:
        if "tensorflow" not in sys.modules:
            layar_persiapan(model_path)
        model = load_model(model_path)
        total_param, sparsity = info_model(model)
    except Exception as e:
        model_err = str(e)

# =========================================================
# TAMPILAN HASIL, JENDELA POP-UP, DAN PROSES LATAR BELAKANG
# =========================================================
import base64
import io


@st.cache_resource
def muat_ood(path, _model):
    """Lapis 2: jarak Mahalanobis pada fitur lapisan tersembunyi model terhadap fitur data latih."""
    if not os.path.exists(path):
        return None
    import keras

    d = np.load(path)
    nama_lapis = str(d["layer"])
    feat = keras.Model(_model.inputs, _model.get_layer(nama_lapis).output)
    return {"feat": feat, "mean": d["mean"], "inv_cov": d["inv_cov"], "ambang": float(d["ambang"])}


BATAS_WARNA = 12.0      # indeks warna (Hasler & Süsstrunk); foto rontgen hitam-putih ~0
FAKTOR_KAMERA = 1.6     # foto kamera: batas jarak pola dilonggarkan, tetapi hasil diberi peringatan
BATAS_WARNA_KAMERA = 40.0   # foto kamera: hanya foto yang sangat berwarna (orang, benda) yang ditolak


def cek_warna(img: Image.Image):
    """Lapis 1: foto rontgen hampir tanpa warna, kontras wajar, dan proporsinya wajar."""
    kecil = img.convert("RGB").copy()
    kecil.thumbnail((256, 256))
    rgb = np.asarray(kecil, dtype=np.float32)
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    warna = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    kontras = float(np.asarray(kecil.convert("L"), dtype=np.float32).std())
    rasio = img.width / img.height
    info = {"Indeks warna": f"{warna:.1f} (batas {BATAS_WARNA:.0f})", "Kontras": f"{kontras:.1f} (minimum 18)",
            "Rasio lebar/tinggi": f"{rasio:.2f} (0,5–2,0)".replace(".", ",", 1)}
    if warna > BATAS_WARNA:
        return False, "Foto berwarna. Foto rontgen dada umumnya hitam-putih.", info
    if kontras < 18:
        return False, "Kontras foto terlalu rendah atau foto hampir polos.", info
    if rasio < 0.5 or rasio > 2.0:
        return False, "Perbandingan ukuran foto tidak sesuai dengan foto rontgen dada.", info
    return True, "", info


def siapkan_foto_kamera(img: Image.Image) -> Image.Image:
    """Foto kamera: ambil area di dalam kotak panduan (persegi di tengah) dan buang warna bawaan layar/lampu."""
    w, h = img.size
    sisi = int(min(w, h) * 0.9)
    kiri, atas = (w - sisi) // 2, (h - sisi) // 2
    potong = img.crop((kiri, atas, kiri + sisi, atas + sisi))
    return potong.convert("L").convert("RGB")       # tanpa autocontrast: model dilatih tanpa peregangan kontras


def cek_rontgen(img, kamera=False, img_asli=None):
    ok, alasan, info = cek_warna(img_asli if (kamera and img_asli is not None) else img)
    if kamera:
        # Warna bawaan kamera wajar; tolak hanya bila foto benar-benar berwarna (orang, benda).
        nilai = float(info["Indeks warna"].split()[0])
        info["Indeks warna"] = f"{nilai:.1f} (batas kamera {BATAS_WARNA_KAMERA:.0f})"
        if nilai > BATAS_WARNA_KAMERA:
            return False, "Foto berwarna. Arahkan kamera hanya ke foto rontgen.", info
        ok, alasan, info2 = cek_warna(img)          # periksa kontras dan rasio pada versi hitam-putih
        info.update({k: v for k, v in info2.items() if k != "Indeks warna"})
        info["Sumber"] = "kamera (area kotak panduan, dikonversi ke hitam-putih)"
    ood = muat_ood(OOD_PATH, model)
    info["Penyaring pola (lapis 2)"] = "aktif" if ood is not None else "tidak aktif (ood_stats.npz tidak ditemukan)"
    if not ok:
        return False, alasan, info
    if ood is not None:
        with kunci_model():
            f = ood["feat"].predict(preprocess(img, model), verbose=0).reshape(1, -1)[0]
        selisih = f - ood["mean"]
        jarak = float(np.sqrt(max(selisih @ ood["inv_cov"] @ selisih, 0.0)))
        batas = ood["ambang"] * (FAKTOR_KAMERA if kamera else 1.0)
        info["Jarak pola"] = f"{jarak:.2f} (batas {batas:.2f})"
        if jarak > batas:
            pesan = ("Pola foto berbeda jauh dari foto rontgen dada yang dipelajari model. "
                     + ("Pastikan foto rontgen memenuhi kotak panduan, lurus, dan tidak silau." if kamera else ""))
            return False, pesan.strip(), info
        if kamera and jarak > ood["ambang"]:
            info["Catatan"] = "foto kamera sedikit berbeda dari rontgen asli; hasil kurang andal"
    return True, "", info


def tampil_detail(info):
    if not info:
        return
    with st.expander("🔍  Detail pemeriksaan kelayakan foto"):
        baris = "".join(f'<div class="item"><span>{k}</span><span class="r">{v}</span></div>' for k, v in info.items())
        html(f'<div class="list">{baris}</div>')


@st.cache_resource
def kunci_model():
    """Kunci agar model tidak dipakai dua proses pada saat yang sama."""
    return threading.Lock()


def prediksi_aman(img):
    with kunci_model():
        return predict(model, img)


def thumb_b64(img: Image.Image, size=160) -> str:
    t = img.copy()
    t.thumbnail((size, size))
    buf = io.BytesIO()
    t.convert("RGB").save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def baris_tolak(nama, alasan):
    return {"Nama foto": nama, "Hasil": "Bukan foto rontgen dada", "Keyakinan (%)": None,
            **{f"{n} (%)": None for n in CLASS_NAMES}, "Waktu (detik)": None, "Keterangan": alasan}


def baris_hasil(nama, prob, latensi):
    idx = int(np.argmax(prob))
    return {
        "Nama foto": nama,
        "Hasil": CLASS_NAMES[idx],
        "Keyakinan (%)": round(float(prob[idx]) * 100, 1),
        **{f"{n} (%)": round(float(p) * 100, 1) for n, p in zip(CLASS_NAMES, prob)},
        "Waktu (detik)": round(latensi / 1000, 2),
    }


def tampil_hasil(prob, latensi, info=None):
    prob = np.asarray(prob)
    idx = int(np.argmax(prob))
    kelas = CLASS_NAMES[idx]
    info = KELAS_INFO.get(kelas, {"warna": "#0A84FF", "grad": "linear-gradient(135deg,#6AD1FF,#0A84FF)", "teks": ""})
    p_ring = round(float(prob[idx]) * 100, 1)
    html(f"""
    <div class="result" style="background:{info['grad']}">
      <div class="wrap">
        <div class="ring-box">
          <div class="ring" style="--target:{p_ring}"></div>
          <div class="val"><b>{pct(prob[idx], 0)}%</b><span>keyakinan model</span></div>
        </div>
        <div>
          <div class="lbl">Perkiraan model</div>
          <div class="kelas">{kelas}</div>
          <div class="desc">{info['teks']}</div>
        </div>
      </div>
    </div>
    """)
    bars = ""
    for i, (nama, p) in enumerate(sorted(zip(CLASS_NAMES, prob), key=lambda t: -t[1])):
        info_n = KELAS_INFO.get(nama, {})
        w = info_n.get("warna", "#0A84FF")
        g = info_n.get("grad", w)
        bars += f"""
        <div class="prob">
          <div class="top"><span class="n"><i style="background:{w}"></i>{nama}</span><span class="v">{pct(p)}%</span></div>
          <div class="track"><div class="fill" style="width:{max(p*100, 1.5):.2f}%;background:{g};animation-delay:{.15*i:.2f}s"></div></div>
        </div>"""
    detik = "kurang dari 1 detik" if latensi < 1000 else f"{latensi/1000:.1f} detik".replace(".", ",")
    html(f'<div class="glass"><div class="section-title">Tingkat Kemungkinan per Kategori</div>{bars}'
         f'<p class="muted" style="margin:.3rem 0 0 0">⏱️ Waktu pemeriksaan: {detik}</p></div>')
    if info and info.get("Catatan"):
        note("<b>Foto dari kamera.</b> Pola foto sedikit berbeda dari foto rontgen asli, sehingga hasil ini "
             "<b>kurang andal</b>. Untuk hasil terbaik, gunakan file rontgen asli.")
    if kelas == "Pneumonia Virus" or prob[idx] < 0.6:
        note("<b>Hasil kurang meyakinkan.</b> Model paling sering keliru pada kategori pneumonia virus. "
             "Disarankan untuk mengonfirmasi hasil kepada dokter.")
    note("Hasil ini bukan diagnosis medis. Angka keyakinan adalah perkiraan model dan dapat keliru, terutama pada foto di luar jenis data latih "
         "(misalnya rontgen dewasa, foto layar, atau kualitas rendah). Konfirmasikan kepada dokter.", "info")


def tampil_tolak(alasan):
    html(f"""
    <div class="result" style="background:linear-gradient(135deg,#8E8E93 0%,#636366 60%,#48484A 100%)">
      <div class="wrap">
        <div class="ring-box"><div class="val"><b style="font-size:3rem">✕</b></div></div>
        <div>
          <div class="lbl">Foto tidak dapat diperiksa</div>
          <div class="kelas">Bukan Foto Rontgen Dada</div>
          <div class="desc">{alasan}</div>
        </div>
      </div>
    </div>
    """)
    note("Silakan unggah foto rontgen dada tampak depan (hitam-putih) yang memperlihatkan seluruh area paru.", "info")


def jalankan_periksa(kunci, nama, img, kamera=False, img_asli=None):
    ok, alasan, info = cek_rontgen(img, kamera, img_asli)
    if not ok:
        st.session_state.hasil[kunci] = {"tolak": alasan, "info": info}
        st.session_state.riwayat.append({"Tanggal & jam": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                                         **baris_tolak(nama, alasan)})
        return
    with st.spinner("Sedang memeriksa foto…"):
        prob, latensi = prediksi_aman(img)
    st.session_state.hasil[kunci] = {"prob": [float(p) for p in prob], "latensi": latensi, "info": info}
    st.session_state.riwayat.append({"Tanggal & jam": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                                     **baris_hasil(nama, prob, latensi)})


@st.dialog("🩺 Pemeriksaan Foto Rontgen", width="medium", on_dismiss="rerun")
def jendela_periksa(kunci, nama, ukuran, img, pratinjau, kamera=False, img_asli=None):
    hasil = st.session_state.hasil.get(kunci)
    if hasil is None:
        kiri, kanan = st.columns([1, 1.2], gap="medium")
        with kiri:
            st.image(pratinjau, use_container_width=True)
        with kanan:
            html(f"""
            <div class="glass ready">
              <div class="section-title" style="margin-bottom:.5rem">Foto Siap Diperiksa</div>
              <div class="nm">{nama}</div>
              <div class="meta">{img.width} × {img.height} piksel · {ukuran}</div>
            </div>
            """)
            if st.button("🩺  Periksa Sekarang", type="primary", use_container_width=True, key="dlg_periksa"):
                jalankan_periksa(kunci, nama, img, kamera, img_asli)
                st.rerun(scope="fragment")
            if st.button("Batal", use_container_width=True, key="dlg_batal"):
                st.rerun()
    else:
        if "tolak" in hasil:
            tampil_tolak(hasil["tolak"])
        else:
            tampil_hasil(hasil["prob"], hasil["latensi"], hasil.get("info"))
        tampil_detail(hasil.get("info"))
        if st.button("✓  Selesai", type="primary", use_container_width=True, key="dlg_selesai"):
            st.rerun()


def kerja_latar(job, daftar):
    """Memeriksa banyak foto di latar belakang. Tetap berjalan walaupun pengguna membuka tab lain."""
    mulai = time.time()
    for nama, data in daftar:
        if job["batal"]:
            break
        try:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
            ok, alasan, _ = cek_rontgen(img)
            if ok:
                prob, latensi = prediksi_aman(img)
                job["hasil"].append(baris_hasil(nama, prob, latensi))
            else:
                job["hasil"].append(baris_tolak(nama, alasan))
        except Exception as e:  # noqa: BLE001
            job["gagal"].append(f"{nama}: {e}")
        job["selesai_n"] += 1
    job["durasi"] = time.time() - mulai
    job["selesai"] = True


@st.fragment(run_every=1.0)
def pantau_proses():
    job = st.session_state.get("job")
    if job is None:
        return
    if job["selesai"]:
        st.rerun()
    n, total = job["selesai_n"], job["total"]
    html(f"""
    <div class="glass boot" style="max-width:none;margin:0 0 1.1rem 0">
      <div class="head"><div class="spin"></div><div>
        <div class="ttl">Memeriksa foto {min(n + 1, total)} dari {total}</div>
        <div class="stl">Proses berjalan di latar belakang. Anda dapat membuka tab lain tanpa menghentikan proses.</div>
      </div></div>
      <div class="bar"><div style="width:{n / total * 100:.0f}%"></div></div>
      <div class="pct"><span>{n / total * 100:.0f}%</span><span>{n} selesai</span></div>
    </div>
    """)
    if st.button("⏹  Hentikan Proses", use_container_width=True, key="stop_job"):
        job["batal"] = True


def hapus_semua_foto():
    st.session_state.ver += 1
    st.session_state.hasil = {}
    st.session_state.dialog_untuk = None
    job = st.session_state.get("job")
    if job is not None:
        job["batal"] = True
    st.session_state.job = None


# =========================================================
# HERO
# =========================================================
if model is not None:
    status = '<span class="dot" style="background:#30D158"></span>Siap digunakan'
elif model_err:
    status = '<span class="dot" style="background:#FF375F;box-shadow:0 0 0 4px rgba(255,55,95,.18)"></span>Model gagal dimuat'
else:
    status = '<span class="dot" style="background:#FF9F0A;box-shadow:0 0 0 4px rgba(255,159,10,.18)"></span>Belum siap digunakan'

html(f"""
<div class="hero">
  <div class="app-icon">🫁</div>
  <h1>PneumoLite</h1>
  <div class="sub">Klasifikasi pneumonia dari foto rontgen dada secara cepat dan mudah.</div>
  <span class="pill">{status}</span>
</div>
""")

for k, v in {"hasil": {}, "ver": 0, "dialog_untuk": None, "job": None}.items():
    st.session_state.setdefault(k, v)
ver = st.session_state.ver

tab1, tab2, tab3, tab4 = st.tabs(["Periksa", "Banyak Foto", "Penelitian", "Tentang"])

# =========================================================
# TAB 1 — PERIKSA SATU FOTO
# =========================================================
with tab1:
    note("<b>Prototipe penelitian (TKT 3).</b> PneumoLite dilatih pada foto rontgen dada anak (usia 1–5 tahun) dan dibuat untuk "
         "demonstrasi penelitian. Hasilnya bukan diagnosis medis dan tidak menggantikan pemeriksaan oleh dokter.", "info")
    step_head(1, "Pilih Foto Rontgen Dada")
    sumber = st.segmented_control("Sumber foto", ["📁  Galeri", "📷  Kamera"], default="📁  Galeri",
                                  key="sumber", label_visibility="collapsed")
    if sumber == "📷  Kamera":
        note("<b>Tips:</b> posisikan foto rontgen <b>memenuhi kotak panduan</b>, lurus, cahaya cukup, dan tanpa pantulan. "
             "Foto dari kamera otomatis diubah ke hitam-putih. Hasilnya dapat kurang akurat dibandingkan file rontgen asli.",
             "info")
        _kw = {"resolution": "1080p"} if "resolution" in inspect.signature(st.camera_input).parameters else {}
        berkas = st.camera_input("Ambil foto rontgen", key=f"kamera_{ver}", label_visibility="collapsed", **_kw)
        nama_foto = f"Foto kamera {datetime.now().strftime('%H.%M')}" if berkas is not None else ""
    else:
        berkas = st.file_uploader("Pilih foto rontgen dada", type=["jpg", "jpeg", "png"], key=f"single_{ver}",
                                  label_visibility="collapsed")
        nama_foto = berkas.name if berkas is not None else ""

    if berkas is None:
        html("""
        <div class="tiles" style="margin-top:1.1rem">
          <div class="tile"><div class="ic" style="background:linear-gradient(150deg,#D6EEFF,#B9D9FF)">📷</div>
            <div><div class="t">Pilih foto</div><div class="d">Pilih foto rontgen dada dari galeri atau kamera.</div></div></div>
          <div class="tile"><div class="ic" style="background:linear-gradient(150deg,#E8E2FF,#D3C9FF)">🩺</div>
            <div><div class="t">Mulai pemeriksaan</div><div class="d">Tekan tombol <b>Periksa Sekarang</b>.</div></div></div>
          <div class="tile"><div class="ic" style="background:linear-gradient(150deg,#D9F7E3,#BDEFD0)">✅</div>
            <div><div class="t">Lihat hasil</div><div class="d">Normal, Pneumonia Bakteri, atau Pneumonia Virus.</div></div></div>
        </div>
        """)
        note("Aplikasi ini merupakan luaran penelitian dan <b>tidak menggantikan diagnosis dokter</b>.")
    else:
        kunci = f"{sumber}-{berkas.name}-{berkas.size}"
        img = ImageOps.exif_transpose(Image.open(berkas))
        kamera = sumber == "📷  Kamera"
        img_asli = img
        if kamera:
            img = siapkan_foto_kamera(img)
        pratinjau = img.copy()
        pratinjau.thumbnail((720, 720))
        ukuran = f"{berkas.size/1024/1024:.1f} MB".replace(".", ",") if berkas.size > 1024 * 1024 \
            else f"{berkas.size/1024:.0f} KB"
        hasil = st.session_state.hasil.get(kunci)

        if hasil is None:
            if model is None:
                note("Model belum tersedia. Silakan hubungi pengelola aplikasi.", "info")
            else:
                if st.session_state.dialog_untuk != kunci:
                    st.session_state.dialog_untuk = kunci
                    jendela_periksa(kunci, nama_foto, ukuran, img, pratinjau, kamera, img_asli)
                html(f"""
                <div class="glass mini">
                  <div class="th" style="background-image:url(data:image/jpeg;base64,{thumb_b64(img)})"></div>
                  <div><div class="nm">{nama_foto}</div><div class="meta">Siap diperiksa · {ukuran}</div></div>
                </div>
                """)
                c1, c2 = st.columns([2, 1])
                if c1.button("🩺  Periksa Sekarang", type="primary", use_container_width=True, key="pg_periksa"):
                    jendela_periksa(kunci, nama_foto, ukuran, img, pratinjau, kamera, img_asli)
                c2.button("🗑️  Hapus Foto", use_container_width=True, key="hapus1a", on_click=hapus_semua_foto)
        else:
            step_head(2, "Hasil Pemeriksaan")
            kiri, kanan = st.columns([1, 1.25], gap="medium")
            with kiri:
                st.image(pratinjau, use_container_width=True)
            with kanan:
                if "tolak" in hasil:
                    tampil_tolak(hasil["tolak"])
                else:
                    tampil_hasil(hasil["prob"], hasil["latensi"], hasil.get("info"))
                tampil_detail(hasil.get("info"))
            st.button("🗑️  Hapus Foto dan Periksa Foto Lain", use_container_width=True, key="hapus1b",
                      on_click=hapus_semua_foto)

    if st.session_state.riwayat:
        with st.expander(f"📋  Riwayat Pemeriksaan ({len(st.session_state.riwayat)} foto)"):
            df = pd.DataFrame(st.session_state.riwayat)
            st.dataframe(df, use_container_width=True, hide_index=True)
            c1, c2 = st.columns(2)
            c1.download_button("💾  Unduh Riwayat (CSV)", df.to_csv(index=False).encode(), "riwayat_pemeriksaan.csv",
                               use_container_width=True)
            if c2.button("🗑️  Hapus Riwayat", use_container_width=True):
                st.session_state.riwayat = []
                st.rerun()

# =========================================================
# TAB 2 — BANYAK FOTO (diproses di latar belakang)
# =========================================================
with tab2:
    job = st.session_state.job
    berjalan = job is not None and not job["selesai"]

    step_head(1, "Pilih Beberapa Foto")
    berkas_list = st.file_uploader("Pilih beberapa foto rontgen", type=["jpg", "jpeg", "png"],
                                   accept_multiple_files=True, key=f"batch_{ver}", label_visibility="collapsed")

    if berjalan:
        pantau_proses()
    elif not berkas_list and job is None:
        note("Anda dapat memilih lebih dari satu foto sekaligus. Pemeriksaan berjalan di latar belakang, "
             "sehingga tab lain tetap dapat dibuka selama proses berlangsung.", "info")
    elif berkas_list and model is None:
        note("Model belum tersedia. Silakan hubungi pengelola aplikasi.", "info")
    elif berkas_list and job is None:
        c1, c2 = st.columns([2, 1])
        if c1.button(f"🩺  Periksa {len(berkas_list)} Foto", type="primary", use_container_width=True, key="mulai_job"):
            daftar = [(b.name, b.getvalue()) for b in berkas_list]
            job = {"total": len(daftar), "selesai_n": 0, "hasil": [], "gagal": [], "selesai": False,
                   "batal": False, "durasi": 0.0}
            st.session_state.job = job
            threading.Thread(target=kerja_latar, args=(job, daftar), daemon=True).start()
            st.rerun()
        c2.button("🗑️  Hapus Semua Foto", use_container_width=True, key="hapus2a", on_click=hapus_semua_foto)

    if job is not None and job["selesai"]:
        df = pd.DataFrame(job["hasil"])
        step_head(2, "Ringkasan Hasil")
        if df.empty:
            note("Tidak ada foto yang berhasil diperiksa.")
        else:
            hitung = df["Hasil"].value_counts()
            kartu = ""
            for nama in CLASS_NAMES + (["Bukan foto rontgen dada"] if (df["Hasil"] == "Bukan foto rontgen dada").any() else []):
                w = KELAS_INFO.get(nama, {}).get("warna", "#8E8E93")
                kartu += (f'<div class="stat"><div class="v" style="color:{w}">{int(hitung.get(nama, 0))}</div>'
                          f'<div class="k">{nama}</div></div>')
            status_job = "dihentikan" if job["batal"] else "selesai"
            html(f"""
            <div class="glass">
              <div class="stats">{kartu}</div>
              <p class="muted" style="margin:.9rem 0 0 0">Pemeriksaan {status_job}: {len(df)} dari {job['total']} foto
              dalam {job['durasi']:.0f} detik.</p>
            </div>
            """)
            st.dataframe(df, use_container_width=True, hide_index=True)
        if job["gagal"]:
            note("Foto yang gagal diperiksa: " + "; ".join(job["gagal"]))
        c1, c2 = st.columns(2)
        if not df.empty:
            c1.download_button("💾  Unduh Hasil (CSV)", df.to_csv(index=False).encode(), "hasil_pemeriksaan.csv",
                               use_container_width=True)
        c2.button("🗑️  Hapus Semua Foto dan Hasil", use_container_width=True, key="hapus2b",
                  on_click=hapus_semua_foto)

# =========================================================
# TAB 3 — PENELITIAN
# =========================================================
with tab3:
    if model is not None:
        sp = f"{pct(sparsity)}%" if sparsity is not None else "–"
        html(f"""
        <div class="glass">
          <div class="section-title">Model yang Digunakan</div>
          <p style="margin:0 0 1rem 0">Aplikasi menggunakan model CNN yang telah dikompresi: jumlah parameter
          81% lebih sedikit dan ukuran file bobot sekitar 39% lebih kecil dibandingkan sebelum kompresi.</p>
          <div class="stats">
            <div class="stat"><div class="v">{fmt_angka(total_param)}</div><div class="k">Jumlah parameter</div></div>
            <div class="stat"><div class="v">{sp}</div><div class="k">Bobot dipangkas</div></div>
            <div class="stat"><div class="v">{AKURASI_MODEL_DIPAKAI}</div><div class="k">Akurasi uji (seed 42)</div></div>
          </div>
          <p class="muted" style="margin:.9rem 0 0 0">Penyaring foto bukan rontgen: lapis 1 (warna) aktif ·
          lapis 2 (pola) {"aktif" if os.path.exists(OOD_PATH) else "tidak aktif — ood_stats.npz tidak ditemukan"}.</p>
        </div>
        """)
    elif model_err:
        note(f"Model gagal dimuat. Keterangan untuk pengelola: {model_err}")
    else:
        note(f"Model belum terpasang. Letakkan file <b>{DEFAULT_MODEL_PATH}</b> di folder aplikasi "
             f"atau unggah melalui Pengaturan Model.", "info")

    html("""
    <div class="glass">
      <div class="section-title">Tahapan Pengembangan Model</div>
      <div class="tiles two" style="margin:0">
        <div class="tile"><div class="ic" style="background:linear-gradient(150deg,#D6EEFF,#B9D9FF)">🧱</div>
          <div><div class="t">1 · CNN baseline</div><div class="d">Model acuan dengan konvolusi standar.</div></div></div>
        <div class="tile"><div class="ic" style="background:linear-gradient(150deg,#E8E2FF,#D3C9FF)">🪶</div>
          <div><div class="t">2 · DSC</div><div class="d">Konvolusi dipisah (depthwise separable); parameter berkurang 81%.</div></div></div>
        <div class="tile"><div class="ic" style="background:linear-gradient(150deg,#FFE9D6,#FFD3AE)">✂️</div>
          <div><div class="t">3 · Pruning</div><div class="d">Bobot bernilai kecil dinolkan, kemudian model dilatih ulang.</div></div></div>
        <div class="tile"><div class="ic" style="background:linear-gradient(150deg,#D9F7E3,#BDEFD0)">⚖️</div>
          <div><div class="t">4 · Pembanding</div><div class="d">ResNet50 dan MobileNetV2.</div></div></div>
      </div>
      <p class="muted" style="margin:1rem 0 0 0">Data: 5.824 citra rontgen dada anak (Kaggle), dibagi menjadi
      4.121 data latih, 893 data validasi, dan 810 data uji.</p>
    </div>
    """)

    rows = ""
    for nama, akur, ket, par, ukuran, dipakai in HASIL_EKSPERIMEN:
        badge = '<span class="badge">Digunakan</span>' if dipakai else ""
        detail = " · ".join(x for x in (par + " parameter", ("file " + ukuran) if ukuran != "–" else "–", ket) if x != "–")
        rows += (f'<div class="item{" hl" if dipakai else ""}"><span><b>{nama}</b>{badge}<br>'
                 f'<span class="muted" style="font-size:.92rem">{detail}</span></span>'
                 f'<span class="r"><b style="color:#111114;font-size:1.2rem">{akur}</b><br>'
                 f'<span style="font-size:.9rem">akurasi</span></span></div>')
    html(f"""
    <div class="glass">
      <div class="section-title">Hasil Pengujian (810 Citra Uji)</div>
      <div class="list">{rows}</div>
      <p class="muted" style="margin:1rem 0 0 0">Model yang digunakan sekitar 297 kali lebih kecil daripada ResNet50,
      dengan akurasi sedikit lebih rendah. Versi yang terpasang (seed 42) mencapai akurasi {AKURASI_MODEL_DIPAKAI}.
      Pneumonia virus merupakan kategori tersulit bagi seluruh model. Hasil berasal dari satu sumber data dan
      belum divalidasi untuk penggunaan klinis.</p>
    </div>
    """)

    with st.expander("⚙️  Pengaturan Model (khusus pengelola)"):
        up = st.file_uploader("File model (.keras / .h5)", type=["keras", "h5"], key="model_file")
        if up is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1])
            tmp.write(up.getbuffer())
            tmp.close()
            if st.session_state.model_upload != tmp.name:
                st.session_state.model_upload = tmp.name
                st.rerun()

# =========================================================
# TAB 4 — TENTANG
# =========================================================
with tab4:
    html("""
    <div class="glass">
      <div class="section-title">Tentang PneumoLite</div>
      <p style="margin:0">PneumoLite adalah aplikasi klasifikasi foto rontgen dada ke dalam tiga kategori:
      <b>normal</b>, <b>pneumonia bakteri</b>, dan <b>pneumonia virus</b>. Aplikasi menggunakan model CNN ringan
      hasil penelitian sehingga dapat diakses melalui ponsel maupun komputer.</p>
    </div>
    <div class="glass">
      <div class="section-title">Fitur</div>
      <div class="list">
        <div class="item"><span>🩺&nbsp; Pemeriksaan satu foto melalui galeri atau kamera</span></div>
        <div class="item"><span>🗂️&nbsp; Pemeriksaan banyak foto di latar belakang</span></div>
        <div class="item"><span>🛡️&nbsp; Penolakan otomatis foto yang bukan rontgen dada</span></div>
        <div class="item"><span>📋&nbsp; Riwayat pemeriksaan dan ekspor ke CSV</span></div>
        <div class="item"><span>🔬&nbsp; Ringkasan hasil penelitian</span></div>
      </div>
    </div>
    """)
    def daftar_tim(orang):
        return "".join(
            f'<div class="item"><span style="display:flex;align-items:center"><span class="av">{n[0]}</span>{n}</span>'
            f'<span class="r">{a}</span></div>' for n, a in orang)
    html(f"""
    <div class="glass">
      <div class="section-title">Tim Pelaksana</div>
      <div class="list">{daftar_tim(PENCIPTA)}</div>
      <div class="section-title" style="margin-top:1.2rem">Pendampingan Akademik</div>
      <div class="list">{daftar_tim(PENDAMPING)}</div>
      <p class="muted" style="margin:.9rem 0 0 0">Penelitian Dosen Pemula (PDP) — BIMA 2026</p>
    </div>
    """)
    with st.expander("📜  Ketentuan Penggunaan"):
        html(html_ketentuan())
    note("Aplikasi ini ditujukan untuk penelitian dan edukasi. Hasil pemeriksaan bukan diagnosis medis "
         "dan tidak menggantikan pemeriksaan dokter.")

html('<div class="footer">PneumoLite · Universitas Mikroskil · 2026</div>')
