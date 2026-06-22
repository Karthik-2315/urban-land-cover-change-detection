import streamlit as st
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torchvision.transforms as T
import io, os, sys


#  PATH SETUP
ROOT       = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
sys.path.insert(0, MODELS_DIR)
from siamese_aunet import SiameseAUNet


#  PAGE CONFIG
st.set_page_config(
    page_title="Urban Land Cover Change Detection",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


#  CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"] {
    background-color: #F1F5F9 !important;
    color: #0F172A !important;
    font-family: 'Inter', sans-serif !important;
}
*, p, span, div, label { font-family: 'Inter', sans-serif !important; }

/* main container */
.block-container { padding: 1.5rem 2.2rem 3rem 2.2rem !important; max-width: 1400px !important; }

/* hide streamlit chrome */
#MainMenu, footer { visibility: hidden; }

/* ── NAVBAR ── */
.navbar {
    background: linear-gradient(120deg,#1E3A8A 0%,#2563EB 55%,#3B82F6 100%);
    border-radius: 14px;
    padding: 1.4rem 2rem 1.3rem 2rem;
    margin: 0 0 2rem 0;
    display: flex; align-items: center; justify-content: space-between;
    box-shadow: 0 4px 24px rgba(37,99,235,.25);
}
.nav-title { color:#fff!important; font-size:1.35rem; font-weight:800;
             letter-spacing:-.02em; margin:0 0 5px 0; display:block; }
.nav-sub   { color:rgba(255,255,255,.72)!important; font-size:.76rem;
             font-family:'JetBrains Mono',monospace!important; margin:0; display:block; }
.nav-badges{ display:flex; gap:7px; flex-wrap:wrap; align-items:center; }
.nbadge    { background:rgba(255,255,255,.18); color:#fff!important;
             border:1px solid rgba(255,255,255,.28); border-radius:8px;
             font-size:.7rem; font-weight:600; padding:5px 12px; letter-spacing:.03em; }

/* ── SECTION HEADERS ── */
.sec { display:flex; align-items:center; gap:11px;
       margin:2.2rem 0 1.1rem; padding-bottom:.75rem;
       border-bottom:2px solid #E2E8F0; }
.sec-num { background:#2563EB; color:#fff!important; font-size:12px; font-weight:700;
           min-width:28px; height:28px; border-radius:8px;
           display:flex; align-items:center; justify-content:center;
           box-shadow:0 2px 8px rgba(37,99,235,.3); }
.sec-title { font-size:1.02rem!important; font-weight:700!important;
             color:#0F172A!important; letter-spacing:-.01em; }

/* ── CARDS ── */
.card {
    background:#fff; border:1px solid #E2E8F0;
    border-radius:14px; padding:1.3rem 1.4rem;
    box-shadow:0 2px 10px rgba(0,0,0,.05);
}
.card-title { font-size:.78rem; font-weight:700; letter-spacing:.07em;
              text-transform:uppercase; color:#64748B; margin-bottom:.7rem; }

/* ── METRIC CARDS ── */
div[data-testid="stMetric"] {
    background:#fff!important; border:1px solid #E2E8F0!important;
    border-radius:12px!important; padding:.95rem 1.1rem!important;
    box-shadow:0 1px 6px rgba(0,0,0,.05)!important;
}
div[data-testid="stMetric"] label {
    font-size:10px!important; font-weight:700!important;
    letter-spacing:.08em!important; text-transform:uppercase!important; color:#64748B!important;
}
div[data-testid="stMetricValue"]>div {
    font-size:1.5rem!important; font-weight:800!important;
    color:#0F172A!important; letter-spacing:-.025em!important;
}
div[data-testid="stMetricDelta"] { font-size:.72rem!important; font-weight:500!important; }

/* ── IMAGE PANEL ── */
.img-wrap {
    background:#fff; border:1px solid #E2E8F0;
    border-radius:12px; overflow:hidden;
    box-shadow:0 2px 8px rgba(0,0,0,.06);
}
.img-label {
    font-size:10px; font-weight:700; letter-spacing:.07em;
    text-transform:uppercase; color:#64748B;
    text-align:center; padding:.42rem 0 .38rem;
    background:#F8FAFC; border-top:1px solid #E2E8F0;
}

/* ── CONFUSION MATRIX ── */
.cm-table { width:100%; border-collapse:separate; border-spacing:5px; margin-top:.5rem; }
.cm-cell  { text-align:center; padding:.85rem .4rem; border-radius:9px; font-weight:700; }
.cm-val   { font-size:1.2rem; display:block; }
.cm-lbl   { font-size:10px; letter-spacing:.07em; text-transform:uppercase;
             margin-top:3px; display:block; opacity:.72; }
.cm-hdr   { font-size:11px; font-weight:600; color:#64748B; letter-spacing:.04em;
             text-align:center; padding:5px 2px; }

/* ── OVERALL METRICS TABLE ── */
.ov-table { width:100%; border-collapse:collapse; font-size:.88rem; }
.ov-table th { background:#F1F5F9; color:#475569; font-weight:700; font-size:.72rem;
               letter-spacing:.06em; text-transform:uppercase;
               padding:.6rem 1rem; border-bottom:2px solid #E2E8F0; text-align:left; }
.ov-table td { padding:.65rem 1rem; border-bottom:1px solid #F1F5F9; color:#0F172A; font-weight:500; }
.ov-table tr:last-child td { border-bottom:none; }
.ov-table tr:hover td { background:#F8FAFC; }
.ov-val   { font-weight:700; color:#2563EB; font-size:.95rem; }

/* ── UPLOADER ── */
div[data-testid="stFileUploader"] {
    background:#fff!important; border:2px dashed #CBD5E1!important;
    border-radius:12px!important; padding:.4rem 1rem!important;
    transition:border-color .2s!important;
}
div[data-testid="stFileUploader"]:hover { border-color:#2563EB!important; }
div[data-testid="stFileUploader"] * { color:#0F172A!important; }

/* ── BUTTONS ── */
div[data-testid="stButton"]>button {
    background:linear-gradient(135deg,#1E40AF,#2563EB)!important;
    color:#fff!important; border:none!important; border-radius:10px!important;
    font-weight:700!important; font-size:.92rem!important;
    padding:.68rem 2rem!important; width:100%!important;
    box-shadow:0 3px 14px rgba(37,99,235,.32)!important;
    letter-spacing:.01em!important; transition:filter .15s!important;
}
div[data-testid="stButton"]>button:hover { filter:brightness(1.08)!important; }
div[data-testid="stButton"]>button:disabled {
    background:#CBD5E1!important; box-shadow:none!important; color:#94A3B8!important;
}
div[data-testid="stDownloadButton"]>button {
    background:#fff!important; border:1.5px solid #E2E8F0!important;
    color:#0F172A!important; border-radius:10px!important;
    font-size:.82rem!important; font-weight:600!important;
    width:100%!important; padding:.55rem 1rem!important; transition:all .2s!important;
}
div[data-testid="stDownloadButton"]>button:hover {
    border-color:#2563EB!important; color:#2563EB!important; background:#EFF6FF!important;
}

/* ── SIDEBAR ── */
section[data-testid="stSidebar"] {
    background:#fff!important; border-right:1px solid #E2E8F0!important;
}
section[data-testid="stSidebar"] * { color:#0F172A!important; }
section[data-testid="stSidebar"] .block-container { padding:1.5rem 1.2rem!important; }

/* ── PILLS ── */
.pill-g { display:inline-flex; align-items:center; gap:5px;
          background:#ECFDF5; color:#065F46!important; font-size:12px; font-weight:600;
          padding:5px 13px; border-radius:99px; border:1px solid #A7F3D0; }
.pill-b { display:inline-flex; align-items:center; gap:5px;
          background:#EFF6FF; color:#1E40AF!important; font-size:12px; font-weight:600;
          padding:5px 13px; border-radius:99px; border:1px solid #BFDBFE; }

/* ── LEGEND ── */
.leg { display:flex; flex-direction:column; gap:7px; margin-top:.5rem; }
.leg-item { display:flex; align-items:center; gap:8px;
             font-size:12px; color:#374151!important; font-weight:500; }
.leg-dot { width:12px; height:12px; border-radius:3px; flex-shrink:0; }

/* ── SIDEBAR labels ── */
.sb-head { font-size:.95rem!important; font-weight:700!important;
           color:#0F172A!important; margin-bottom:.2rem!important; }
.sb-cap  { font-size:12px!important; color:#64748B!important; line-height:1.5!important; }

/* ── misc ── */
hr { border:none!important; border-top:1px solid #E2E8F0!important; margin:1rem 0!important; }
div[data-testid="stCaptionContainer"] p { color:#64748B!important; font-size:.76rem!important; }
div[data-testid="stSlider"] label { color:#0F172A!important; font-weight:600!important; }
div[data-testid="stCheckbox"] label { color:#0F172A!important; font-weight:500!important; }
div[data-testid="stSpinner"] p { color:#0F172A!important; }
</style>
""", unsafe_allow_html=True)


#  CONSTANTS
IMG_SIZE    = 256
CHECKPOINT  = os.path.join(MODELS_DIR, "checkpoints", "best_model_v4.pth")
THRESH_FILE = os.path.join(MODELS_DIR, "checkpoints", "optimal_threshold.txt")
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# overall test-set metrics from evaluate.py (hardcoded from your last run)
OVERALL = dict(
    total_images = 128,
    threshold    = 0.75,
    accuracy     = 98.20,
    precision    = 0.8308,
    recall       = 0.8134,
    f1           = 0.8220,
    dice         = 0.8220,
    iou          = 0.6978,
)

plt.rcParams.update({
    'axes.facecolor':'#F8FAFC','figure.facecolor':'#FFFFFF',
    'axes.edgecolor':'#E2E8F0','axes.labelcolor':'#475569',
    'xtick.color':'#475569','ytick.color':'#475569',
    'grid.color':'#E2E8F0','grid.linewidth':0.7,
    'font.family':'DejaVu Sans','font.size':9,
})


#  HELPERS
def load_default_threshold():
    if os.path.exists(THRESH_FILE):
        with open(THRESH_FILE) as f:
            return float(f.read().strip())
    return 0.75

def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    buf.seek(0); return buf.getvalue()

def pil_to_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0); return buf.getvalue()

def section(num, title):
    st.markdown(f"""
    <div class="sec">
        <div class="sec-num">{num}</div>
        <span class="sec-title">{title}</span>
    </div>""", unsafe_allow_html=True)

def img_panel(img, label):
    st.markdown('<div class="img-wrap">', unsafe_allow_html=True)
    st.image(img, use_container_width=True)
    st.markdown(f'<div class="img-label">{label}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


#  MODEL
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = SiameseAUNet().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()
    return model, device

@torch.no_grad()
def run_model(model, device, imgA, imgB):
    tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(),
                    T.Normalize(mean=MEAN, std=STD)])
    A = tf(imgA).unsqueeze(0).to(device)
    B = tf(imgB).unsqueeze(0).to(device)
    return torch.sigmoid(model(A, B)).squeeze().cpu().numpy()


#  IMAGE PROCESSING
def make_change_map(prob, thr):
    mask = (prob > thr).astype(np.uint8)
    rgb  = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    rgb[mask == 1] = [37, 99, 235]
    return Image.fromarray(rgb), mask

def make_overlay(imgB, mask):
    arr = np.array(imgB.resize((IMG_SIZE, IMG_SIZE))).copy().astype(np.float32)
    arr[mask==1,0] = np.clip(arr[mask==1,0]*0.25 + 37*0.75,  0, 255)
    arr[mask==1,1] = np.clip(arr[mask==1,1]*0.25 + 99*0.75,  0, 255)
    arr[mask==1,2] = np.clip(arr[mask==1,2]*0.25 + 235*0.75, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))

def make_gt_comparison(prob, thr, gt_mask_np):
    """Colour-coded TP/FP/FN/TN map against real ground truth."""
    pred = (prob > thr).astype(np.uint8)
    gt   = (gt_mask_np > 0.5).astype(np.uint8)
    rgb  = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    rgb[(pred==1)&(gt==1)] = [16,  185, 129]   # TP  green
    rgb[(pred==1)&(gt==0)] = [239, 68,  68 ]   # FP  red
    rgb[(pred==0)&(gt==1)] = [245, 158, 11 ]   # FN  amber
    rgb[(pred==0)&(gt==0)] = [241, 245, 249]   # TN  light grey
    return Image.fromarray(rgb)

def compute_image_metrics(prob, thr, gt_np=None):
    """Pixel-level metrics for one image."""
    mask = (prob > thr).astype(np.uint8)
    changed = int(mask.sum()); total = mask.size

    if gt_np is not None:
        gt   = (gt_np > 0.5).astype(np.uint8)
        TP   = int((mask * gt).sum())
        FP   = int((mask * (1-gt)).sum())
        FN   = int(((1-mask) * gt).sum())
        TN   = int(((1-mask) * (1-gt)).sum())
        prec = TP / (TP+FP+1e-7); rec = TP / (TP+FN+1e-7)
        f1   = 2*prec*rec/(prec+rec+1e-7)
        acc  = (TP+TN) / (total+1e-7)
        dice = 2*TP / (2*TP+FP+FN+1e-7)
        iou  = TP / (TP+FP+FN+1e-7)
        return dict(TP=TP,FP=FP,FN=FN,TN=TN,
                    precision=prec,recall=rec,f1=f1,
                    accuracy=acc,dice=dice,iou=iou,
                    changed=changed,total=total,pct=changed/total*100)
    # no GT — only pixel counts
    return dict(changed=changed, total=total, pct=changed/total*100)


#  CHARTS
def pseudo_gt(prob):
    c = np.sort(prob.flatten())[::-1][int(prob.size*0.20)]
    return (prob > c).astype(np.uint8)

def make_heatmap(prob, title="Probability Heatmap"):
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    im = ax.imshow(prob, cmap='RdYlGn_r', vmin=0, vmax=1)
    cb = plt.colorbar(im, ax=ax, fraction=.046, pad=.04)
    cb.set_label('Change probability', fontsize=9)
    ax.set_title(title, fontsize=11, fontweight='bold', color='#0F172A', pad=8)
    ax.axis('off'); fig.tight_layout(); return fig

def make_threshold_fig(prob, gt_np, current_thr):
    gt   = gt_np if gt_np is not None else pseudo_gt(prob)
    thrs = np.arange(0.10, 0.93, 0.04)
    f1s, precs, recs, accs = [], [], [], []
    for t in thrs:
        p  = (prob > t).astype(np.uint8)
        TP=(p*gt).sum(); FP=(p*(1-gt)).sum()
        FN=((1-p)*gt).sum(); TN=((1-p)*(1-gt)).sum()
        pr=TP/(TP+FP+1e-7); rc=TP/(TP+FN+1e-7)
        f1s.append(2*pr*rc/(pr+rc+1e-7)); precs.append(pr)
        recs.append(rc); accs.append((TP+TN)/prob.size)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(thrs, f1s,   '#2563EB', lw=2.2, label='F1')
    ax.plot(thrs, precs, '#059669', lw=1.8, label='Precision', linestyle='--')
    ax.plot(thrs, recs,  '#D97706', lw=1.8, label='Recall',    linestyle=':')
    ax.plot(thrs, accs,  '#7C3AED', lw=1.5, label='Accuracy',  linestyle='-.')
    ax.axvline(current_thr, color='#DC2626', lw=1.8, linestyle='--',
               label=f'Current = {current_thr:.2f}')
    ax.set_xlabel('Threshold', fontsize=10, fontweight='600')
    ax.set_ylabel('Score',     fontsize=10, fontweight='600')
    ax.set_title('Metrics vs Threshold', fontsize=11, fontweight='bold', color='#0F172A', pad=8)
    ax.set_ylim(0, 1.05); ax.grid(True, linestyle='--', alpha=.6)
    ax.legend(fontsize=9, loc='lower left')
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout(); return fig

def cm_html(m):
    return f"""
<table class="cm-table">
  <tr>
    <td></td>
    <td class="cm-hdr">Pred: No Change</td>
    <td class="cm-hdr">Pred: Change</td>
  </tr>
  <tr>
    <td class="cm-hdr" style="text-align:right;padding-right:8px;white-space:nowrap;">
      Actual:<br>No Change
    </td>
    <td class="cm-cell" style="background:#EEF2FF;color:#3730A3;">
      <span class="cm-val">{m['TN']:,}</span><span class="cm-lbl">True Negative</span>
    </td>
    <td class="cm-cell" style="background:#FEF2F2;color:#991B1B;">
      <span class="cm-val">{m['FP']:,}</span><span class="cm-lbl">False Positive</span>
    </td>
  </tr>
  <tr>
    <td class="cm-hdr" style="text-align:right;padding-right:8px;white-space:nowrap;">
      Actual:<br>Change
    </td>
    <td class="cm-cell" style="background:#FFFBEB;color:#92400E;">
      <span class="cm-val">{m['FN']:,}</span><span class="cm-lbl">False Negative</span>
    </td>
    <td class="cm-cell" style="background:#ECFDF5;color:#065F46;">
      <span class="cm-val">{m['TP']:,}</span><span class="cm-lbl">True Positive</span>
    </td>
  </tr>
</table>"""

def overall_table_html(o):
    rows = [
        ("Total Images Evaluated", f"{o['total_images']}",         ""),
        ("Threshold Used",         f"{o['threshold']:.2f}",        ""),
        ("Pixel Accuracy",         f"{o['accuracy']:.2f}%",        "🟢"),
        ("Precision",              f"{o['precision']:.4f}",        "🔵"),
        ("Recall",                 f"{o['recall']:.4f}",           "🟠"),
        ("F1 Score",               f"{o['f1']:.4f}",               "🔵"),
        ("Dice Score",             f"{o['dice']:.4f}",             "🟣"),
        ("IoU Score",              f"{o['iou']:.4f}",              "🟤"),
    ]
    html  = '<table class="ov-table"><thead><tr>'
    html += '<th>Metric</th><th>Value</th><th></th></tr></thead><tbody>'
    for name, val, icon in rows:
        html += f'<tr><td>{name}</td><td class="ov-val">{val}</td><td style="text-align:center">{icon}</td></tr>'
    html += '</tbody></table>'
    return html


#  INIT VALUES
default_thr = load_default_threshold()
device_str  = "CUDA ✓" if torch.cuda.is_available() else "CPU"


#  NAVBAR
st.markdown(f"""
<div class="navbar">
  <div>
    <div class="nav-title">🏙️ Urban Land Cover Change Detection</div>
    <div class="nav-sub">Siamese Attention U-Net &nbsp;·&nbsp; LEVIR-CD Dataset &nbsp;·&nbsp; Bi-temporal Satellite Imagery</div>
  </div>
  
</div>
""", unsafe_allow_html=True)


#  SIDEBAR
with st.sidebar:
    st.markdown('<p class="sb-head">⚙️ Settings</p>', unsafe_allow_html=True)
    st.divider()

    threshold = st.slider("Detection Threshold",
                          min_value=0.10, max_value=0.95,
                          value=default_thr, step=0.01,
                          help="Sigmoid score above this = changed pixel.")
    st.markdown(f'<p class="sb-cap">📌 Optimal from training: <b>{default_thr:.2f}</b></p>',
                unsafe_allow_html=True)
    st.divider()

    show_advanced = st.checkbox("Show Advanced Analysis", value=False)
    st.divider()

    st.markdown('<p class="sb-head">Colour:</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="leg">
      <div class="leg-item"><div class="leg-dot" style="background:#10B981"></div>True Positive (TP)</div>
      <div class="leg-item"><div class="leg-dot" style="background:#EF4444"></div>False Positive (FP)</div>
      <div class="leg-item"><div class="leg-dot" style="background:#F59E0B"></div>False Negative (FN)</div>
      <div class="leg-item"><div class="leg-dot" style="background:#6366F1"></div>True Negative (TN)</div>
      <div class="leg-item"><div class="leg-dot" style="background:#2563EB"></div>Detected Change</div>
    </div>""", unsafe_allow_html=True)
    st.divider()
    st.markdown('<p class="sb-head">ℹ️ About</p>', unsafe_allow_html=True)
    st.markdown('<p class="sb-cap">Detects urban land cover changes in bi-temporal satellite imagery using a Siamese Attention U-Net trained on LEVIR-CD (445 train / 64 val / 128 test images).</p>',
                unsafe_allow_html=True)


#  SECTION 1 — UPLOAD
section("1", "Upload Image Pair")

u1, u2, u3 = st.columns([1, 1, 1], gap="medium")
with u1:
    upload_A = st.file_uploader("📷 Before — Time A", type=["png","jpg","jpeg"], key="upA")
    if upload_A:
        st.image(upload_A, use_container_width=True, caption="Time A (Before)")
with u2:
    upload_B = st.file_uploader("📷 After — Time B", type=["png","jpg","jpeg"], key="upB")
    if upload_B:
        st.image(upload_B, use_container_width=True, caption="Time B (After)")
with u3:
    upload_GT = st.file_uploader("Ground Truth Label (optional)",
                                  type=["png","jpg","jpeg"], key="upGT")
    if upload_GT:
        st.image(upload_GT, use_container_width=True, caption="Ground Truth Mask")
    else:
        st.markdown("""
        <div style="background:#F8FAFC;border:1px dashed #CBD5E1;border-radius:10px;
                    padding:1rem;text-align:center;color:#94A3B8;font-size:.8rem;margin-top:.2rem;">
          Optional: upload label mask<br>to enable exact metrics &<br>TP/FP/FN/TN comparison
        </div>""", unsafe_allow_html=True)


#  SECTION 2 — RUN DETECTION
section("2", "Run Detection")

both_ready = upload_A is not None and upload_B is not None
b1, b2, _ = st.columns([1, 2, 3])
with b1:
    run_clicked = st.button("▶  Run Detection", disabled=not both_ready)
with b2:
    if both_ready:
        st.markdown('<div style="padding-top:6px"><span class="pill-g">✔ Images ready</span></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div style="padding-top:6px"><span class="pill-b">⏳ Upload Before & After images</span></div>',
                    unsafe_allow_html=True)

# ─── INFERENCE ───────────────────────────────
if run_clicked and both_ready:
    imgA = Image.open(upload_A).convert("RGB")
    imgB = Image.open(upload_B).convert("RGB")
    with st.spinner("Running Siamese U-Net…"):
        model, device = load_model()
        prob = run_model(model, device, imgA, imgB)
    gt_np = None
    if upload_GT:
        gt_pil = Image.open(upload_GT).convert("L").resize((IMG_SIZE, IMG_SIZE))
        gt_np  = np.array(gt_pil) / 255.0
    st.session_state.update(prob=prob, imgA=imgA, imgB=imgB, gt_np=gt_np)
    st.success("✅ Detection complete!")


#  RESULTS (only when inference has run)
if "prob" in st.session_state:
    prob  = st.session_state["prob"]
    imgA  = st.session_state["imgA"]
    imgB  = st.session_state["imgB"]
    gt_np = st.session_state.get("gt_np", None)

    # also reload GT if a new file is uploaded after inference
    if upload_GT and gt_np is None:
        gt_pil = Image.open(upload_GT).convert("L").resize((IMG_SIZE, IMG_SIZE))
        gt_np  = np.array(gt_pil) / 255.0
        st.session_state["gt_np"] = gt_np

    chg_img, mask = make_change_map(prob, threshold)
    overlay       = make_overlay(imgB, mask)
    m             = compute_image_metrics(prob, threshold, gt_np)

    #  SECTION 3 — OUTPUT
    section("3", "Change Detection Output")

    n_panels = 4
    cols = st.columns(n_panels, gap="small")
    panels = [
        (imgA.resize((IMG_SIZE,IMG_SIZE)), "Before  (Time A)"),
        (imgB.resize((IMG_SIZE,IMG_SIZE)), "After  (Time B)"),
        (chg_img,                          "Change Map"),
        (overlay,                           "Overlay"),
    ]
    for col, (img, lbl) in zip(cols, panels):
        with col:
            img_panel(img, lbl)

    # downloads row
    st.markdown("<br>", unsafe_allow_html=True)
    dd1, dd2, dd3 = st.columns(3, gap="small")
    with dd1:
        st.download_button("↓ Change Map", data=pil_to_bytes(chg_img),
                           file_name="change_map.png", mime="image/png")
    with dd2:
        st.download_button("↓ Overlay",   data=pil_to_bytes(overlay),
                           file_name="overlay.png", mime="image/png")
    with dd3:
        _hm = make_heatmap(prob)
        st.download_button("↓ Heatmap",   data=fig_to_bytes(_hm),
                           file_name="heatmap.png", mime="image/png")
        plt.close(_hm)


    #  SECTION 4 — GT COMPARISON (if GT given)
    section("4", "Comparing Change Map with Ground Truth")

    if gt_np is not None:
        gt_comp = make_gt_comparison(prob, threshold, gt_np)
        gc1, gc2, gc3, gc4 = st.columns(4, gap="small")
        panels4 = [
            (chg_img,                               "Predicted Change Map"),
            (Image.fromarray((gt_np*255).astype(np.uint8)), "Ground Truth Label"),
            (gt_comp,                               "TP / FP / FN / TN Map"),
            (overlay,                               "Overlay on After"),
        ]
        for col, (img, lbl) in zip([gc1,gc2,gc3,gc4], panels4):
            with col:
                img_panel(img, lbl)

        # colour key
        st.markdown("""
        <div style="display:flex;gap:16px;flex-wrap:wrap;margin-top:.6rem;">
          <span style="display:flex;align-items:center;gap:5px;font-size:11px;color:#374151;font-weight:500;">
            <span style="width:11px;height:11px;border-radius:2px;background:#10B981;display:inline-block"></span>True Positive</span>
          <span style="display:flex;align-items:center;gap:5px;font-size:11px;color:#374151;font-weight:500;">
            <span style="width:11px;height:11px;border-radius:2px;background:#EF4444;display:inline-block"></span>False Positive</span>
          <span style="display:flex;align-items:center;gap:5px;font-size:11px;color:#374151;font-weight:500;">
            <span style="width:11px;height:11px;border-radius:2px;background:#F59E0B;display:inline-block"></span>False Negative</span>
          <span style="display:flex;align-items:center;gap:5px;font-size:11px;color:#374151;font-weight:500;">
            <span style="width:11px;height:11px;border-radius:2px;background:#E2E8F0;display:inline-block"></span>True Negative</span>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        # confusion matrix
        if "TP" in m:
            cm_c, _ = st.columns([1, 1], gap="large")
            with cm_c:
                st.markdown(f'<div class="card">{cm_html(m)}</div>', unsafe_allow_html=True)
    else:
        st.info("Upload a **Ground Truth Label** mask in Section 1 to enable TP/FP/FN/TN comparison and exact metrics.")


    #  SECTION 5 — PER-IMAGE METRICS
    section("5", "Performance Metrics — This Image")

    # Always show pixel counts
    r1c1, r1c2, r1c3, r1c4 = st.columns(4, gap="small")
    r1c1.metric("Changed Pixels", f"{m['changed']:,}")
    r1c2.metric("Total Pixels",   f"{m['total']:,}")
    r1c3.metric("% Area Changed", f"{m['pct']:.2f}%")
    r1c4.metric("Threshold Used", f"{threshold:.2f}")

    # Show full metrics only if GT provided
    if "precision" in m:
        st.markdown("<br>", unsafe_allow_html=True)
        r2c1, r2c2, r2c3, r2c4 = st.columns(4, gap="small")
        r2c1.metric("Precision", f"{m['precision']:.4f}", f"{m['precision']-0.5:+.3f} vs 0.5")
        r2c2.metric("Recall",    f"{m['recall']:.4f}",    f"{m['recall']-0.5:+.3f} vs 0.5")
        r2c3.metric("F1 Score",  f"{m['f1']:.4f}",        f"{m['f1']-0.5:+.3f} vs 0.5")
        r2c4.metric("Accuracy",  f"{m['accuracy']:.4f}",  f"{m['accuracy']-0.5:+.3f} vs 0.5")

        st.markdown("<br>", unsafe_allow_html=True)
        r3c1, r3c2, _, __ = st.columns(4, gap="small")
        r3c1.metric("Dice Score", f"{m['dice']:.4f}")
        r3c2.metric("IoU Score",  f"{m['iou']:.4f}")
    else:
        st.caption("Upload a ground truth label to see Precision, Recall, F1, Dice, and IoU for this image.")


    #  SECTION 6 — OVERALL TEST-SET METRICS
    section("6", "Overall Performance Metrics — Full Test Set (128 Images)")

    ov1, ov2 = st.columns([1, 1.6], gap="large")

    with ov1:
        st.markdown(f"""
        <div class="card">
          <div class="card-title">Test Set Results</div>
          {overall_table_html(OVERALL)}
        </div>""", unsafe_allow_html=True)

    with ov2:
        # radar-style bar chart of overall metrics
        labels = ["Precision","Recall","F1","Dice","IoU","Accuracy/100"]
        values = [
            OVERALL["precision"], OVERALL["recall"], OVERALL["f1"],
            OVERALL["dice"],      OVERALL["iou"],    OVERALL["accuracy"]/100,
        ]
        colors = ["#2563EB","#D97706","#059669","#7C3AED","#0891B2","#16A34A"]

        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1],
                       height=.55, edgecolor='white', linewidth=.5)
        for bar, val in zip(bars, values[::-1]):
            ax.text(val + .005, bar.get_y() + bar.get_height()/2,
                    f'{val:.4f}', va='center', fontsize=9,
                    fontweight='600', color='#0F172A')
        ax.set_xlim(0, 1.12)
        ax.set_title('Overall Test Metrics', fontsize=11, fontweight='bold',
                     color='#0F172A', pad=8)
        ax.set_xlabel('Score', fontsize=9)
        ax.grid(True, axis='x', linestyle='--', alpha=.5)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(left=False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

   
    #  SECTION 7 — ADVANCED ANALYSIS
    if show_advanced:
        section("7", "Advanced Analysis")

        st.markdown("#### Probability Heatmaps")
        ha1, ha2 = st.columns(2, gap="large")
        with ha1:
            fig = make_heatmap(prob, "Probability Heatmap — Before (Time A)")
            st.pyplot(fig, use_container_width=True); plt.close(fig)
        with ha2:
            # Difference heatmap: show probability map overlaid semantics
            fig = make_heatmap(
                np.array(imgB.resize((IMG_SIZE,IMG_SIZE))).mean(axis=2)/255 * prob,
                "Weighted Change Intensity — After (Time B)"
            )
            st.pyplot(fig, use_container_width=True); plt.close(fig)

        st.markdown("#### Metrics vs Threshold")
        fig = make_threshold_fig(prob, gt_np, threshold)
        st.pyplot(fig, use_container_width=True); plt.close(fig)

else:
    # landing state
    st.markdown("""
    <div style="background:#EFF6FF;border:1px solid #BFDBFE;border-radius:16px;
                padding:3rem 2rem;text-align:center;margin-top:1.5rem;">
      <div style="font-size:3.2rem;margin-bottom:1rem;">🛰️</div>
      <div style="font-size:1.15rem;font-weight:800;color:#1E40AF;margin-bottom:.6rem;">
        Ready for Analysis
      </div>
      <div style="font-size:.9rem;color:#3B82F6;line-height:1.7;">
        Upload a <strong>Before</strong> and <strong>After</strong> satellite image pair above.<br>
        Optionally add a <strong>Ground Truth Label</strong> for exact metric comparison.<br>
        Then click <strong>▶ Run Detection</strong>.
      </div>
    </div>
    """, unsafe_allow_html=True)