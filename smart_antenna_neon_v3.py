# -*- coding: utf-8 -*-
"""Smart Antenna & Beamforming Studio | Interactive antenna-array simulator
Run: py -m streamlit run smart_antenna_neon_v3.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ------------------------------ Page & style ------------------------------
st.set_page_config(page_title="Smart Antenna Studio", page_icon="📡", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#070916; --panel:#11182b; --panel2:#171f36; --line:#293958; --white:#f7fbff; --body:#e8efff; --muted:#cbd7ef; --cyan:#35f4ff; --blue:#6a8dff; --violet:#b58cff; --pink:#ff62c6; --gold:#ffd66b; }
.stApp { background:radial-gradient(ellipse at 8% -10%,#20224a 0%,#10162b 36%,#070916 76%); color:var(--white); }
html,body,[class*="st-"] { font-family:'Inter',sans-serif; }
.block-container { max-width:1680px; padding:2rem 2.4rem 4rem; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#151d35 0%,#0b1020 100%); border-right:1px solid #35466b; }
[data-testid="stSidebar"] * { color:#f0f5ff !important; font-size:1.12rem !important; }
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p { color:#f2f6ff !important; font-size:1.12rem !important; }
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color:#fff !important; font-size:1.55rem !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#c9d6ef !important; font-size:1rem !important; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#fff !important; letter-spacing:-.015em; }
h1 { font-size:3rem !important; } h2 { font-size:2.15rem !important; } h3 { font-size:1.65rem !important; }
p,li,label { color:#e8efff; font-size:1.16rem; line-height:1.75; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#192642 0%,#10182b 100%); border:1px solid #405984; padding:23px 24px; border-radius:20px; box-shadow:0 7px 24px rgba(0,0,0,.32),0 0 20px rgba(75,123,255,.08); margin-bottom:8px; }
[data-testid="stMetricLabel"] { color:#dce7ff !important; font-size:1.18rem !important; font-weight:700 !important; }
[data-testid="stMetricValue"] { color:#54f4ff !important; font-size:2.45rem !important; font-weight:800 !important; text-shadow:0 0 18px rgba(53,244,255,.17); }
[data-testid="stMetricDelta"] { font-size:1.05rem !important; }
.stButton>button,.stDownloadButton>button { border-radius:14px; border:1px solid #6479b2; background:linear-gradient(110deg,#27355c,#24486d); color:#fff; min-height:3.45rem; font-size:1.12rem !important; font-weight:750; box-shadow:0 4px 18px rgba(66,130,255,.16); transition:all .15s ease; }
.stButton>button:hover,.stDownloadButton>button:hover { border-color:#35f4ff; background:linear-gradient(110deg,#32558c,#246f80); color:#fff; box-shadow:0 0 22px rgba(53,244,255,.22); transform:translateY(-1px); }
[data-testid="stTabs"] { gap:.7rem; }
[data-testid="stTabs"] button { font-size:1.18rem !important; font-weight:750 !important; color:#e7efff !important; padding:.95rem 1rem !important; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#35f4ff !important; border-bottom-color:#35f4ff !important; text-shadow:0 0 14px rgba(53,244,255,.28); }
[data-testid="stAlert"] { border-radius:15px; font-size:1.12rem; padding:1rem 1.2rem; }
hr { border-color:#344766 !important; margin:2rem 0 !important; }
.hero { background:linear-gradient(115deg,rgba(25,34,66,.99),rgba(18,34,65,.97) 48%,rgba(15,61,74,.97)); border:1px solid #536c9a; border-radius:26px; padding:38px 42px; margin-bottom:26px; box-shadow:0 12px 42px rgba(0,0,0,.32),0 0 36px rgba(68,151,255,.11); }
.hero-kicker { color:#35f4ff; text-transform:uppercase; font-size:1.12rem; font-weight:800; letter-spacing:.16em; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:3.05rem; font-weight:800; line-height:1.2; margin:12px 0 15px; color:#fff; text-shadow:0 0 28px rgba(106,141,255,.2); }
.hero-copy { font-size:1.28rem; color:#e9f1ff; max-width:1100px; margin:0; line-height:1.7; }
.section-intro { color:#e8efff; font-size:1.2rem; line-height:1.8; margin:1.1rem 0 1.8rem; }
.note-card { background:rgba(25,37,63,.96); border:1px solid #465c82; border-radius:18px; padding:22px 24px; }
.small-label { color:#e3ecff; font-size:1.08rem; }
[data-testid="stCaptionContainer"] p { color:#c9d6ed !important; font-size:1.03rem !important; line-height:1.7 !important; }
[data-testid="stDataFrame"] { border:1px solid #41557a; border-radius:14px; overflow:hidden; }
input,textarea,[data-baseweb="select"] { font-size:1.15rem !important; }
[data-baseweb="popover"] *,[role="listbox"] *,[role="option"] { font-size:1.08rem !important; }
[data-testid="stTooltipContent"] { font-size:1rem !important; line-height:1.6 !important; }
[data-testid="stExpander"] { border:1px solid #394d70 !important; border-radius:14px !important; background:rgba(17,25,44,.65); }
.plotly .xtick text,.plotly .ytick text,.plotly .angularaxis text,.plotly .radialaxis text { font-size:17px !important; }


/* FINAL WIDGET CONTRAST FIX — Streamlit/BaseWeb controls */
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"],
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
  background:#111d39 !important; color:#ffffff !important;
  -webkit-text-fill-color:#ffffff !important; border:1px solid #718bc5 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stMultiSelect"] [data-baseweb="select"] *,
[data-baseweb="select"] [role="combobox"],
[data-baseweb="select"] [role="combobox"] * {
  color:#ffffff !important; -webkit-text-fill-color:#ffffff !important;
  background-color:transparent !important;
}
[data-baseweb="popover"], [data-baseweb="popover"] *,
[role="listbox"], [role="listbox"] *, [role="option"] {
  background:#142344 !important; color:#ffffff !important;
  -webkit-text-fill-color:#ffffff !important;
}
[data-testid="stSlider"] [data-testid="stMarkdownContainer"] p,
[data-testid="stWidgetLabel"] *,
[data-testid="stWidgetLabel"] p { color:#ffffff !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg { fill:#ffffff !important; }
.stApp [data-testid="stMainBlockContainer"] { padding-top:1.2rem; }
.launch-shell { position:relative; overflow:hidden; border:1px solid rgba(91,220,255,.55); border-radius:30px; padding:34px 30px 28px; background:radial-gradient(circle at 50% 42%,rgba(24,107,151,.34),transparent 38%),linear-gradient(145deg,#111b3a,#080e20 65%,#101d3b); box-shadow:0 20px 70px rgba(0,0,0,.42),0 0 50px rgba(37,220,255,.10); text-align:center; }
.launch-kicker { color:#63f3ff; font:800 12px Inter,sans-serif; letter-spacing:.28em; }
.launch-title { color:#fff; font:800 clamp(27px,4vw,48px) 'Space Grotesk',sans-serif; margin:12px 0 4px; text-shadow:0 0 28px rgba(63,220,255,.24); }
.launch-sub { color:#d7e7ff; font:500 14px Inter,sans-serif; letter-spacing:.08em; }
.antenna-stage { height:340px; display:flex; align-items:center; justify-content:center; perspective:900px; margin:4px auto 0; }
.antenna-3d { position:relative; width:210px; height:270px; transform-style:preserve-3d; animation:antennaTurn 9s linear infinite; }
.antenna-mast { position:absolute; left:103px; top:30px; width:5px; height:220px; border-radius:8px; background:linear-gradient(90deg,#607caa,#f4ffff,#1f8dbd); box-shadow:0 0 14px #48eaff,0 0 35px rgba(54,225,255,.55); }
.antenna-base { position:absolute; left:62px; bottom:0; width:88px; height:18px; border-radius:50%; background:radial-gradient(ellipse,#9dfaff,#1b5f9e 55%,#101b39 75%); box-shadow:0 0 25px #35dcff; }
.antenna-arm { position:absolute; left:43px; width:125px; height:4px; border-radius:8px; background:linear-gradient(90deg,#b56cff,#55f6ff,#b56cff); box-shadow:0 0 13px #55eaff; }
.antenna-arm.a1 { top:65px; transform:rotate(-18deg); } .antenna-arm.a2 { top:115px; transform:rotate(18deg); } .antenna-arm.a3 { top:165px; transform:rotate(-18deg); }
.antenna-node { position:absolute; width:12px;height:12px;border-radius:50%;background:#fff;box-shadow:0 0 12px #4ff6ff,0 0 25px #4ff6ff; }
.antenna-node.n1 {left:38px;top:59px}.antenna-node.n2 {right:34px;top:59px}.antenna-node.n3 {left:38px;top:109px}.antenna-node.n4 {right:34px;top:109px}.antenna-node.n5 {left:38px;top:159px}.antenna-node.n6 {right:34px;top:159px}
.rf-ring { position:absolute; left:50%; top:50%; width:270px;height:270px; border:1px solid rgba(69,227,255,.4); border-radius:50%; transform:translate(-50%,-50%) rotateX(72deg); box-shadow:0 0 22px rgba(54,220,255,.12),inset 0 0 22px rgba(54,220,255,.08); }
.rf-ring.r2 { width:340px;height:340px; transform:translate(-50%,-50%) rotateX(72deg) rotateZ(35deg); border-color:rgba(176,105,255,.25); }
@keyframes antennaTurn { 0%{transform:rotateY(0deg) rotateX(7deg)} 100%{transform:rotateY(360deg) rotateX(7deg)} }

/* COSMIC RF LAB — high contrast readability layer */
.stApp { background: radial-gradient(ellipse at 12% 0%, #22285b 0%, #101a38 42%, #080d1d 100%) !important; color:#ffffff !important; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#18264a 0%,#101a35 100%) !important; }
[data-testid="stSidebar"] *, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span { color:#ffffff !important; }
[data-testid="stMain"] p, [data-testid="stMain"] li,
[data-testid="stMain"] label, [data-testid="stMain"] span,
[data-testid="stMarkdownContainer"] p { color:#f4f7ff !important; }
[data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"] span { color:#e0eaff !important; font-size:1.12rem !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] span { color:#ffffff !important; font-size:1.18rem !important; font-weight:700 !important; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div { color:#ffffff !important; background:#202d50 !important; border-color:#7188c8 !important; font-size:1.15rem !important; }
[data-baseweb="popover"], [data-baseweb="popover"] *,
[role="listbox"], [role="option"] { background-color:#172544 !important; color:#ffffff !important; font-size:1.12rem !important; }
[data-testid="stSlider"] [data-testid="stMarkdownContainer"] p { color:#ffffff !important; font-size:1.12rem !important; }
[data-testid="stTabs"] button { color:#f4f7ff !important; font-size:1.2rem !important; padding:1.05rem 1.25rem !important; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#49f5ff !important; border-bottom:3px solid #49f5ff !important; text-shadow:0 0 16px rgba(73,245,255,.45); }
[data-testid="stMetric"] { background:linear-gradient(145deg,#202f59,#172344) !important; border:1px solid #5d79bd !important; box-shadow:0 0 22px rgba(63,142,255,.16), inset 0 0 18px rgba(61,230,255,.04) !important; }
[data-testid="stMetricLabel"] { color:#f4f7ff !important; font-size:1.22rem !important; }
[data-testid="stMetricValue"] { color:#55f5ff !important; font-size:2.65rem !important; text-shadow:0 0 18px rgba(85,245,255,.32); }
[data-testid="stExpander"] { background:#182545 !important; border:1px solid #6079b7 !important; border-radius:18px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color:#ffffff !important; font-size:1.15rem !important; }
.stButton>button,.stDownloadButton>button { color:#ffffff !important; font-size:1.16rem !important; min-height:3.5rem !important; background:linear-gradient(110deg,#3157a0,#285d86) !important; border:1px solid #69eaff !important; box-shadow:0 0 18px rgba(53,222,255,.18) !important; }
.stButton>button:hover,.stDownloadButton>button:hover { background:linear-gradient(110deg,#3e68c4,#167f91) !important; box-shadow:0 0 26px rgba(53,222,255,.34) !important; }
[data-testid="stDataFrame"] { background:#172544 !important; }
[data-testid="stAlert"] { color:#ffffff !important; font-size:1.12rem !important; }
.hero { background:linear-gradient(115deg,rgba(30,44,91,.99),rgba(24,47,91,.98) 48%,rgba(12,91,111,.97)) !important; border:1px solid #6c8bd0 !important; box-shadow:0 12px 46px rgba(0,0,0,.3),0 0 38px rgba(43,220,255,.16) !important; }
.hero-copy { color:#ffffff !important; font-size:1.38rem !important; }
.hero-title { color:#ffffff !important; text-shadow:0 0 26px rgba(67,232,255,.3) !important; }
.plotly .xtick text,.plotly .ytick text,.plotly .angularaxis text,.plotly .radialaxis text { font-size:19px !important; fill:#f4f7ff !important; }

</style>
""", unsafe_allow_html=True)

# ------------------------------ Antenna math ------------------------------
def positions_for_array(kind, count, spacing_lambda, rows=4, cols=4):
    """Return centered element coordinates in wavelengths."""
    d = float(spacing_lambda)
    if kind == "ULA":
        x = (np.arange(count) - (count - 1) / 2) * d
        return np.column_stack([x, np.zeros(count), np.zeros(count)])
    if kind == "UCA":
        theta = 2 * np.pi * np.arange(count) / count
        radius = d / (2 * np.sin(np.pi / count)) if count > 2 else d / 2
        return np.column_stack([radius*np.cos(theta), radius*np.sin(theta), np.zeros(count)])
    x = (np.arange(cols) - (cols - 1) / 2) * d
    y = (np.arange(rows) - (rows - 1) / 2) * d
    xx, yy = np.meshgrid(x, y)
    return np.column_stack([xx.ravel(), yy.ravel(), np.zeros(rows*cols)])

def steering_vector(pos, az_deg, el_deg=0.0):
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    direction = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    return np.exp(1j * 2*np.pi * (pos @ direction))

def taper_weights(n, kind):
    if kind == "Hann" and n > 2:
        v = np.hanning(n)
    elif kind == "Taylor-inspired" and n > 2:
        v = 0.5 - 0.5*np.cos(2*np.pi*np.arange(n)/(n-1))
    else:
        v = np.ones(n)
    v = np.maximum(v, 1e-8)
    return v / np.mean(v)

def design_weights(pos, target_az, target_el, nulls, taper_kind):
    desired = steering_vector(pos, target_az, target_el)
    w = desired * taper_weights(len(pos), taper_kind)
    if nulls:
        # Least-squares projection removes the requested interferer subspace.
        A = np.column_stack([steering_vector(pos, az, target_el) for az in nulls])
        proj = A @ np.linalg.pinv(A.conj().T @ A) @ A.conj().T
        w = (np.eye(len(pos), dtype=complex) - proj) @ w
    resp = np.vdot(w, desired)
    if abs(resp) > 1e-12:
        w = w / np.conj(resp)
    return w

def raw_response(pos, weights, azimuths, elevation=0.0):
    azimuths = np.asarray(azimuths, dtype=float).ravel()
    vectors = np.column_stack([steering_vector(pos, a, elevation) for a in azimuths])
    return np.abs(weights.conj() @ vectors)

def pattern_db(pos, weights, azimuths, elevation=0.0):
    raw = raw_response(pos, weights, azimuths, elevation)
    return 20*np.log10(np.maximum(raw / max(raw.max(), 1e-12), 1e-5))

def db_power(x):
    return 10*np.log10(max(float(np.mean(np.abs(x)**2)), 1e-12))

def nlms_demo(n_samples=1800, snr_db=0, inr_db=15, taps=8, step=0.35, seed=19):
    """Toy complex-baseband NLMS adaptive interference canceller."""
    rng = np.random.default_rng(seed)
    qpsk = lambda n: (rng.choice([-1,1],n)+1j*rng.choice([-1,1],n))/np.sqrt(2)
    wanted, interferer = qpsk(n_samples), qpsk(n_samples)
    noise = (rng.normal(size=n_samples)+1j*rng.normal(size=n_samples))/np.sqrt(2)
    ref_noise = (rng.normal(size=n_samples)+1j*rng.normal(size=n_samples))/np.sqrt(2)
    desired_amp, int_amp = 10**(snr_db/20), 10**(inr_db/20)
    primary = desired_amp*wanted + int_amp*interferer + noise
    reference = int_amp*interferer + 0.20*ref_noise
    weights = np.zeros(taps, dtype=complex)
    ref_vec = np.zeros(taps, dtype=complex)
    estimate = np.zeros(n_samples, dtype=complex)
    error = np.zeros(n_samples, dtype=complex)
    for k in range(n_samples):
        ref_vec[1:] = ref_vec[:-1]
        ref_vec[0] = reference[k]
        estimate[k] = np.vdot(weights, ref_vec)
        error[k] = primary[k] - estimate[k]
        norm = float(np.vdot(ref_vec, ref_vec).real) + 1e-9
        weights += step * ref_vec * np.conj(error[k]) / norm
    return primary, estimate, error, wanted

def plot_layout(fig, height=500):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0c1426",
                    font=dict(color="#ffffff",family="Inter",size=20),
                    margin=dict(l=58,r=32,t=72,b=58),
                    xaxis=dict(gridcolor="#354968",zerolinecolor="#7189b1",tickfont=dict(size=20,color="#ffffff"),title_font=dict(size=22,color="#ffffff")),
                    yaxis=dict(gridcolor="#354968",zerolinecolor="#7189b1",tickfont=dict(size=20,color="#ffffff"),title_font=dict(size=22,color="#ffffff")),
                    legend=dict(bgcolor="rgba(8,15,34,.78)",font=dict(size=19,color="#ffffff")),
                    title=dict(font=dict(size=25,color="#ffffff")))
    return fig

# ------------------------------ Launch screen ------------------------------
if "studio_started" not in st.session_state:
    st.session_state.studio_started = False

if not st.session_state.studio_started:
    st.markdown("""
    <div class="launch-shell">
      <div class="launch-kicker">COSMIC RF LAB · ENGINEERING SIMULATOR</div>
      <div class="launch-title">SMART ANTENNA &amp; BEAMFORMING STUDIO</div>
      <div class="launch-sub">ARRAY DESIGN  ·  BEAM STEERING  ·  RF VISUALIZATION</div>
      <div class="antenna-stage">
        <div class="rf-ring"></div><div class="rf-ring r2"></div>
        <div class="antenna-3d">
          <div class="antenna-mast"></div><div class="antenna-base"></div>
          <div class="antenna-arm a1"></div><div class="antenna-arm a2"></div><div class="antenna-arm a3"></div>
          <div class="antenna-node n1"></div><div class="antenna-node n2"></div>
          <div class="antenna-node n3"></div><div class="antenna-node n4"></div>
          <div class="antenna-node n5"></div><div class="antenna-node n6"></div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    _, launch_col, _ = st.columns([1,1.2,1])
    with launch_col:
        if st.button("✦  START SIMULATION  ✦", use_container_width=True, key="launch_studio"):
            st.session_state.studio_started = True
            st.rerun()
    st.stop()

# ------------------------------ Sidebar ------------------------------
with st.sidebar:
    st.markdown("## Array setup")
    geometry_label = st.selectbox("Array configuration", ["Linear array (ULA)", "Circular array (UCA)", "Planar array (URA)"])
    geometry = {"Linear array (ULA)":"ULA", "Circular array (UCA)":"UCA", "Planar array (URA)":"URA"}[geometry_label]
    if geometry == "URA":
        rows = st.slider("Number of rows", 2, 10, 4)
        cols = st.slider("Number of columns", 2, 10, 4)
        n_elements = rows*cols
        st.caption(f"Total radiating elements: {n_elements}")
    else:
        n_elements = st.slider("Number of elements", 4, 32, 12, step=2)
        rows, cols = 1, n_elements
    spacing = st.slider("Element spacing (λ)", 0.25, 1.00, 0.50, 0.05, help="Spacing measured in wavelengths. Half-wavelength is a common starting point.")
    target_az = st.slider("Steering azimuth (°)", -90, 90, 25)
    target_el = st.slider("Steering elevation (°)", -45, 45, 0)
    taper = st.selectbox("Element amplitude", ["Uniform", "Hann", "Taylor-inspired"])
    n_nulls = st.slider("Number of nulls", 0, 3, 1)
    null_angles = []
    for i in range(n_nulls):
        default = [-45, -10, 50][i]
        null_angles.append(st.slider(f"Interference direction {i+1} (azimuth °)", -90, 90, default, key=f"null_angle_{i}"))
    st.markdown("---")
    st.markdown("## Link budget")
    frequency_mhz = st.number_input("Frequency (MHz)", min_value=100.0, max_value=60000.0, value=2400.0, step=100.0)
    tx_power_dbm = st.slider("Transmit power (dBm)", -10, 40, 20)
    range_m = st.number_input("Distance (m)", min_value=1.0, max_value=100000.0, value=100.0, step=10.0)
    rx_threshold_dbm = st.number_input("Receiver sensitivity (dBm)", min_value=-130.0, max_value=-30.0, value=-90.0, step=1.0)
    st.caption("The free-space link estimate is idealized; it excludes cables, fading and obstacles.")

# ------------------------------ Main computation ------------------------------
positions = positions_for_array(geometry, n_elements, spacing, rows, cols)
angles = np.linspace(-180, 180, 1441)
weights = design_weights(positions, target_az, target_el, null_angles, taper)
pattern = pattern_db(positions, weights, angles, target_el)
peak_candidates = angles[np.where(pattern >= pattern.max() - 0.15)[0]]
# Linear arrays have a mirror ambiguity in an azimuth cut; choose the peak nearest the requested direction.
peak_az = float(peak_candidates[np.argmin(np.abs(((peak_candidates-target_az+180)%360)-180))])
peak_response = float(pattern[np.argmax(pattern)])
null_values = [float(pattern_db(positions, weights, [a], target_el)[0]) for a in null_angles]

freq_hz = frequency_mhz*1e6
wavelength_m = 299792458.0/freq_hz
fspl_db = 20*np.log10(4*np.pi*range_m/wavelength_m)
array_gain_est_db = 10*np.log10(max(1.0 / np.sum(np.abs(weights)**2), 1e-12))
rx_est_dbm = tx_power_dbm + array_gain_est_db - fspl_db
link_margin_db = rx_est_dbm - rx_threshold_dbm

# ------------------------------ Hero ------------------------------
st.markdown(f"""
<div class="hero">
<div class="hero-kicker">COSMIC RF LAB  /  ANTENNA SIMULATION</div>
<div class="hero-title">Smart Antenna & Beamforming Studio</div>

</div>
""", unsafe_allow_html=True)


# Metrics
m1,m2,m3,m4 = st.columns(4)
m1.metric("Radiating elements", f"{len(positions)}")
m2.metric("Pattern peak", f"{peak_az:.1f}°")
m3.metric("Idealized array factor gain", f"{array_gain_est_db:.1f} dB")
m4.metric("Link margin estimate", f"{link_margin_db:.1f} dB", help="Estimated receive power minus selected receiver sensitivity.")



# Tabs
T1,T2,T3,T4,T5,T6 = st.tabs(["📡 Radiation pattern", "🎯 Beam & interference", "🧩 Array geometry", "🛡️ Adaptive cancellation", "📊 Results", "🌌 3D Space Lab"])

with T1:
    st.subheader("Radiation pattern")
    st.markdown("Main beam, side lobes, target direction and interference angles.")
    a,b = st.columns([1.45,1])
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=angles,y=pattern,mode="lines",name="Array factor",line=dict(color="#35f4ff",width=4),fill="tozeroy",fillcolor="rgba(0,245,212,.12)"))
        fig.add_hline(y=-3,line_dash="dash",line_color="#ffd66b",annotation_text="Half-power level")
        fig.add_vline(x=target_az,line_dash="dot",line_color="#69a5ff",annotation_text="Target")
        for na in null_angles: fig.add_vline(x=na,line_dash="dash",line_color="#ff62c6",annotation_text=f"Null {na}°")
        fig.update_layout(title="Azimuth response",xaxis_title="Azimuth (degrees)",yaxis_title="Normalized response (dB)",yaxis_range=[-50,2])
        st.plotly_chart(plot_layout(fig),use_container_width=True)
    with b:
        pol = go.Figure(go.Scatterpolar(theta=angles,r=pattern,mode="lines",line=dict(color="#b58cff",width=4),fill="toself",fillcolor="rgba(181,140,255,.16)"))
        pol.update_layout(title="Polar pattern",polar=dict(radialaxis=dict(range=[-50,0],gridcolor="#34445d",tickfont=dict(size=14,color="#d8e5f8")),angularaxis=dict(gridcolor="#34445d",tickfont=dict(size=14,color="#d8e5f8"))))
        st.plotly_chart(plot_layout(pol,500),use_container_width=True)
    st.markdown("### 3D radiation field")
    az3 = np.linspace(-180,180,181)
    el3 = np.linspace(-90,90,91)
    AZ3, EL3 = np.meshgrid(az3, el3)
    dirs3 = np.column_stack([np.cos(np.deg2rad(EL3.ravel()))*np.cos(np.deg2rad(AZ3.ravel())),
                            np.cos(np.deg2rad(EL3.ravel()))*np.sin(np.deg2rad(AZ3.ravel())),
                            np.sin(np.deg2rad(EL3.ravel()))])
    steering3 = np.exp(1j*2*np.pi*(positions @ dirs3.T))
    raw3 = np.abs(weights.conj() @ steering3)
    norm3 = raw3 / max(raw3.max(),1e-12)
    db3 = 20*np.log10(np.maximum(norm3,1e-4))
    radius3 = 0.18 + 0.82*norm3
    X3 = radius3*np.cos(np.deg2rad(EL3.ravel()))*np.cos(np.deg2rad(AZ3.ravel()))
    Y3 = radius3*np.cos(np.deg2rad(EL3.ravel()))*np.sin(np.deg2rad(AZ3.ravel()))
    Z3 = radius3*np.sin(np.deg2rad(EL3.ravel()))
    surface = go.Surface(x=X3.reshape(AZ3.shape),y=Y3.reshape(AZ3.shape),z=Z3.reshape(AZ3.shape),
                       surfacecolor=db3.reshape(AZ3.shape),colorscale=[[0,"#171d43"],[0.18,"#4432a8"],[0.40,"#9b35e8"],[0.62,"#ed3ab6"],[0.82,"#168fff"],[1,"#54fff0"]],
                       cmin=-40,cmax=0,opacity=.94,showscale=True,colorbar=dict(title=dict(text="Relative dB",font=dict(size=17)),tickfont=dict(size=16)),
                       hovertemplate="Relative level: %{surfacecolor:.1f} dB<extra></extra>")
    fig3=go.Figure(surface)
    fig3.update_layout(title="Interactive 3D normalized array-factor surface",scene=dict(
        bgcolor="#0b1325",xaxis=dict(title=dict(text="X",font=dict(size=21,color="#ffffff")),backgroundcolor="#0b1325",gridcolor="#354968",tickfont=dict(size=18,color="#ffffff")),
        yaxis=dict(title=dict(text="Y",font=dict(size=21,color="#ffffff")),backgroundcolor="#0b1325",gridcolor="#354968",tickfont=dict(size=18,color="#ffffff")),
        zaxis=dict(title=dict(text="Z",font=dict(size=21,color="#ffffff")),backgroundcolor="#0b1325",gridcolor="#354968",tickfont=dict(size=18,color="#ffffff")),
        aspectmode="cube",camera=dict(eye=dict(x=1.45,y=1.5,z=1.1)),),margin=dict(l=8,r=8,t=60,b=8),
        paper_bgcolor="rgba(0,0,0,0)",font=dict(color="#f4f7ff",size=18),height=720)
    st.plotly_chart(fig3,use_container_width=True)
    with st.expander("How to read the 3D field"):
        st.write("The surface radius represents normalized response: stronger directions extend farther outward. Rotate the plot with the mouse and zoom to inspect the main lobe and side lobes. This is an idealized array-factor model, not a measured antenna pattern.")
    with st.expander("How to read these graphs"):
        st.write("The peak is the direction where the simulated array radiates most strongly. A narrow main lobe means the array can focus energy more directionally. Side lobes are smaller peaks outside the main lobe. The response is normalized to its own maximum, so it does not represent measured antenna gain.")

with T2:
    st.subheader("Beam steering and null placement")
    st.write(f"Requested look direction: **{target_az}° azimuth / {target_el}° elevation**. Null directions are imposed as constraints in the weight calculation.")
    records=[{"Direction":"Desired beam","Azimuth (°)":target_az,"Relative level (dB)":float(pattern_db(positions,weights,[target_az],target_el)[0])}]
    for j,na in enumerate(null_angles): records.append({"Direction":f"Interference null {j+1}","Azimuth (°)":na,"Relative level (dB)":null_values[j]})
    st.dataframe(pd.DataFrame(records),hide_index=True,use_container_width=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=angles,y=pattern,mode="lines",line=dict(color="#6a8dff",width=4),name="Array pattern"))
    fig.add_vline(x=target_az,line_dash="dot",line_color="#35f4ff",annotation_text="Target")
    for na in null_angles: fig.add_vline(x=na,line_dash="dash",line_color="#ff62c6",annotation_text=f"Null {na}°")
    fig.update_layout(title="Constraint response overview",xaxis_title="Azimuth (°)",yaxis_title="Normalized level (dB)",yaxis_range=[-50,2])
    st.plotly_chart(plot_layout(fig),use_container_width=True)
    if null_angles and any(abs(a-target_az)<10 for a in null_angles):
        st.warning("A null is close to the desired direction. The beam and null constraints may compete, so results can be less effective.")

with T3:
    st.subheader("Element placement")
    st.write(f"Positions are centered and measured in wavelengths (λ). Current layout: **{geometry_label}**, spacing **{spacing:.2f} λ**.")
    if geometry=="URA":
        fig=go.Figure(go.Scatter3d(x=positions[:,0],y=positions[:,1],z=positions[:,2],mode="markers+text",text=[f"E{i+1}" for i in range(len(positions))],textposition="top center",marker=dict(size=7,color="#35f4ff")))
        fig.update_layout(title="Planar array: element coordinates",scene=dict(xaxis_title="x (λ)",yaxis_title="y (λ)",zaxis_title="z (λ)"))
    else:
        fig=go.Figure(go.Scatter3d(x=positions[:,0],y=positions[:,1],z=positions[:,2],mode="markers+text",text=[f"E{i+1}" for i in range(len(positions))],textposition="top center",marker=dict(size=8,color="#35f4ff",line=dict(color="#b58cff",width=2))))
        fig.update_layout(title="Array elements in 3D space",scene=dict(xaxis_title="x (λ)",yaxis_title="y (λ)",zaxis_title="z (λ)",aspectmode="data",bgcolor="#0c1426"))
    st.plotly_chart(plot_layout(fig,620),use_container_width=True)
    st.caption("In a real array, each point corresponds to an antenna element. The spacing is scaled by wavelength at the operating frequency.")

with T4:
    st.subheader("Adaptive interference cancellation — NLMS")
    st.write("A simulated complex-baseband receiver uses a reference channel correlated with interference to estimate and subtract that interference. This is a teaching demo, not live RF hardware.")
    c1,c2,c3=st.columns(3)
    with c1: sim_snr=st.slider("Desired signal level (dB)",-5,25,0,key="sim_snr")
    with c2: sim_inr=st.slider("Interference level (dB)",-5,25,15,key="sim_inr")
    with c3: sim_step=st.slider("NLMS step size",0.05,1.0,0.35,0.05,key="sim_step")
    primary, estimate, error, wanted=nlms_demo(snr_db=sim_snr,inr_db=sim_inr,step=sim_step)
    before_db,after_db=db_power(primary),db_power(error)
    improvement=before_db-after_db
    cA,cB,cC=st.columns(3)
    cA.metric("Input power",f"{before_db:.2f} dB")
    cB.metric("Residual power",f"{after_db:.2f} dB")
    cC.metric("Power reduction",f"{improvement:.2f} dB")
    fig=go.Figure()
    fig.add_trace(go.Scatter(y=np.real(primary[:260]),mode="lines",name="Primary input",line=dict(color="#a8c5ee",width=1.6)))
    fig.add_trace(go.Scatter(y=np.real(error[:260]),mode="lines",name="Error after adaptation",line=dict(color="#35f4ff",width=1.8)))
    fig.update_layout(title="Waveforms (real component, first 260 samples)",xaxis_title="Sample index",yaxis_title="Amplitude")
    st.plotly_chart(plot_layout(fig),use_container_width=True)
    nfft=512
    inp=np.abs(np.fft.fftshift(np.fft.fft(primary[:nfft])))**2
    out=np.abs(np.fft.fftshift(np.fft.fft(error[:nfft])))**2
    faxis=np.linspace(-0.5,0.5,nfft,endpoint=False)
    fig2=go.Figure()
    fig2.add_trace(go.Scatter(x=faxis,y=10*np.log10(inp/max(inp.max(),1e-12)+1e-12),name="Before",line=dict(color="#b36cff",width=2)))
    fig2.add_trace(go.Scatter(x=faxis,y=10*np.log10(out/max(out.max(),1e-12)+1e-12),name="After NLMS",line=dict(color="#35f4ff",width=2)))
    fig2.update_layout(title="Relative spectral shape (each curve normalized)",xaxis_title="Normalized frequency",yaxis_title="Relative power (dB)")
    st.plotly_chart(plot_layout(fig2),use_container_width=True)
    st.caption("Because each spectrum is normalized separately, the spectral plot compares shape only. Use the power metrics above for the before/after level comparison.")
    if improvement>0: st.success(f"This run reduced total output power by about {improvement:.1f} dB. This is a toy simulation result, not a guaranteed real receiver performance.")
    else: st.info("This parameter setting did not reduce the measured total power. Try increasing the interference level or adjusting the NLMS step size.")

with T5:
    st.subheader("Engineering snapshot")
    summary=pd.DataFrame([
        ("Array type",geometry),("Element count",len(positions)),("Spacing (λ)",spacing),
        ("Beam target azimuth (°)",target_az),("Beam target elevation (°)",target_el),
        ("Observed peak azimuth (°)",round(peak_az,2)),("Taper",taper),("Null directions (°)",", ".join(map(str,null_angles)) if null_angles else "None"),
        ("Frequency (MHz)",frequency_mhz),("Transmit power (dBm)",tx_power_dbm),
        ("Distance (m)",range_m),("Free-space path loss (dB)",round(fspl_db,2)),
        ("Estimated receive power (dBm)",round(rx_est_dbm,2)),("Sensitivity (dBm)",rx_threshold_dbm),
        ("Link margin (dB)",round(link_margin_db,2))],columns=["Parameter","Value"])
    st.dataframe(summary,hide_index=True,use_container_width=True)
    st.markdown("### What this lab demonstrates")
    st.markdown("**Beam steering:** change phase relationships to move the main beam.\n\n**Interference nulling:** shape the pattern to reduce response toward selected directions.\n\n**Array geometry:** compare linear, circular and planar element layouts.\n\n**Amplitude taper:** change element weights to explore main-lobe and side-lobe trade-offs.\n\n**Adaptive processing:** watch an NLMS canceller estimate a correlated interferer in baseband.\n\n**Link budget:** estimate free-space loss and a simplified receive-power margin.")
    pattern_csv=pd.DataFrame({"Azimuth_deg":angles,"Normalized_pattern_dB":pattern})
    st.download_button("Download radiation-pattern CSV",pattern_csv.to_csv(index=False).encode("utf-8"),file_name="array_pattern.csv",mime="text/csv",use_container_width=True)
    st.download_button("Download configuration summary CSV",summary.to_csv(index=False).encode("utf-8"),file_name="antenna_system_summary.csv",mime="text/csv",use_container_width=True)
    with st.expander("Model assumptions and limits"):
        st.write("The radiation plots show normalized array-factor calculations for ideal elements. They are not measured gain, full 3D radiation, polarization, mutual coupling, feed losses, impedance matching, or chamber measurements. The free-space link budget excludes fading, obstacles, cable loss and implementation loss. The adaptive cancellation tab is a simplified simulation.")



with T6:
    st.subheader("3D antenna visualization lab")
    st.markdown("Rotate, zoom and inspect the antenna structure and its three-dimensional radiation field.")
    left3d, right3d = st.columns(2)
    with left3d:
        st.markdown("### Antenna element structure")
        fig_elements = go.Figure()
        # Feed spine and element markers make the array structure easier to read.
        if geometry == "ULA":
            fig_elements.add_trace(go.Scatter3d(x=positions[:,0], y=positions[:,1], z=positions[:,2],
                mode="lines", line=dict(color="#7894c7", width=5), name="Array axis"))
        fig_elements.add_trace(go.Scatter3d(
            x=positions[:,0], y=positions[:,1], z=positions[:,2],
            mode="markers+text", text=[f"E{i+1}" for i in range(len(positions))],
            textposition="top center", textfont=dict(size=15,color="#ffffff"),
            marker=dict(size=9,color=np.arange(len(positions)),colorscale=[[0,"#35f4ff"],[.5,"#b45cff"],[1,"#ff5fc8"]],
                        line=dict(color="#ffffff",width=1.5),opacity=1),
            name="Radiating elements"))
        fig_elements.update_layout(height=650, paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#ffffff",size=18), margin=dict(l=0,r=0,t=65,b=0),
            scene=dict(bgcolor="#0b1530",xaxis=dict(title=dict(text="X (λ)",font=dict(size=20,color="#ffffff")),backgroundcolor="#0b1530",gridcolor="#40557f",tickfont=dict(size=16,color="#ffffff")),
                       yaxis=dict(title=dict(text="Y (λ)",font=dict(size=20,color="#ffffff")),backgroundcolor="#0b1530",gridcolor="#40557f",tickfont=dict(size=16,color="#ffffff")),
                       zaxis=dict(title=dict(text="Z (λ)",font=dict(size=20,color="#ffffff")),backgroundcolor="#0b1530",gridcolor="#40557f",tickfont=dict(size=16,color="#ffffff")),
                       aspectmode="data",camera=dict(eye=dict(x=1.5,y=1.5,z=1.2))))
        st.plotly_chart(fig_elements,use_container_width=True)
    with right3d:
        st.markdown("### 3D radiation field")
        azv=np.linspace(-180,180,145); elv=np.linspace(-90,90,73)
        AV,EV=np.meshgrid(azv,elv)
        dirs=np.column_stack([np.cos(np.deg2rad(EV.ravel()))*np.cos(np.deg2rad(AV.ravel())),
                              np.cos(np.deg2rad(EV.ravel()))*np.sin(np.deg2rad(AV.ravel())),
                              np.sin(np.deg2rad(EV.ravel()))])
        sv=np.exp(1j*2*np.pi*(positions @ dirs.T))
        rr=np.abs(weights.conj() @ sv); rr=rr/max(rr.max(),1e-12)
        db=20*np.log10(np.maximum(rr,1e-4)); radius=.16+.84*rr
        xx=(radius*np.cos(np.deg2rad(EV.ravel()))*np.cos(np.deg2rad(AV.ravel()))).reshape(AV.shape)
        yy=(radius*np.cos(np.deg2rad(EV.ravel()))*np.sin(np.deg2rad(AV.ravel()))).reshape(AV.shape)
        zz=(radius*np.sin(np.deg2rad(EV.ravel()))).reshape(AV.shape)
        surf=go.Figure(go.Surface(x=xx,y=yy,z=zz,surfacecolor=db.reshape(AV.shape),
            colorscale=[[0,"#171d43"],[.18,"#4432a8"],[.40,"#9b35e8"],[.62,"#ed3ab6"],[.82,"#168fff"],[1,"#54fff0"]],
            cmin=-40,cmax=0,opacity=.97,colorbar=dict(title=dict(text="dB",font=dict(size=18,color="#ffffff")),tickfont=dict(size=16,color="#ffffff")),
            hovertemplate="Relative response: %{surfacecolor:.1f} dB<extra></extra>"))
        surf.update_layout(height=650,paper_bgcolor="rgba(0,0,0,0)",font=dict(color="#ffffff",size=18),
            margin=dict(l=0,r=0,t=65,b=0),scene=dict(bgcolor="#0b1530",xaxis=dict(title="X",gridcolor="#40557f",tickfont=dict(size=15,color="#ffffff")),
            yaxis=dict(title="Y",gridcolor="#40557f",tickfont=dict(size=15,color="#ffffff")),zaxis=dict(title="Z",gridcolor="#40557f",tickfont=dict(size=15,color="#ffffff")),
            aspectmode="cube",camera=dict(eye=dict(x=1.45,y=1.5,z=1.15))))
        st.plotly_chart(surf,use_container_width=True)
    st.info("The 3D radiation surface is an idealized array-factor visualization. Drag to rotate, scroll to zoom, and hover over the surface to inspect relative response.")

st.markdown("---")
st.markdown('<div style="text-align:center;color:#b8c9e2;font-size:1rem;padding-top:1.2rem">COSMIC RF LAB  •  Interactive antenna simulation  •  Idealized engineering model</div>', unsafe_allow_html=True)
