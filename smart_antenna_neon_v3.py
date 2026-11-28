import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math

st.set_page_config(
    page_title="NEXUS RF | Antenna & Beamforming Laboratory",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------- Theme -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
:root { --bg:#07111f; --panel:#0d1b2d; --panel2:#10243a; --cyan:#48e5f2; --blue:#438cff; --violet:#9a72ff; --muted:#9db1c8; }
html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp { background: radial-gradient(ellipse at 50% -10%, #18365a 0%, #091626 42%, #050c16 100%); color:#eef7ff; }
.block-container { padding-top: 1.4rem; max-width: 1450px; }
[data-testid="stSidebar"] { background:#091626; border-right:1px solid #1d3854; }
h1,h2,h3 { color:#f4fbff !important; letter-spacing:-.035em; }
p, label, .stMarkdown { color:#d9e8f5; }
div[data-testid="stMetric"] { background:linear-gradient(145deg,#102943,#0b1b2d); border:1px solid #244561; padding:15px 18px; border-radius:16px; }
div[data-testid="stMetricLabel"] { color:#a9c1d8 !important; }
div[data-testid="stMetricValue"] { color:#55e9f2 !important; }
.stButton > button { border:1px solid #3c8fa9; color:#eafaff; background:linear-gradient(100deg,#123e5a,#26366a); border-radius:12px; font-weight:700; min-height:44px; }
.stButton > button:hover { border-color:#63efff; color:white; box-shadow:0 0 18px #3bd9ed55; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { background:#132b43 !important; border:1px solid #365675 !important; color:#ffffff !important; }
div[data-baseweb="select"] *, div[data-baseweb="input"] input { color:#ffffff !important; }
div[data-baseweb="popover"] { background:#10243a !important; }
.stSlider [data-baseweb="slider"] { color:#55e9f2; }
hr { border-color:#23415d; }
.small-muted { color:#9db1c8; font-size:.92rem; }
.hero {
  position:relative; overflow:hidden; border:1px solid #285273; border-radius:26px;
  background:radial-gradient(circle at 50% 35%,#163f61 0%,#10243e 36%,#091626 75%);
  padding:34px 28px 30px; text-align:center; min-height:470px;
  box-shadow:0 25px 80px #0008, inset 0 0 45px #3de4ff12;
}
.hero-title { font-size:clamp(2.1rem,5vw,4.4rem); font-weight:900; letter-spacing:.08em;
  background:linear-gradient(90deg,#e9fdff,#56e9f2,#9c8aff,#e9fdff); background-size:220%;
  -webkit-background-clip:text; background-clip:text; color:transparent; animation:titleGlow 5s linear infinite; }
.hero-sub { color:#b7d3e8; letter-spacing:.22em; font-size:.82rem; font-weight:700; }
@keyframes titleGlow { to { background-position:220% center; } }
.antenna-scene { height:270px; display:flex; align-items:center; justify-content:center; perspective:900px; }
.antenna {
 position:relative; width:160px; height:220px; transform-style:preserve-3d;
 animation:float 4s ease-in-out infinite, spin 18s linear infinite;
 filter:drop-shadow(0 0 18px #49e8ff88);
}
.mast { position:absolute; left:76px; top:50px; width:8px; height:155px; background:linear-gradient(90deg,#7c9db5,#f1fdff,#39758e); transform:rotate(8deg); border-radius:8px; }
.dish { position:absolute; left:22px; top:30px; width:115px; height:92px; border:9px solid #8beeff; border-radius:50%; transform:rotateY(58deg) rotateX(12deg); background:radial-gradient(ellipse at 35% 35%,#bffaffaa,#2878a955 48%,#0a1a2d 70%); box-shadow:0 0 25px #46dfff99,inset 0 0 20px #8beeff77; }
.feed { position:absolute; left:73px; top:64px; width:58px; height:5px; background:#d7fbff; transform:rotate(-28deg); box-shadow:0 0 12px #5cecff; }
.base { position:absolute; left:39px; bottom:4px; width:90px; height:16px; background:linear-gradient(90deg,#31516d,#c5f8ff,#31516d); transform:skewX(-25deg); border-radius:4px; }
.wave { position:absolute; border:2px solid #4ce6f2aa; border-left-color:transparent; border-bottom-color:transparent; border-radius:50%; width:180px; height:180px; animation:wave 3s ease-out infinite; }
.wave.two { width:230px;height:230px;animation-delay:1s;opacity:.55; }
.wave.three { width:280px;height:280px;animation-delay:2s;opacity:.3; }
@keyframes wave { 0%{transform:scale(.45) rotate(15deg);opacity:0} 35%{opacity:.9} 100%{transform:scale(1.15) rotate(15deg);opacity:0} }
@keyframes float { 0%,100%{translate:0 0} 50%{translate:0 -12px} }
@keyframes spin { 0%{rotateY:-8deg} 50%{rotateY:8deg} 100%{rotateY:-8deg} }
.section-card { background:linear-gradient(145deg,#102943,#0a1a2b); border:1px solid #244967; padding:16px 18px; border-radius:16px; min-height:94px; }
.section-card b { color:#e9faff; font-size:1.03rem; }
.section-card span { color:#9dbbd2; font-size:.82rem; }
</style>
""", unsafe_allow_html=True)

# ------------------------- Math model -------------------------
def array_factor(az_deg, el_deg, n, spacing, steer_az, steer_el, amplitudes, nulls=None):
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    saz, sel = np.deg2rad(steer_az), np.deg2rad(steer_el)
    # ULA along x-axis; direction cosine u = cos(el)*sin(az)
    u = np.cos(el) * np.sin(az)
    u0 = np.cos(sel) * np.sin(saz)
    k = 2 * np.pi
    positions = np.arange(n) - (n - 1) / 2
    phase = k * spacing * np.outer(u - u0, positions)
    weights = np.asarray(amplitudes, dtype=float)
    af = np.exp(1j * phase) @ weights
    if nulls:
        # Demonstration notch shaping: attenuate response around each null angle.
        for null_az in nulls:
            delta = np.angle(np.exp(1j * (az - np.deg2rad(null_az))))
            notch = 1 - 0.94 * np.exp(-0.5 * (delta / np.deg2rad(5.5))**2)
            af *= notch
    return af

def db_norm(values):
    mag = np.abs(values)
    peak = max(float(np.max(mag)), 1e-12)
    return 20 * np.log10(np.maximum(mag / peak, 1e-6))

def build_weights(n, taper):
    if taper == "Uniform":
        return np.ones(n)
    if taper == "Hamming":
        return np.hamming(n)
    if taper == "Taylor-like":
        # Smooth cosine taper without requiring scipy.
        x = np.linspace(-1, 1, n)
        return 0.35 + 0.65 * np.cos(np.pi * x / 2) ** 2

# ------------------------- State / landing -------------------------
if "started" not in st.session_state:
    st.session_state.started = False
if "section" not in st.session_state:
    st.session_state.section = "Overview"

if not st.session_state.started:
    st.markdown("""
    <div class="hero">
      <div class="hero-sub">RF ENGINEERING • ANTENNA SYSTEMS • SIGNAL CONTROL</div>
      <div class="antenna-scene">
        <div class="wave"></div><div class="wave two"></div><div class="wave three"></div>
        <div class="antenna"><div class="dish"></div><div class="feed"></div><div class="mast"></div><div class="base"></div></div>
      </div>
      <div class="hero-title">NEXUS RF</div>
      <div style="font-size:1.2rem;font-weight:700;color:#e9faff;margin-top:6px">Intelligent Antenna & Beamforming Laboratory</div>
      <div class="small-muted" style="margin-top:12px">Explore • Steer • Analyze</div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    left, center, right = st.columns([1,1.2,1])
    with center:
        if st.button("▶  START LABORATORY", use_container_width=True):
            st.session_state.started = True
            st.rerun()
    st.markdown("<p style='text-align:center;color:#7895ad;font-size:.78rem;margin-top:18px'>INTERACTIVE RF SIMULATION ENVIRONMENT</p>", unsafe_allow_html=True)
    st.stop()

# ------------------------- Header / navigation -------------------------
st.markdown("""
<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap">
 <div><div style="font-size:.72rem;letter-spacing:.2em;color:#5de8f2;font-weight:800">NEXUS RF LABORATORY</div>
 <div style="font-size:1.8rem;font-weight:900;color:#f3fbff">Antenna & Beamforming Studio</div></div>
 <div style="color:#9dbbd2;border:1px solid #244967;border-radius:12px;padding:9px 14px">● SYSTEM ONLINE</div>
</div>
""", unsafe_allow_html=True)

sections = [
    ("Overview", "⌂  Overview"),
    ("Antenna Parameters", "◉  Antenna Parameters"),
    ("Radiation Pattern", "◌  Radiation Pattern"),
    ("3D Space Lab", "◇  3D Space Lab"),
    ("Beam Steering", "➤  Beam Steering"),
    ("Link Budget", "▤  Link Budget"),
]
navcols = st.columns(len(sections))
for col, (key, label) in zip(navcols, sections):
    with col:
        if st.button(label, key=f"nav_{key}", use_container_width=True):
            st.session_state.section = key

# ------------------------- Sidebar parameters -------------------------
with st.sidebar:
    st.markdown("## 📡 Array Configuration")
    array_type = st.selectbox("Array geometry", ["Linear array (ULA)"])
    n = st.slider("Number of elements", 4, 32, 12)
    spacing = st.slider("Element spacing (λ)", 0.25, 1.00, 0.50, 0.05)
    steer_az = st.slider("Steering azimuth (°)", -90, 90, 25)
    steer_el = st.slider("Steering elevation (°)", -45, 45, 0)
    taper = st.selectbox("Element amplitude", ["Uniform", "Hamming", "Taylor-like"])
    null_count = st.slider("Number of nulls", 0, 3, 1)
    null_angles = []
    for i in range(null_count):
        null_angles.append(st.slider(f"Interference direction {i+1} (azimuth °)", -90, 90, -45 + i*30, key=f"null_{i}"))
    st.markdown("---")
    st.markdown("## 📶 Link Budget")
    freq_mhz = st.number_input("Frequency (MHz)", 100.0, 60000.0, 2400.0, 100.0)
    tx_dbm = st.slider("Transmit power (dBm)", -10, 40, 20)
    distance_m = st.number_input("Distance (m)", 1.0, 1000000.0, 100.0, 10.0)
    sensitivity = st.number_input("Receiver sensitivity (dBm)", -130.0, -20.0, -90.0, 1.0)
    st.caption("Ideal free-space estimate; excludes cables, fading and obstacles.")

weights = build_weights(n, taper)
az = np.linspace(-180, 180, 721)
af = array_factor(az, np.zeros_like(az), n, spacing, steer_az, steer_el, weights, null_angles)
pattern_db = db_norm(af)
peak_az = float(az[np.argmax(pattern_db)])
array_gain = 10 * np.log10(max(n, 1))
fspl = 32.44 + 20*np.log10(freq_mhz/1000) + 20*np.log10(distance_m/1000)
rx_power = tx_dbm + array_gain - fspl
margin = rx_power - sensitivity

# ------------------------- Section pages -------------------------
if st.session_state.section == "Overview":
    st.markdown("### Laboratory Overview")
    st.markdown("<p class='small-muted'>Configure a phased array and inspect its radiation response in real time.</p>", unsafe_allow_html=True)
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Radiating elements", f"{n}")
    m2.metric("Pattern peak", f"{peak_az:.1f}°")
    m3.metric("Ideal array gain", f"{array_gain:.1f} dB")
    m4.metric("Estimated link margin", f"{margin:.1f} dB")
    st.markdown("#### Laboratory modules")
    cards = st.columns(3)
    card_data = [
        ("◉","Antenna Parameters","Set array size, spacing, taper and steering."),
        ("◌","Radiation Pattern","Inspect main lobe, side lobes and null directions."),
        ("◇","3D Space Lab","Explore the array response in three dimensions."),
        ("➤","Beam Steering","Move the main beam toward a target direction."),
        ("▤","Link Budget","Estimate free-space path loss and link margin."),
        ("⌁","Signal Analysis","Compare array response as parameters change."),
    ]
    for i,(ico,title,desc) in enumerate(card_data):
        with cards[i%3]:
            st.markdown(f"<div class='section-card'><div style='font-size:1.4rem;color:#57e8f2'>{ico}</div><b>{title}</b><br><span>{desc}</span></div>", unsafe_allow_html=True)
        if i%3==2 and i<3:
            pass
    st.info("Use the navigation buttons above or the controls in the left panel to explore the simulation.")

elif st.session_state.section == "Antenna Parameters":
    st.markdown("### Antenna Parameters")
    st.write(f"Current configuration: **{n} elements**, spacing **{spacing:.2f} λ**, **{taper}** amplitude distribution.")
    st.write(f"Steering target: azimuth **{steer_az}°**, elevation **{steer_el}°**.")
    fig = go.Figure()
    pos = (np.arange(n) - (n-1)/2) * spacing
    fig.add_trace(go.Scatter(x=pos, y=np.zeros(n), mode="markers+text",
                             marker=dict(size=17, color=weights, colorscale="Turbo", line=dict(color="#d9faff",width=1)),
                             text=[f"E{i+1}" for i in range(n)], textposition="top center",
                             hovertemplate="Element %{text}<br>Position: %{x:.2f} λ<extra></extra>"))
    fig.update_layout(template="plotly_dark", height=420, title="Linear Array Geometry",
                      xaxis_title="Position along array (λ)", yaxis=dict(visible=False),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,22,38,.8)")
    st.plotly_chart(fig, use_container_width=True)

elif st.session_state.section in ("Radiation Pattern", "Beam Steering"):
    st.markdown("### " + st.session_state.section)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=az, y=pattern_db, mode="lines", name="Array factor",
                             line=dict(color="#55e8f2",width=3), fill="tozeroy",
                             fillcolor="rgba(65,210,240,.12)"))
    fig.add_vline(x=steer_az, line_dash="dash", line_color="#b18aff",
                  annotation_text=f"Target {steer_az}°", annotation_position="top")
    for na in null_angles:
        fig.add_vline(x=na, line_dash="dot", line_color="#ff8aab",
                      annotation_text=f"Null {na}°", annotation_position="bottom")
    fig.update_layout(template="plotly_dark", height=520, title="Normalized Array Radiation Pattern",
                      xaxis_title="Azimuth (degrees)", yaxis_title="Relative level (dB)",
                      yaxis_range=[-40,2], paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(9,22,38,.8)", hovermode="x")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The plotted pattern is a normalized ideal array-factor model for a uniformly spaced linear array.")

elif st.session_state.section == "3D Space Lab":
    st.markdown("### 3D Radiation Field")
    az3 = np.linspace(-180,180,121)
    el3 = np.linspace(-90,90,61)
    AZ, EL = np.meshgrid(az3, el3)
    af3 = array_factor(AZ.ravel(), EL.ravel(), n, spacing, steer_az, steer_el, weights, null_angles)
    db3 = db_norm(af3).reshape(AZ.shape)
    radius = 0.18 + 0.82 * (db3 + 40) / 40
    radius = np.clip(radius, 0.12, 1.0)
    X = radius * np.cos(np.deg2rad(EL)) * np.cos(np.deg2rad(AZ))
    Y = radius * np.cos(np.deg2rad(EL)) * np.sin(np.deg2rad(AZ))
    Z = radius * np.sin(np.deg2rad(EL))
    fig = go.Figure(data=[go.Surface(
        x=X, y=Y, z=Z, surfacecolor=db3,
        colorscale=[[0,"#171d43"],[0.18,"#4432a8"],[0.40,"#9b35e8"],[0.62,"#ed3ab6"],[0.82,"#168fff"],[1,"#54fff0"]],
        cmin=-40, cmax=0, opacity=.96, showscale=True,
        colorbar=dict(title=dict(text="Relative dB",font=dict(size=14)),tickfont=dict(size=11)),
        hovertemplate="Relative level: %{surfacecolor:.1f} dB<extra></extra>"
    )])
    fig.update_layout(template="plotly_dark", height=680, title="Interactive 3D Array Radiation Pattern",
                      scene=dict(xaxis_title="X",yaxis_title="Y",zaxis_title="Z",
                                 bgcolor="rgba(5,12,22,1)", aspectmode="cube"),
                      paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0,r=0,t=55,b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Drag to rotate • Scroll to zoom • Hover to inspect relative field level.")

elif st.session_state.section == "Link Budget":
    st.markdown("### Free-Space Link Budget")
    a,b,c = st.columns(3)
    a.metric("Free-space path loss", f"{fspl:.2f} dB")
    b.metric("Estimated received power", f"{rx_power:.2f} dBm")
    c.metric("Link margin", f"{margin:.2f} dB")
    st.write("Formula: **FSPL (dB) = 32.44 + 20 log₁₀(f MHz) + 20 log₁₀(d km)**")
    st.write("Estimated received power = Transmit power + ideal array gain − FSPL.")
    if margin >= 10:
        st.success("The idealized link estimate has a positive margin.")
    elif margin >= 0:
        st.warning("The idealized link estimate has a small positive margin.")
    else:
        st.error("The idealized link estimate is below the receiver sensitivity.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#7895ad;font-size:.75rem;letter-spacing:.12em'>NEXUS RF • EDUCATIONAL ANTENNA ARRAY SIMULATOR</div>", unsafe_allow_html=True)
