"""Neo-brutalism theme: thick black borders, offset shadows, sharp corners, bold colours."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

YELLOW, RED, GREEN, WARN, CYAN = "#FFE66D", "#FF6B6B", "#A8E6CF", "#FFD93D", "#4ECDC4"
LAVENDER = "#C7B8F5"
LEVEL_COLORS = {"Low": GREEN, "Medium": WARN, "High": RED}
THEME_COLORS = {"Marks": RED, "Attendance": CYAN, "Financial aid": WARN,
                "Student profile": GREEN, "Hostel / away from home": LAVENDER}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');

.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp [data-baseweb="select"],
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"] {
  font-family: 'Space Grotesk', sans-serif !important; color: #000;
}
.stApp { background: linear-gradient(135deg, #FFF5E1 0%, #FFE4E1 100%); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1180px; }
.stApp [data-testid="stCaptionContainer"] { color: #000; opacity: .75; }

/* headings become cyan tags */
.stApp h3, .stApp h4 { display: inline-block; background: #4ECDC4; border: 3px solid #000;
  box-shadow: 4px 4px 0 #000; padding: .25rem .8rem; margin: 1rem 0 .6rem; font-weight: 700; }
.stApp h5 { font-weight: 700; }

/* tabs */
.stApp [role="tablist"] { gap: 14px; padding: 0 8px 12px 0; background: transparent;
  border-bottom: 0 !important; box-shadow: none !important; }
.stApp div:has(> [role="tablist"]) { border-bottom: 0 !important; box-shadow: none !important; }
.stApp [data-testid="stTab"] { background: #fff; border: 3px solid #000; border-radius: 0;
  box-shadow: 4px 4px 0 #000; height: auto; padding: .5rem 1.1rem; }
.stApp [data-testid="stTab"] p { font-weight: 700; }
.stApp [data-testid="stTab"][aria-selected="true"] { background: #FFE66D; }
.react-aria-SelectionIndicator { display: none !important; }

/* form panel */
[data-testid="stForm"] { background: #fff; border: 4px solid #000; border-radius: 0;
  box-shadow: 8px 8px 0 #000; padding: 1.5rem; }

/* buttons */
.stApp button[data-testid^="stBaseButton"] { background: #4ECDC4; color: #000; border: 3px solid #000;
  border-radius: 0; box-shadow: 4px 4px 0 #000; font-weight: 700; padding: .5rem 1.3rem;
  transition: transform .08s, box-shadow .08s; }
.stApp button[data-testid="stBaseButton-primary"],
.stApp button[data-testid="stBaseButton-primaryFormSubmit"] { background: #FFE66D; }
.stApp button[data-testid^="stBaseButton"]:hover { transform: translate(-2px, -2px);
  box-shadow: 6px 6px 0 #000; border-color: #000; color: #000; }
.stApp button[data-testid^="stBaseButton"]:active { transform: translate(3px, 3px); box-shadow: 1px 1px 0 #000; }
.stApp button[data-testid^="stBaseButton"] p { font-weight: 700; color: #000; }

/* inputs (Streamlit's react-aria widgets) */
.stApp [data-testid="stSelectbox"] [role="group"],
.stApp [data-testid="stNumberInputContainer"] {
  border: 3px solid #000 !important; border-radius: 0 !important; background: #fff !important;
  box-shadow: 3px 3px 0 #000; }
.stApp [data-testid="stNumberInputContainer"] input,
.stApp [data-testid="stSelectbox"] input { border-radius: 0 !important; font-weight: 500; }
.stApp [data-testid="stNumberInputContainer"] button { border-radius: 0 !important; box-shadow: none !important;
  border: 0 !important; border-left: 3px solid #000 !important; background: #FFE66D !important; transform: none !important; }
.stApp [data-testid="stSlider"] div[data-rac][style*="position: absolute"] {
  border-radius: 0 !important; background: #FF6B6B !important; border: 3px solid #000 !important;
  width: 22px !important; height: 22px !important; box-shadow: 2px 2px 0 #000; }
.stApp [data-testid="stStyledFullRowBox"] { border-radius: 0; }
.stApp [data-testid="stFileUploaderDropzone"] { border: 3px dashed #000; border-radius: 0; background: #fff; }

/* tables, images, alerts */
.stApp [data-testid="stDataFrame"] { border: 3px solid #000; box-shadow: 5px 5px 0 #000; }
.stApp [data-testid="stImage"] img { border: 3px solid #000; box-shadow: 5px 5px 0 #000; }
.stApp [data-testid="stAlert"] { border: 3px solid #000; border-radius: 0; box-shadow: 4px 4px 0 #000; }
.stApp hr { border: 0; border-top: 4px solid #000; opacity: 1; }

/* custom components */
.nb-title { background: #FFE66D; border: 4px solid #000; box-shadow: 8px 8px 0 #000;
  padding: 1.2rem 1.6rem; margin-bottom: 1.6rem; }
.nb-title h1 { margin: 0; font-size: 2.3rem; font-weight: 700; letter-spacing: -.02em; }
.nb-title p { margin: .4rem 0 .8rem; font-size: 1.02rem; }
.nb-card { background: #fff; border: 4px solid #000; box-shadow: 6px 6px 0 #000; padding: 1rem 1.2rem; }
.nb-label { font-size: .92rem; font-weight: 500; }
.nb-big { font-size: 2.4rem; font-weight: 700; line-height: 1.1; margin: .15rem 0 .5rem; }
.nb-badge { display: inline-block; border: 3px solid #000; padding: .1rem .7rem; font-weight: 700;
  margin: 0 .4rem .4rem 0; font-size: .95rem; color: #000; }
.nb-bar { height: 20px; border: 3px solid #000; background: #fff; margin-top: .7rem; }
.nb-bar > div { height: 100%; border-right: 3px solid #000; }
</style>
"""


def badge(text, color):
    return f'<span class="nb-badge" style="background:{color}">{text}</span>'


def card(label, big, color="#fff", extra=""):
    return (f'<div class="nb-card" style="background:{color}"><div class="nb-label">{label}</div>'
            f'<div class="nb-big">{big}</div>{extra}</div>')


def risk_card(label, p, level, color_override=None):
    color = LEVEL_COLORS[level]
    bar = (f'<div class="nb-bar"><div style="width:{max(p * 100, 3):.0f}%; background:{color}"></div></div>')
    return (f'<div class="nb-card"><div class="nb-label">{label}</div>'
            f'<div class="nb-big">{p:.0%}</div>{badge(level + " risk", color)}{bar}</div>')


# ------------------------------------------------------------------ charts
def nb_fig(w=5.2, h=3.6):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("#fff")
    ax.set_facecolor("#fff")
    for s in ax.spines.values():
        s.set_linewidth(2.5)
        s.set_color("#000")
    ax.tick_params(width=2, colors="#000", labelsize=9)
    return fig, ax


def nb_bar(series, color, title, horizontal=False, pct=True, h=3.4):
    fig, ax = nb_fig(h=h)
    labels = [str(i) for i in series.index]
    vals = series.values * (100 if pct else 1)
    if horizontal:
        bars = ax.barh(labels, vals, color=color, edgecolor="#000", linewidth=2.5)
        ax.set_xlabel("Dropout rate (%)" if pct else "")
    else:
        bars = ax.bar(labels, vals, color=color, edgecolor="#000", linewidth=2.5)
        ax.set_ylabel("Dropout rate (%)" if pct else "")
        plt.setp(ax.get_xticklabels(), rotation=25 if len(labels) > 4 else 0, ha="right" if len(labels) > 4 else "center")
    for b, v in zip(bars, vals):
        if horizontal:
            ax.text(b.get_width() + 0.4, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=8, fontweight="bold")
        else:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{v:.0f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_title(title, fontweight="bold", fontsize=11, loc="left")
    ax.set_xlim(0, vals.max() * 1.15) if horizontal else ax.set_ylim(0, vals.max() * 1.15)
    plt.tight_layout()
    return fig


CONFUSION_CMAP = LinearSegmentedColormap.from_list("nb", ["#FFFFFF", CYAN])
