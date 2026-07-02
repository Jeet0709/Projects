import tkinter as tk
from tkinter import ttk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import plotly.express as px
import webbrowser
import os
from pymongo import MongoClient
from datetime import datetime

# ─────────────────────────────────────────────
#  MONGODB
# ─────────────────────────────────────────────
client     = MongoClient("mongodb://localhost:27017/")
db         = client["city_stress_db"]
collection = db["cities"]

# ─────────────────────────────────────────────
#  DESIGN TOKENS
# ─────────────────────────────────────────────
BG         = "#0a0f1e"
SURFACE    = "#0f1729"
SURFACE2   = "#141e35"
BORDER     = "#1e2d4a"
ACCENT     = "#4f8ef7"
ACCENT2    = "#00d4aa"
ACCENT_RED = "#ff6b6b"
TEXT       = "#e2e8f4"
TEXT_MUTED = "#5a6a8a"
TEXT_DIM   = "#2a3a5a"
SIDEBAR_W  = 220

FONT_TITLE  = ("Segoe UI", 20, "bold")
FONT_HEADER = ("Segoe UI", 11, "bold")
FONT_BODY   = ("Segoe UI", 10)
FONT_SMALL  = ("Segoe UI", 8)
FONT_NUM    = ("Consolas", 14, "bold")

# Consistent figure size used by all charts — keeps graphs inside the window
CHART_H = 3.5

# ─────────────────────────────────────────────
#  DATA PREP
# ─────────────────────────────────────────────
df = pd.read_csv("city_day.csv")
df = df[["City", "AQI"]].dropna()
df = df.groupby("City").mean().reset_index()
df.rename(columns={"City": "city"}, inplace=True)

np.random.seed(42)
df["traffic"]     = np.random.randint(50, 100,      size=len(df))
df["population"]  = np.random.randint(10000, 30000, size=len(df))
df["temperature"] = np.random.randint(20, 40,       size=len(df))

COORDS = {
    "Delhi":     (28.61, 77.20), "Mumbai":    (19.07, 72.87),
    "Bangalore": (12.97, 77.59), "Chennai":   (13.08, 80.27),
    "Kolkata":   (22.57, 88.36), "Hyderabad": (17.38, 78.48),
    "Pune":      (18.52, 73.85), "Ahmedabad": (23.02, 72.57),
}
df["lat"] = df["city"].map(lambda x: COORDS.get(x, (None, None))[0])
df["lon"] = df["city"].map(lambda x: COORDS.get(x, (None, None))[1])

df_full     = df.copy()
df_map      = df_full.dropna(subset=["lat", "lon"]).copy()
STRESS_COLS = ["AQI", "traffic", "population", "temperature"]


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def _round_rect(canvas, x1, y1, x2, y2, r=12, **kw):
    pts = [
        x1+r, y1,   x2-r, y1,
        x2,   y1,   x2,   y1+r,
        x2,   y2-r, x2,   y2,
        x2-r, y2,   x1+r, y2,
        x1,   y2,   x1,   y2-r,
        x1,   y1+r, x1,   y1,
        x1+r, y1,
    ]
    return canvas.create_polygon(pts, smooth=True, **kw)


def _style_ax(ax, fig):
    """Apply shared dark-theme styling to any axes."""
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=BORDER, linestyle="--", linewidth=0.5, zorder=0)


def _embed_figure(fig):
    """Attach a matplotlib figure to display_frame then close it."""
    canvas = FigureCanvasTkAgg(fig, master=display_frame)
    canvas.draw()
    canvas.get_tk_widget().configure(bg=SURFACE, highlightthickness=0)
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=1, pady=1)
    plt.close(fig)


# ─────────────────────────────────────────────
#  CUSTOM WIDGETS
# ─────────────────────────────────────────────
class RoundButton(tk.Canvas):
    """Pill-shaped button with hover colour transition."""
    def __init__(self, parent, text, command, icon="", width=190, height=40,
                 bg=ACCENT, fg=TEXT, hover_bg=None, radius=10, **kw):
        super().__init__(parent, width=width, height=height,
                         bg=parent["bg"], highlightthickness=0, **kw)
        self._bg     = bg
        self._hover  = hover_bg or self._lighten(bg)
        self._fg     = fg
        self._label  = f"{icon}  {text}" if icon else text
        self._radius = radius
        self._btn_w  = width
        self._btn_h  = height
        self.after_idle(lambda: self._draw(self._bg))
        self.bind("<Enter>",       lambda e: self._draw(self._hover))
        self.bind("<Leave>",       lambda e: self._draw(self._bg))
        self.bind("<ButtonPress>", lambda e: (self._draw(self._bg), command()))

    @staticmethod
    def _lighten(hex_color):
        r = min(255, int(hex_color[1:3], 16) + 30)
        g = min(255, int(hex_color[3:5], 16) + 30)
        b = min(255, int(hex_color[5:7], 16) + 30)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _draw(self, color):
        self.delete("all")
        _round_rect(self, 2, 2, self._btn_w - 2, self._btn_h - 2,
                    r=self._radius, fill=color, outline="")
        self.create_text(self._btn_w // 2, self._btn_h // 2,
                         text=self._label, fill=self._fg,
                         font=FONT_HEADER, anchor="center")


class StatCard(tk.Frame):
    """Metric card with colour-band top strip."""
    def __init__(self, parent, title, icon, accent=ACCENT, width=160, **kw):
        super().__init__(parent, bg=SURFACE, width=width,
                         highlightbackground=BORDER, highlightthickness=1, **kw)
        self.pack_propagate(False)
        tk.Frame(self, bg=accent, height=3).pack(fill="x")
        inner = tk.Frame(self, bg=SURFACE, padx=16, pady=12)
        inner.pack(fill="both", expand=True)
        tk.Label(inner, text=f"{icon}  {title}",
                 bg=SURFACE, fg=TEXT_MUTED, font=FONT_SMALL).pack(anchor="w")
        self.val_lbl = tk.Label(inner, text="—",
                                bg=SURFACE, fg=accent, font=FONT_NUM)
        self.val_lbl.pack(anchor="w", pady=(4, 0))

    def set(self, value):
        self.val_lbl.config(text=str(value))


class Divider(tk.Frame):
    def __init__(self, parent, **kw):
        super().__init__(parent, bg=BORDER, height=1, **kw)


# ─────────────────────────────────────────────
#  TTK STYLE
# ─────────────────────────────────────────────
def apply_ttk_style():
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Treeview",
                    background=SURFACE, foreground=TEXT,
                    fieldbackground=SURFACE, rowheight=28,
                    font=FONT_BODY, borderwidth=0, relief="flat")
    style.configure("Treeview.Heading",
                    background=SURFACE2, foreground=ACCENT,
                    font=FONT_HEADER, borderwidth=0, relief="flat")
    style.map("Treeview",
              background=[("selected", ACCENT)],
              foreground=[("selected", "#ffffff")])
    style.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])


# ─────────────────────────────────────────────
#  ROOT WINDOW
# ─────────────────────────────────────────────
root = tk.Tk()
root.title("City Stress Analyzer  ·  PRO")
root.geometry("1280x760")
root.minsize(1100, 680)
root.configure(bg=BG)
apply_ttk_style()

status_var = tk.StringVar(value="No data computed yet")
time_var   = tk.StringVar(value="")


def update_time():
    time_var.set(datetime.now().strftime("%d %b %Y  %H:%M:%S"))
    root.after(1000, update_time)


# ─────────────────────────────────────────────
#  LAYOUT
# ─────────────────────────────────────────────
left_panel = tk.Frame(root, bg=SURFACE, width=SIDEBAR_W)
left_panel.pack(side="left", fill="y")
left_panel.pack_propagate(False)

right_panel = tk.Frame(root, bg=BG)
right_panel.pack(side="right", expand=True, fill="both")

# ── Sidebar logo ──
logo_frame = tk.Frame(left_panel, bg=BG, pady=22)
logo_frame.pack(fill="x")
tk.Label(logo_frame, text="◉  CityStress",
         bg=BG, fg=TEXT, font=("Segoe UI", 14, "bold")).pack()
tk.Label(logo_frame, text="Urban Analytics Platform",
         bg=BG, fg=TEXT_MUTED, font=FONT_SMALL).pack(pady=(2, 0))

Divider(left_panel).pack(fill="x")
tk.Label(left_panel, text="ACTIONS", bg=SURFACE,
         fg=TEXT_DIM, font=("Segoe UI", 7, "bold")).pack(anchor="w", padx=16, pady=(14, 4))

nav_buttons = [
    ("Compute Stress", "⚡", ACCENT,     lambda: compute_stress()),
    ("Data Table",     "☰", "#6366f1",  lambda: show_table()),
    ("Bar Chart",      "▦", "#ec4899",  lambda: plot_graph()),
    ("AQI vs Stress",  "⇄", "#22c55e",  lambda: plot_aqi_vs_stress()),
    ("Traffic",        "≡", "#06b6d4",  lambda: plot_traffic()),
    ("Population",     "◎", "#f59e0b",  lambda: plot_population()),
    ("Stacked View",   "▤", "#a855f7",  lambda: plot_stacked()),
    ("Insights",       "◈", "#f59e0b",  lambda: show_insights()),
]
for label, icon, colour, cmd in nav_buttons:
    RoundButton(left_panel, label, cmd, icon=icon,
                width=SIDEBAR_W - 20, height=40,
                bg=SURFACE2, fg=TEXT, hover_bg=colour,
                radius=8).pack(pady=4, padx=10)

Divider(left_panel).pack(fill="x", pady=10)
tk.Label(left_panel, text="DATABASE", bg=SURFACE,
         fg=TEXT_DIM, font=("Segoe UI", 7, "bold")).pack(anchor="w", padx=16, pady=(0, 4))
RoundButton(left_panel, "Load from MongoDB", lambda: load_from_mongodb(),
            icon="⟳", width=SIDEBAR_W - 20, height=40,
            bg=SURFACE2, fg=TEXT, hover_bg="#0f766e",
            radius=8).pack(padx=10, pady=4)

# Sidebar status footer
status_frame = tk.Frame(left_panel, bg=BG, padx=12, pady=14)
status_frame.pack(side="bottom", fill="x")
Divider(left_panel).pack(side="bottom", fill="x")
tk.Label(status_frame, text="STATUS", bg=BG,
         fg=TEXT_DIM, font=("Segoe UI", 7, "bold")).pack(anchor="w")
tk.Label(status_frame, textvariable=status_var, bg=BG,
         fg=ACCENT2, font=FONT_SMALL, wraplength=180, justify="left").pack(anchor="w", pady=(2, 4))
tk.Label(status_frame, textvariable=time_var,
         bg=BG, fg=TEXT_MUTED, font=FONT_SMALL).pack(anchor="w")

# ── Header bar ──
header_bar = tk.Frame(right_panel, bg=SURFACE, height=64)
header_bar.pack(fill="x")
header_bar.pack_propagate(False)
tk.Label(header_bar, text="Urban Stress Index Dashboard",
         bg=SURFACE, fg=TEXT, font=FONT_TITLE, padx=24).pack(side="left", pady=14)
tk.Label(header_bar, textvariable=time_var,
         bg=SURFACE, fg=TEXT_MUTED, font=FONT_BODY, padx=20).pack(side="right")
Divider(right_panel).pack(fill="x")

# ── KPI cards ──
kpi_outer = tk.Frame(right_panel, bg=BG, pady=12, padx=20)
kpi_outer.pack(fill="x")
card_top = StatCard(kpi_outer, "Most Stressed City",   "⚠", accent=ACCENT_RED, width=200)
card_avg = StatCard(kpi_outer, "Average Stress Index", "≈", accent=ACCENT,     width=200)
card_tot = StatCard(kpi_outer, "Cities Analysed",      "⊞", accent=ACCENT2,    width=200)
card_aqi = StatCard(kpi_outer, "Highest AQI",          "☁", accent="#f59e0b",  width=200)
for c in (card_top, card_avg, card_tot, card_aqi):
    c.pack(side="left", padx=(0, 12), ipady=2)

# ── Slider row ──
ctrl_row = tk.Frame(right_panel, bg=BG, padx=22)
ctrl_row.pack(fill="x", pady=(0, 4))
tk.Label(ctrl_row, text="Top N Cities to Display:",
         bg=BG, fg=TEXT_MUTED, font=FONT_BODY).pack(side="left")
slider_val = tk.IntVar(value=10)
tk.Scale(ctrl_row, from_=5, to=30, orient="horizontal",
         variable=slider_val, length=200,
         bg=BG, fg=TEXT, troughcolor=SURFACE2,
         highlightthickness=0, activebackground=ACCENT,
         sliderrelief="flat", bd=0,
         showvalue=False).pack(side="left", padx=10)
tk.Label(ctrl_row, textvariable=slider_val,
         bg=BG, fg=ACCENT, font=("Consolas", 11, "bold"), width=3).pack(side="left")

# ── Display area ──
display_outer = tk.Frame(right_panel, bg=BG, padx=22, pady=2)
display_outer.pack(expand=True, fill="both")
display_frame = tk.Frame(display_outer, bg=SURFACE,
                         highlightbackground=BORDER, highlightthickness=1)
display_frame.pack(expand=True, fill="both")

# ── Bottom status bar ──
bottom_bar = tk.Frame(right_panel, bg=SURFACE, height=26)
bottom_bar.pack(fill="x", side="bottom")
bottom_bar.pack_propagate(False)
tk.Label(bottom_bar, text="  City Stress Analyzer PRO  ·  v2.1",
         bg=SURFACE, fg=TEXT_DIM, font=FONT_SMALL).pack(side="left")
tk.Label(bottom_bar, text="Data: city_day.csv  |  DB: MongoDB  ",
         bg=SURFACE, fg=TEXT_DIM, font=FONT_SMALL).pack(side="right")


# ─────────────────────────────────────────────
#  DB FUNCTIONS
# ─────────────────────────────────────────────
def save_to_mongodb():
    collection.delete_many({})
    collection.insert_many(df_full.to_dict("records"))


def load_from_mongodb():
    global df_full, df_map
    data = list(collection.find({}, {"_id": 0}))
    if data:
        df_full = pd.DataFrame(data)
        df_map  = df_full.dropna(subset=["lat", "lon"]).copy()
        status_var.set("Loaded from MongoDB")
        update_kpi_cards()


# ─────────────────────────────────────────────
#  CORE LOGIC
# ─────────────────────────────────────────────
def compute_stress():
    global df_full, df_map
    data = df_full[STRESS_COLS]
    norm = (data - data.min()) / (data.max() - data.min())
    df_full["stress_index"] = (
        0.4 * norm["AQI"] +
        0.3 * norm["traffic"] +
        0.2 * norm["population"] +
        0.1 * norm["temperature"]
    )
    df_map = df_full.dropna(subset=["lat", "lon"]).copy()
    save_to_mongodb()
    update_kpi_cards()
    status_var.set("Stress index computed ✓")
    plot_graph()


def update_kpi_cards():
    if "stress_index" not in df_full.columns:
        return
    top = df_full.sort_values("stress_index", ascending=False).iloc[0]
    card_top.set(top["city"])
    card_avg.set(round(df_full["stress_index"].mean(), 3))
    card_tot.set(len(df_full))
    card_aqi.set(round(df_full["AQI"].max(), 1))


def clear_display():
    for w in display_frame.winfo_children():
        w.destroy()


# ─────────────────────────────────────────────
#  GUARD + PLACEHOLDER
# ─────────────────────────────────────────────
def _show_placeholder(msg=""):
    tk.Label(display_frame, text="◎\n\n" + msg,
             bg=SURFACE, fg=TEXT_DIM, font=("Segoe UI", 14),
             justify="center").pack(expand=True)


def _guard():
    """Clear display; show placeholder and return True if stress not computed."""
    clear_display()
    if "stress_index" not in df_full.columns:
        _show_placeholder("Run  ⚡ Compute Stress  first.")
        return True
    return False


# ─────────────────────────────────────────────
#  FEATURES
# ─────────────────────────────────────────────
def show_table():
    clear_display()
    cols      = list(df_full.columns)
    container = tk.Frame(display_frame, bg=SURFACE)
    container.pack(expand=True, fill="both", padx=1, pady=1)

    vsb = ttk.Scrollbar(container, orient="vertical")
    hsb = ttk.Scrollbar(container, orient="horizontal")
    vsb.pack(side="right",  fill="y")
    hsb.pack(side="bottom", fill="x")

    tree = ttk.Treeview(container, columns=cols, show="headings",
                        yscrollcommand=vsb.set, xscrollcommand=hsb.set)
    vsb.config(command=tree.yview)
    hsb.config(command=tree.xview)
    tree.pack(expand=True, fill="both")

    for col in cols:
        tree.heading(col, text=col.upper())
        tree.column(col, width=120, anchor="center")

    tree.tag_configure("even", background=SURFACE)
    tree.tag_configure("odd",  background=SURFACE2)

    for i, (_, row) in enumerate(df_full.iterrows()):
        vals = [f"{v:.3f}" if isinstance(v, float) else (str(v) if pd.notna(v) else "—")
                for v in row]
        tree.insert("", "end", values=vals, tags=("even" if i % 2 == 0 else "odd",))


def plot_graph():
    if _guard():
        return
    top_n = slider_val.get()
    top   = df_full.sort_values("stress_index", ascending=False).head(top_n)
    vals  = top["stress_index"].values
    x     = range(len(top))

    fig, ax = plt.subplots(figsize=(max(7, top_n * 0.55), CHART_H))
    _style_ax(ax, fig)

    colors = cm.RdYlGn_r(vals / vals.max())
    bars   = ax.bar(x, vals, color=colors, width=0.6, zorder=3, edgecolor="none")

    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.2f}", ha="center", va="bottom",
                color=TEXT_MUTED, fontsize=7, fontfamily="Consolas")

    ax.set_xticks(x)
    ax.set_xticklabels(top["city"], rotation=40, ha="right", fontsize=9, color=TEXT)
    ax.set_yticks([])
    ax.set_title(f"Top {top_n} Most Stressed Cities",
                 color=TEXT, fontsize=12, fontweight="bold", pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="x", colors=TEXT, length=0)
    fig.tight_layout(pad=1.2)
    _embed_figure(fig)


def plot_aqi_vs_stress():
    if _guard():
        return
    top_n = slider_val.get()
    top   = df_full.sort_values("stress_index", ascending=False).head(top_n)
    x     = np.arange(len(top))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(7, top_n * 0.55), CHART_H))
    _style_ax(ax, fig)

    ax.bar(x - width/2, top["AQI"],
           width, label="AQI", color=ACCENT, zorder=3, edgecolor="none")
    ax.bar(x + width/2, top["stress_index"] * 300,
           width, label="Stress (×300)", color=ACCENT2, zorder=3, edgecolor="none")

    ax.set_xticks(x)
    ax.set_xticklabels(top["city"], rotation=40, ha="right", fontsize=9, color=TEXT)
    ax.set_yticks([])
    ax.set_title(f"AQI vs Stress Index — Top {top_n} Cities",
                 color=TEXT, fontsize=12, fontweight="bold", pad=10)
    leg = ax.legend(fontsize=8, framealpha=0, labelcolor=TEXT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=1.2)
    _embed_figure(fig)


def plot_traffic():
    if _guard():
        return
    top_n = slider_val.get()
    top   = df_full.sort_values("traffic", ascending=False).head(top_n)
    x     = range(len(top))

    fig, ax = plt.subplots(figsize=(max(7, top_n * 0.55), CHART_H))
    _style_ax(ax, fig)

    vals   = top["traffic"].values
    colors = cm.cool(vals / vals.max())
    bars   = ax.bar(x, vals, color=colors, width=0.6, zorder=3, edgecolor="none")

    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(int(val)), ha="center", va="bottom",
                color=TEXT_MUTED, fontsize=7, fontfamily="Consolas")

    ax.set_xticks(x)
    ax.set_xticklabels(top["city"], rotation=40, ha="right", fontsize=9, color=TEXT)
    ax.set_yticks([])
    ax.set_title(f"Traffic Levels — Top {top_n} Cities",
                 color=TEXT, fontsize=12, fontweight="bold", pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=1.2)
    _embed_figure(fig)


def plot_population():
    if _guard():
        return
    top_n = slider_val.get()
    top   = df_full.sort_values("population", ascending=False).head(top_n)
    x     = range(len(top))

    fig, ax = plt.subplots(figsize=(max(7, top_n * 0.55), CHART_H))
    _style_ax(ax, fig)

    vals   = top["population"].values
    colors = cm.YlOrRd(vals / vals.max())
    bars   = ax.bar(x, vals, color=colors, width=0.6, zorder=3, edgecolor="none")

    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f"{int(val):,}", ha="center", va="bottom",
                color=TEXT_MUTED, fontsize=6.5, fontfamily="Consolas")

    ax.set_xticks(x)
    ax.set_xticklabels(top["city"], rotation=40, ha="right", fontsize=9, color=TEXT)
    ax.set_yticks([])
    ax.set_title(f"Population — Top {top_n} Cities",
                 color=TEXT, fontsize=12, fontweight="bold", pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=1.2)
    _embed_figure(fig)


def plot_stacked():
    if _guard():
        return
    top_n = slider_val.get()
    top   = df_full.sort_values("stress_index", ascending=False).head(top_n)
    x     = range(len(top))

    # Normalise all four factors to 0-100 for a fair stacked comparison
    data  = top[STRESS_COLS].copy()
    normed = (data - data.min()) / (data.max() - data.min()) * 100

    fig, ax = plt.subplots(figsize=(max(7, top_n * 0.55), CHART_H))
    _style_ax(ax, fig)

    colours = [ACCENT_RED, "#f97316", ACCENT, ACCENT2]
    bottom  = np.zeros(len(top))
    for col, colour in zip(STRESS_COLS, colours):
        vals = normed[col].values
        ax.bar(x, vals, bottom=bottom, color=colour,
               width=0.6, label=col.replace("_", " ").title(),
               zorder=3, edgecolor="none")
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(top["city"], rotation=40, ha="right", fontsize=9, color=TEXT)
    ax.set_yticks([])
    ax.set_title(f"Stress Factor Breakdown — Top {top_n} Cities",
                 color=TEXT, fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=8, framealpha=0, labelcolor=TEXT,
              loc="upper right", ncol=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=1.2)
    _embed_figure(fig)


def show_insights():
    if _guard():
        return
    frame = tk.Frame(display_frame, bg=SURFACE, padx=30, pady=20)
    frame.pack(expand=True, fill="both")
    tk.Label(frame, text="Top 5 Most Stressed Cities",
             bg=SURFACE, fg=TEXT, font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(0, 16))

    top5          = df_full.sort_values("stress_index", ascending=False).head(5)
    max_si        = top5["stress_index"].max()
    badge_palette = [ACCENT_RED, "#f97316", "#f59e0b", ACCENT, ACCENT2]

    for rank, (_, row) in enumerate(top5.iterrows(), 1):
        row_frame = tk.Frame(frame, bg=SURFACE2,
                             highlightbackground=BORDER, highlightthickness=1)
        row_frame.pack(fill="x", pady=4, ipady=8)
        colour = badge_palette[rank - 1]

        tk.Label(row_frame, text=f" #{rank} ", bg=colour, fg="white",
                 font=("Consolas", 11, "bold"), padx=6).pack(side="left", padx=(10, 12))
        tk.Label(row_frame, text=row["city"], bg=SURFACE2, fg=TEXT,
                 font=("Segoe UI", 11, "bold"), width=14, anchor="w").pack(side="left")

        bar_outer = tk.Frame(row_frame, bg=TEXT_DIM, height=8, width=200)
        bar_outer.pack(side="left", padx=12)
        bar_outer.pack_propagate(False)
        tk.Frame(bar_outer, bg=colour,
                 width=int(200 * row["stress_index"] / max_si),
                 height=8).place(x=0, y=0)

        tk.Label(row_frame,
                 text=(f"SI: {row['stress_index']:.3f}  |  AQI: {int(row['AQI'])}  |  "
                       f"Temp: {int(row['temperature'])}°C  |  Traffic: {int(row['traffic'])}"),
                 bg=SURFACE2, fg=TEXT_MUTED, font=FONT_SMALL).pack(side="left", padx=10)


# ─────────────────────────────────────────────
#  START
# ─────────────────────────────────────────────
clear_display()
_show_placeholder("Welcome!  Click  ⚡ Compute Stress  to begin.")
update_time()

root.mainloop()