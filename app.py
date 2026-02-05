import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# -------------------------
# Load data
# -------------------------
df = pd.read_csv("viz_data.csv")

# -------------------------
# Colorblind toggle + palettes
# -------------------------
st.sidebar.header("Accessibility")
COLORBLIND_MODE = st.sidebar.toggle("Colorblind-friendly mode", value=False)

# Okabe-Ito (colorblind-safe) palette
OKABE_ITO = {
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "bluishgreen": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddishpurple": "#CC79A7",
    "black": "#000000",
}

# -------------------------
# Fixed ordering + fixed colors
# -------------------------
SEV_ORDER = ["Severe", "Non-Severe"]

# Severity colors: switch based on toggle
if COLORBLIND_MODE:
    # Avoid red/green. Use vermillion vs blue (high contrast, colorblind-safe).
    SEV_COLORS = {"Severe": OKABE_ITO["vermillion"], "Non-Severe": OKABE_ITO["blue"]}
else:
    SEV_COLORS = {"Severe": "#d62728", "Non-Severe": "#2ca02c"}  # red / green

WEEKDAY_ORDER = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
if "weekday_label" in df.columns:
    df["weekday_label"] = pd.Categorical(df["weekday_label"], categories=WEEKDAY_ORDER, ordered=True)

TIMEBIN_ORDER = ["Morning", "Afternoon", "Evening", "Night"]
if "time_bin" in df.columns:
    df["time_bin"] = pd.Categorical(df["time_bin"], categories=TIMEBIN_ORDER, ordered=True)

# Keep year sorted nicely
if "year" in df.columns:
    try:
        df["year"] = df["year"].astype(int)
    except Exception:
        pass

# -------------------------
# App
# -------------------------
st.title("Traffic Accidents 2018–2023")

FACTORS = [
    "weather_group",
    "lighting_group",
    "road_group",
    "day_night_label",
    "weekday_label",
    "time_bin",
    "accident_type_group",
]

FACTOR_LABELS = {
    "weather_group": "Weather",
    "lighting_group": "Lighting",
    "road_group": "Road type",
    "day_night_label": "Day / Night",
    "weekday_label": "Weekday",
    "time_bin": "Time of day",
    "accident_type_group": "Accident type",
}

# =========================================================
# V1 – Severe rate over years BY CATEGORY within a chosen factor
#      (shows ALL categories) + colorblind-aware line colors
# =========================================================
st.header("V1 – Severe accident rate over years by category (choose a factor)")

factor_v1 = st.selectbox(
    "Choose factor (V1)",
    FACTORS,
    index=0,
    key="v1_factor",
    format_func=lambda f: f"{FACTOR_LABELS.get(f, f)} ({f})"
)

show_counts = st.checkbox("Show total count in legend", value=False, key="v1_show_counts_all")

# Compute totals + severe per (year, category)
grp = ["year", factor_v1]

tot = df.groupby(grp).size().rename("total").reset_index()
sev = (
    df[df["severity_bin"] == "Severe"]
      .groupby(grp).size().rename("severe").reset_index()
)

tab = tot.merge(sev, on=grp, how="left").fillna({"severe": 0})
tab["severe_rate"] = (tab["severe"] / tab["total"]) * 100

# Pivot: rows=year, cols=category
pivot = tab.pivot_table(index="year", columns=factor_v1, values="severe_rate", aggfunc="mean").sort_index()

# Overall totals per category (for optional legend counts + stable ordering)
overall_totals = tab.groupby(factor_v1)["total"].sum().sort_values(ascending=False)

# Reorder columns for known ordered factors; otherwise order by total accidents (desc)
if factor_v1 == "weekday_label":
    ordered_cols = [c for c in WEEKDAY_ORDER if c in pivot.columns]
    pivot = pivot[ordered_cols]
elif factor_v1 == "time_bin":
    ordered_cols = [c for c in TIMEBIN_ORDER if c in pivot.columns]
    pivot = pivot[ordered_cols]
else:
    cols_by_total = [c for c in overall_totals.index.tolist() if c in pivot.columns]
    pivot = pivot[cols_by_total]

# Choose color cycle based on colorblind mode
if COLORBLIND_MODE:
    # Use Okabe-Ito palette (skip yellow for visibility on white; still enough distinct colors)
    line_colors = [
        OKABE_ITO["blue"],
        OKABE_ITO["vermillion"],
        OKABE_ITO["skyblue"],
        OKABE_ITO["orange"],
        OKABE_ITO["bluishgreen"],
        OKABE_ITO["reddishpurple"],
        OKABE_ITO["black"],
    ]
else:
    line_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["#1f77b4"])

fig, ax = plt.subplots(figsize=(10, 5))

years = pivot.index.values
for i, cat in enumerate(pivot.columns):
    color = line_colors[i % len(line_colors)]
    label = str(cat)
    if show_counts:
        label = f"{label} (n={int(overall_totals.get(cat, 0))})"
    ax.plot(
        years,
        pivot[cat].values,
        marker="o",
        linewidth=1.6,
        label=label,
        color=color
    )

ax.set_title(f"Severe accident rate by year — {FACTOR_LABELS.get(factor_v1, factor_v1)} categories")
ax.set_xlabel("Year")
ax.set_ylabel("Severe rate (%)")

ymax = float(np.nanmax(pivot.values)) if np.isfinite(pivot.values).any() else 0.0
ax.set_ylim(0, max(5, ymax * 1.15))

ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

# Legend outside (can be large if many categories)
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Category", fontsize=8)

plt.tight_layout()
st.pyplot(fig)

# =========================================================
# V2 – Ranked Severe rate across ALL factors
# =========================================================
st.header("V2 – Ranked Severe rate (across ALL factors)")

use_year_filter = st.checkbox("Filter by year", value=True)

df_use = df.copy()

year_v2 = None
if use_year_filter and "year" in df_use.columns:
    years = sorted(df_use["year"].dropna().unique().tolist())
    if years:
        year_v2 = st.selectbox("Year", years, index=len(years) - 1)
        df_use = df_use[df_use["year"] == year_v2]

rows = []
for factor in FACTORS:
    total = df_use.groupby(factor).size().rename("total")
    severe = (
        df_use[df_use["severity_bin"] == "Severe"]
        .groupby(factor)
        .size()
        .rename("severe")
    )

    tab = pd.concat([total, severe], axis=1).fillna(0)
    tab["severe_rate"] = (tab["severe"] / tab["total"]) * 100
    tab = tab.reset_index().rename(columns={factor: "category"})
    tab["factor"] = factor
    rows.append(tab[["factor", "category", "total", "severe", "severe_rate"]])

rank = pd.concat(rows, ignore_index=True)
rank = rank.sort_values("severe_rate", ascending=False)
rank["label"] = rank["category"].astype(str)

# Stable factor colors across years (factor -> fixed color)
if COLORBLIND_MODE:
    # Assign distinct Okabe-Ito colors (avoid yellow for readability on white)
    cb_cycle = [
        OKABE_ITO["blue"],
        OKABE_ITO["vermillion"],
        OKABE_ITO["skyblue"],
        OKABE_ITO["orange"],
        OKABE_ITO["bluishgreen"],
        OKABE_ITO["reddishpurple"],
        OKABE_ITO["black"],
    ]
    factor_to_color = {f: cb_cycle[i % len(cb_cycle)] for i, f in enumerate(FACTORS)}
else:
    cmap = plt.cm.tab10
    factor_to_color = {f: cmap(i % 10) for i, f in enumerate(FACTORS)}

bar_colors = [factor_to_color.get(f, list(factor_to_color.values())[0]) for f in rank["factor"]]

fig_h = max(4, 0.28 * len(rank))
fig, ax = plt.subplots(figsize=(11, fig_h))

y = np.arange(len(rank))
ax.barh(y, rank["severe_rate"].values, color=bar_colors)

ax.set_yticks(y)
ax.set_yticklabels(rank["label"].tolist())
ax.set_xlabel("Severe rate (%)")

title_year = f" ({year_v2})" if year_v2 is not None else ""
ax.set_title(f"Ranked Severe rate across ALL factors{title_year}")

for i, val in enumerate(rank["severe_rate"].values):
    ax.text(val + 0.2, i, f"{val:.1f}%", va="center", fontsize=8)

handles = [plt.Line2D([0], [0], color=factor_to_color[f], lw=6) for f in FACTORS]
ax.legend(handles, FACTORS, title="Factor", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()
st.pyplot(fig)

# =========================================================
# V3 – Severity split within each category (stacked %)
# =========================================================
st.header("V3 – Severity split within each category (stacked %)")

factor_v3 = st.selectbox("Choose factor (V3)", FACTORS, index=0)

fac_counts = (
    df.groupby([factor_v3, "severity_bin"])
      .size()
      .reset_index(name="count")
)

# Percent within each category value (sum over severity = 100)
fac_counts["percent"] = (
    fac_counts["count"] /
    fac_counts.groupby(factor_v3)["count"].transform("sum") * 100
)

pivot = (
    fac_counts.pivot(index=factor_v3, columns="severity_bin", values="percent")
              .fillna(0)
)

# Keep stable ordering for known categorical factors
if factor_v3 == "weekday_label":
    pivot = pivot.reindex(WEEKDAY_ORDER)
elif factor_v3 == "time_bin":
    pivot = pivot.reindex(TIMEBIN_ORDER)
else:
    pivot = pivot.sort_index()

x = np.arange(len(pivot))

fig, ax = plt.subplots(figsize=(8, 4))
bottom = np.zeros(len(pivot))

# stacked: Non-Severe then Severe
for sev in ["Non-Severe", "Severe"]:
    if sev in pivot.columns:
        ax.bar(x, pivot[sev].values, bottom=bottom, label=sev, color=SEV_COLORS.get(sev))
        bottom += pivot[sev].values

ax.set_xticks(x)
ax.set_xticklabels([str(v) for v in pivot.index], rotation=30, ha="right")
ax.set_ylabel("Percent within category (%)")
ax.set_title(f"Severity split within each {factor_v3} value")
ax.set_ylim(0, 100)
ax.legend()
plt.tight_layout()
st.pyplot(fig)

# =========================================================
# V4 – Heatmap: Severe rate by ANY two categorical factors
# =========================================================
st.header("V4 – Heatmap: Severe accident rate by two factors")

HEATMAP_FACTORS = {
    "Weekday": "weekday_label",
    "Time of day": "time_bin",
    "Weather": "weather_group",
    "Lighting": "lighting_group",
    "Road type": "road_group",
    "Day / Night": "day_night_label",
    "Accident type": "accident_type_group",
}

col1, col2 = st.columns(2)

with col1:
    y_label = st.selectbox("Y-axis", list(HEATMAP_FACTORS.keys()), index=0)

with col2:
    x_label = st.selectbox("X-axis", list(HEATMAP_FACTORS.keys()), index=1)

y_var = HEATMAP_FACTORS[y_label]
x_var = HEATMAP_FACTORS[x_label]

if y_var == x_var:
    st.warning("Please select two different factors.")
    st.stop()

cell = (
    df.groupby([y_var, x_var])
      .size()
      .reset_index(name="total")
)

cell_sev = (
    df[df["severity_bin"] == "Severe"]
    .groupby([y_var, x_var])
    .size()
    .reset_index(name="severe")
)

cell = cell.merge(cell_sev, on=[y_var, x_var], how="left").fillna({"severe": 0})
cell["severe_rate"] = (cell["severe"] / cell["total"]) * 100

heat = cell.pivot(index=y_var, columns=x_var, values="severe_rate")
counts = cell.pivot(index=y_var, columns=x_var, values="total")

# Respect known orderings
if y_var == "weekday_label":
    heat = heat.reindex(WEEKDAY_ORDER)
    counts = counts.reindex(WEEKDAY_ORDER)
elif y_var == "time_bin":
    heat = heat.reindex(TIMEBIN_ORDER)
    counts = counts.reindex(TIMEBIN_ORDER)

if x_var == "weekday_label":
    heat = heat.reindex(columns=WEEKDAY_ORDER)
    counts = counts.reindex(columns=WEEKDAY_ORDER)
elif x_var == "time_bin":
    heat = heat.reindex(columns=TIMEBIN_ORDER)
    counts = counts.reindex(columns=TIMEBIN_ORDER)

show_counts_v4 = st.checkbox("Show counts in cells", value=True, key="v4_heat_counts_general")

# Lighter, lower-contrast colormap for readable black labels
base = plt.cm.Blues
colors = base(np.linspace(0.18, 0.62, 256))
light_blues = LinearSegmentedColormap.from_list("light_blues", colors)

vals = heat.values.astype(float)
vmin = np.nanpercentile(vals, 5) if np.isfinite(vals).any() else 0
vmax = np.nanpercentile(vals, 95) if np.isfinite(vals).any() else 1
if not np.isfinite(vmin):
    vmin = 0
if not np.isfinite(vmax) or vmax <= vmin:
    vmax = vmin + 1

fig, ax = plt.subplots(figsize=(9, 5))
im = ax.imshow(vals, aspect="auto", cmap=light_blues, vmin=vmin, vmax=vmax)

ax.set_xticks(np.arange(len(heat.columns)))
ax.set_xticklabels(heat.columns, rotation=30, ha="right")
ax.set_yticks(np.arange(len(heat.index)))
ax.set_yticklabels(heat.index)

ax.set_xlabel(x_label)
ax.set_ylabel(y_label)
ax.set_title("Severe accident rate (%)")

for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        rate = heat.iat[i, j]
        if pd.isna(rate):
            text = "—"
        else:
            if show_counts_v4:
                n = int(counts.iat[i, j]) if not pd.isna(counts.iat[i, j]) else 0
                text = f"{rate:.1f}%\n(n={n})"
            else:
                text = f"{rate:.1f}%"
        ax.text(j, i, text, ha="center", va="center", fontsize=8, color="black")

fig.colorbar(im, ax=ax, label="Severe rate (%)")
plt.tight_layout()
st.pyplot(fig)
