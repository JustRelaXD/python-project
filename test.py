import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
from matplotlib.patches import Patch

# -------------------------
# Setup
# -------------------------

PALETTE = ["#5B8DB8", "#E07B54", "#6AAF8C", "#C47BB5", "#D4A843", "#7B9E87"]
HAZARD_COLORS = {"True": "#E07B54", "False": "#5B8DB8"}

sns.set_theme(style="ticks", palette=PALETTE)
plt.rcParams.update({
    "figure.facecolor": "#FAFAFA",
    "axes.facecolor":   "#FAFAFA",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.color":       "#E0E0E0",
    "grid.linewidth":   0.6,
    "axes.titlesize":   14,
    "axes.titleweight": "bold",
    "axes.labelsize":   11,
})

# -------------------------
# Load data
# -------------------------

df = pd.read_csv("asteroids_data.csv")
df["diameter_avg"] = (df["diameter_min_m"] + df["diameter_max_m"]) / 2
df["hazardous_label"] = df["potentially_hazardous"].astype(str)

orbit_names = {
    "APO": "Apollo (Earth-crossing)",
    "AMO": "Amor (Earth-approaching)",
    "ATE": "Aten (Inside Earth orbit)",
    "IEO": "Atira (Inside Earth orbit)",
    "MCA": "Mars Crosser",
}
df["orbit_class_name"] = df["orbit_class_type"].map(orbit_names).fillna(df["orbit_class_type"])

print(f"Loaded {len(df):,} asteroids")

# -------------------------
# Chart 1 – Hazardous vs Non-Hazardous (donut)
# -------------------------

counts = df["potentially_hazardous"].value_counts()
sizes  = [counts.get(False, 0), counts.get(True, 0)]

fig, ax = plt.subplots(figsize=(6, 5))
ax.pie(
    sizes,
    labels=["Non-hazardous", "Potentially hazardous"],
    colors=["#5B8DB8", "#E07B54"],
    autopct="%1.1f%%",
    startangle=90,
    pctdistance=0.75,
    wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
)
ax.set_title("Hazardous vs Non-Hazardous Asteroids")
plt.tight_layout()
plt.show()

# -------------------------
# Chart 2 – Diameter distribution
# -------------------------

fig, ax = plt.subplots(figsize=(8, 5))
sns.kdeplot(x=df["diameter_avg"].dropna(), fill=True, ax=ax)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f} m"))
ax.set_title("Asteroid Diameter Distribution")
ax.set_xlabel("Average Diameter (m, log scale)")
ax.set_ylabel("Density")
plt.tight_layout()
plt.show()

# -------------------------
# Chart 3 – Top 15 largest asteroids
# -------------------------

largest = df.nlargest(15, "diameter_avg")
bar_colors = [HAZARD_COLORS[h] for h in largest["hazardous_label"]]

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(largest["name"], largest["diameter_avg"], color=bar_colors, edgecolor="white", height=0.65)
ax.invert_yaxis()
ax.set_xlabel("Average Diameter (m)")
ax.set_title("Top 15 Largest Asteroids")
ax.legend(handles=[
    Patch(facecolor="#E07B54", label="Potentially hazardous"),
    Patch(facecolor="#5B8DB8", label="Non-hazardous"),
], fontsize=9, frameon=False)
plt.tight_layout()
plt.show()

# -------------------------
# Chart 4 – Orbit class distribution
# -------------------------

fig, ax = plt.subplots(figsize=(9, 5))
sns.countplot(data=df, y="orbit_class_name", order=df["orbit_class_name"].value_counts().index, palette=PALETTE, edgecolor="white", ax=ax)
ax.set_title("Distribution of Asteroid Orbit Classes")
ax.set_xlabel("Number of Asteroids")
ax.set_ylabel("")
plt.tight_layout()
plt.show()

# -------------------------
# Chart 5 – Diameter vs Magnitude (hexbin density)
# -------------------------

fig, ax = plt.subplots(figsize=(8, 6))
hb = ax.hexbin(df["diameter_avg"], df["magnitude"], gridsize=35, cmap="Blues", mincnt=1)
ax.set_xscale("log")
fig.colorbar(hb, label="Number of Asteroids")
ax.set_title("Diameter vs Absolute Magnitude")
ax.set_xlabel("Average Diameter (m, log scale)")
ax.set_ylabel("Absolute Magnitude (H)")
plt.tight_layout()
plt.show()

# -------------------------
# Chart 6 – Orbital period distribution
# -------------------------

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df["orbital_period"].dropna(), bins=40, color="#6AAF8C", edgecolor="white")
ax.set_title("Orbital Period Distribution")
ax.set_xlabel("Orbital Period (days)")
ax.set_ylabel("Count")
plt.tight_layout()
plt.show()

# -------------------------
# Chart 7 – % hazardous by orbit class
# -------------------------

orbit_stats = df.groupby("orbit_class_name")["potentially_hazardous"].mean().sort_values(ascending=False) * 100

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(orbit_stats.index, orbit_stats.values, color=PALETTE[:len(orbit_stats)], edgecolor="white", height=0.6)
ax.invert_yaxis()
ax.set_xlabel("Potentially Hazardous (%)")
ax.set_title("Hazardous Rate by Orbit Class")
ax.xaxis.set_major_formatter(mticker.PercentFormatter())
ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
ax.set_xlim(0, orbit_stats.max() * 1.25)
plt.tight_layout()
plt.show()

# -------------------------
# Chart 8 – Top 10 most observed asteroids
# -------------------------

top_obs = df.nlargest(10, "observations_used")

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(top_obs["name"], top_obs["observations_used"], color="#C47BB5", edgecolor="white", height=0.6)
ax.invert_yaxis()
ax.set_xlabel("Observations Used")
ax.set_title("Top 10 Most Observed Asteroids")
plt.tight_layout()
plt.show()

# -------------------------
# Chart 9 – Correlation heatmap
# -------------------------

cols = ["diameter_avg", "magnitude", "eccentricity", "semi_major_axis",
        "inclination", "orbital_period", "data_arc_days", "observations_used"]
labels = ["Diameter", "Magnitude", "Eccentricity", "Orbit Size",
          "Inclination", "Orbital Period", "Obs. Days", "Obs. Used"]

corr = df[cols].rename(columns=dict(zip(cols, labels))).corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, linewidths=0.5, linecolor="white",
            square=True, cbar_kws={"shrink": 0.7}, ax=ax)
ax.set_title("Correlation Between Asteroid Characteristics")
plt.tight_layout()
plt.show()