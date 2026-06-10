
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px



# ------------------------------------
# Load Data
# ------------------------------------

df = pd.read_csv("asteroids_data.csv")

print("Rows:", len(df))
print("Columns:", len(df.columns))

# ------------------------------------
# Plotly Theme
# ------------------------------------

px.defaults.template = "plotly_dark"

# ------------------------------------
# Average Diameter
# ------------------------------------

df["diameter_avg"] = (
    df["diameter_min_m"] +
    df["diameter_max_m"]
) / 2

# ------------------------------------
# Orbit Class Names
# ------------------------------------

orbit_names = {
    "APO": "Apollo (Crosses Earth)",
    "AMO": "Amor (Approaches Earth)",
    "ATE": "Aten (Mostly Inside Earth Orbit)",
    "IEO": "Atira (Inside Earth Orbit)",
    "MCA": "Mars Crosser"
}

df["orbit_class_name"] = (
    df["orbit_class_type"]
    .map(orbit_names)
    .fillna(df["orbit_class_type"])
)

# ------------------------------------
# Basic Information
# ------------------------------------

print(df.head())

# ------------------------------------
# Chart 1
# Hazardous vs Non-Hazardous
# ------------------------------------

hazard_counts = (
    df["potentially_hazardous"]
    .value_counts()
    .reset_index()
)

hazard_counts.columns = ["Hazardous", "Count"]

fig = px.pie(
    hazard_counts,
    names="Hazardous",
    values="Count",
    title="Hazardous vs Non-Hazardous Asteroids"
)

fig.show()

# ------------------------------------
# Chart 2
# Diameter Distribution
# ------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    df["diameter_avg"],
    bins=30
)

plt.title("Asteroid Diameter Distribution")
plt.xlabel("Average Diameter (m)")
plt.ylabel("Count")

plt.tight_layout()
plt.show()

# ------------------------------------
# Chart 3
# Top 15 Largest Asteroids
# ------------------------------------

largest = (
    df.sort_values("diameter_avg", ascending=False)
      .head(15)
)

fig = px.bar(
    largest,
    x="diameter_avg",
    y="name",
    orientation="h",
    title="Top 15 Largest Asteroids",
    labels={
        "diameter_avg": "Average Diameter (m)",
        "name": "Asteroid"
    }
)

fig.show()

# ------------------------------------
# Chart 4
# Orbit Class Distribution
# ------------------------------------

orbit_counts = (
    df["orbit_class_name"]
    .value_counts()
    .reset_index()
)

orbit_counts.columns = ["Orbit Class", "Count"]

fig = px.bar(
    orbit_counts,
    x="Count",
    y="Orbit Class",
    orientation="h",
    title="Distribution of Asteroid Orbit Classes"
)

fig.show()

# ------------------------------------
# Chart 5
# Diameter vs Magnitude
# ------------------------------------

fig = px.scatter(
    df,
    x="diameter_avg",
    y="magnitude",
    color="potentially_hazardous",
    hover_data=[
        "name",
        "orbit_class_name",
        "orbital_period"
    ],
    title="Diameter vs Magnitude"
)

fig.show()

# ------------------------------------
# Chart 6
# Orbital Period Distribution
# ------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    df["orbital_period"],
    bins=30
)

plt.title("Orbital Period Distribution")
plt.xlabel("Orbital Period (Days)")
plt.ylabel("Count")

plt.tight_layout()
plt.show()

# ------------------------------------
# Chart 7
# Hazardous Percentage by Orbit Class
# ------------------------------------

orbit_stats = (
    df.groupby("orbit_class_name")["potentially_hazardous"]
      .mean()
      .sort_values(ascending=False)
      * 100
)

orbit_df = orbit_stats.reset_index()

orbit_df.columns = [
    "Orbit Class",
    "Hazardous Percentage"
]

fig = px.bar(
    orbit_df,
    x="Hazardous Percentage",
    y="Orbit Class",
    orientation="h",
    title="Percentage of Hazardous Asteroids by Orbit Class"
)

fig.show()

# ------------------------------------
# Chart 8
# Top 10 Most Observed Asteroids
# ------------------------------------

top_obs = (
    df.sort_values(
        "observations_used",
        ascending=False
    )
    .head(10)
)

fig = px.bar(
    top_obs,
    x="observations_used",
    y="name",
    orientation="h",
    title="Top 10 Most Observed Asteroids",
    labels={
        "observations_used": "Observations Used",
        "name": "Asteroid"
    }
)

fig.show()

# ------------------------------------
# Chart 9
# Correlation Heatmap
# ------------------------------------

heatmap_df = df[[
    "diameter_avg",
    "magnitude",
    "eccentricity",
    "semi_major_axis",
    "inclination",
    "orbital_period",
    "data_arc_days",
    "observations_used"
]].copy()

heatmap_df.columns = [
    "Diameter",
    "Magnitude",
    "Eccentricity",
    "Orbit Size",
    "Inclination",
    "Orbital Period",
    "Observation Days",
    "Observations Used"
]

corr = heatmap_df.corr()

fig = px.imshow(
    corr,
    text_auto=".2f",
    title="Correlation Between Asteroid Characteristics"
)

fig.show()

