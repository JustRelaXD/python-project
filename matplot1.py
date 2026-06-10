import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid")
# -------------------------
# Load Data
# -------------------------

df = pd.read_csv("asteroids_data.csv")

print("Rows:", len(df))
print("Columns:", len(df.columns))

# Average diameter

df["diameter_avg"] = (
    df["diameter_min_m"] +
    df["diameter_max_m"]
) / 2

# Orbit class names

orbit_names = {
    "APO": "Apollo\n(Crossing Earth)",
    "AMO": "Amor\n(Approach Earth)",
    "ATE": "Aten\n(Mostly Inside Earth orbit)",
    "IEO": "Atira\n(Inside Earth Orbit)",
    "MCA": "Mars Crosser"
}

df["orbit_class_name"] = (
    df["orbit_class_type"]
    .map(orbit_names)
    .fillna(df["orbit_class_type"])
)

# -------------------------
# Basic Information
# -------------------------

print(df.head())

# -------------------------
# Chart 1
# Hazardous vs Non-Hazardous
# -------------------------

plt.figure(figsize=(6,6))

df["potentially_hazardous"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)

plt.title("Hazardous vs Non-Hazardous Asteroids")
plt.ylabel("")
plt.show()

# -------------------------
# Chart 2
# Diameter Distribution
# -------------------------

plt.figure(figsize=(8,5))

sns.histplot(
    df["diameter_avg"],
    bins=30
)

plt.title("Asteroid Diameter Distribution")
plt.xlabel("Average Diameter (m)")
plt.ylabel("Count")
plt.show()

# -------------------------
# Chart 3
# Top 15 Largest Asteroids
# -------------------------

largest = (
    df.sort_values(
        "diameter_avg",
        ascending=False
    )
    .head(15)
)

plt.figure(figsize=(10,6))

sns.barplot(
    data=largest,
    x="diameter_avg",
    y="name"
)

plt.title("Top 15 Largest Asteroids")
plt.xlabel("Diameter (m)")
plt.ylabel("Asteroid")
plt.show()

# -------------------------
# Chart 4
# Orbit Class Distribution
# -------------------------

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    y="orbit_class_name",
    order=df["orbit_class_name"].value_counts().index
)

plt.title("Distribution of Asteroid Orbit Classes")
plt.xlabel("Number of Asteroids")
plt.ylabel("Orbit Class")

plt.tight_layout()
plt.show()

# -------------------------
# Chart 5
# Diameter vs Magnitude
# -------------------------

plt.figure(figsize=(8,6))

sns.scatterplot(
    data=df,
    x="diameter_avg",
    y="magnitude",
    hue="potentially_hazardous"
)

plt.title("Diameter vs Magnitude")
plt.show()

# -------------------------
# Chart 6
# Orbital Period Distribution
# -------------------------

plt.figure(figsize=(8,5))

sns.histplot(
    df["orbital_period"],
    bins=30
)

plt.title("Orbital Period Distribution")
plt.xlabel("Days")
plt.ylabel("Count")
plt.show()

# -------------------------
# Chart 7
# Percentage of Hazardous Asteroids by Orbit Class
# -------------------------

orbit_stats = (
    df.groupby("orbit_class_name")["potentially_hazardous"]
    .mean()
    .sort_values(ascending=False)
    * 100
)

plt.figure(figsize=(8,5))

sns.barplot(
    x=orbit_stats.values,
    y=orbit_stats.index
)

plt.title("Percentage of Hazardous Asteroids by Orbit Class")
plt.xlabel("Hazardous (%)")
plt.ylabel("Orbit Class")

plt.tight_layout()
plt.show()

# -------------------------
# Chart 8
# Top 10 Most Observed Asteroids
# -------------------------

top_obs = (
    df.sort_values("observations_used", ascending=False)
      .head(10)
)

plt.figure(figsize=(10,6))

sns.barplot(
    data=top_obs,
    x="observations_used",
    y="name"
)

plt.title("Top 10 Most Observed Asteroids")
plt.xlabel("Observations Used")
plt.ylabel("Asteroid")

plt.tight_layout()
plt.show()

# -------------------------
# Chart 9
# Correlation Heatmap
# -------------------------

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

plt.figure(figsize=(10, 8))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Between Asteroid Characteristics")

plt.tight_layout()
plt.show()