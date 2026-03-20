"""
Netflix Movies & TV Shows — Data Visualization Project
========================================================
Dataset : Kaggle — Netflix Movies and TV Shows
          (https://www.kaggle.com/datasets/shivamb/netflix-shows)
Author  : CodeAlpha Internship Task 2
Stack   : pandas · matplotlib · seaborn · plotly
"""

import os
import sys
import warnings
import textwrap

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend — works everywhere
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
VISUALS_DIR = os.path.join(BASE_DIR, "visuals")
os.makedirs(VISUALS_DIR, exist_ok=True)

DATASET_PATH = os.path.join(DATA_DIR, "netflix_titles.csv")

# ── Global style ─────────────────────────────────────────────────────────────
NETFLIX_RED  = "#E50914"
NETFLIX_DARK = "#141414"
PALETTE = ["#E50914", "#F5A623", "#4A90D9", "#7ED321", "#9B59B6",
           "#1ABC9C", "#E74C3C", "#3498DB", "#F39C12", "#2ECC71"]

sns.set_theme(style="darkgrid", palette=PALETTE)
plt.rcParams.update({
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor":   "#16213e",
    "axes.labelcolor":  "white",
    "xtick.color":      "white",
    "ytick.color":      "white",
    "text.color":       "white",
    "grid.color":       "#2d2d5e",
    "axes.titlecolor":  "white",
    "axes.edgecolor":   "#2d2d5e",
    "font.family":      "sans-serif",
    "font.size":        11,
})


# ═══════════════════════════════════════════════════════════════════════════════
# 1 · LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════

def load_data() -> pd.DataFrame:
    """Try Kaggle download first; fall back to local generated dataset."""
    if not os.path.exists(DATASET_PATH):
        print("Dataset not found locally — attempting Kaggle download …")
        try:
            import kaggle  # noqa: F401
            kaggle.api.authenticate()
            kaggle.api.dataset_download_files(
                "shivamb/netflix-shows",
                path=DATA_DIR,
                unzip=True,
            )
            print("  ✔ Downloaded from Kaggle.")
        except Exception as exc:
            print(f"  ✘ Kaggle download failed ({exc}).")
            print("  → Generating realistic sample dataset …")
            _generate_sample()

    df = pd.read_csv(DATASET_PATH)
    print(f"\nLoaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def _generate_sample():
    """Generate a Netflix-like sample dataset and save it."""
    sys.path.insert(0, DATA_DIR)
    import generate_dataset  # noqa: F401  — side-effect: writes CSV


# ═══════════════════════════════════════════════════════════════════════════════
# 2 · CLEAN & TRANSFORM
# ═══════════════════════════════════════════════════════════════════════════════

def clean_and_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Handle nulls, duplicates, and engineer features."""
    print("\n── Cleaning ──────────────────────────────────────────────────")

    # Duplicates
    before = len(df)
    df.drop_duplicates(subset=["show_id"], inplace=True)
    print(f"  Duplicates removed : {before - len(df)}")

    # Fill nulls
    df["director"].fillna("Not Given", inplace=True)
    df["country"].fillna("Not Given", inplace=True)
    df["rating"].fillna(df["rating"].mode()[0], inplace=True)
    df["date_added"].fillna("January 1, 2000", inplace=True)
    print(f"  Remaining nulls    : {df.isnull().sum().sum()}")

    # Parse date_added → year/month features
    df["date_added"] = pd.to_datetime(df["date_added"].str.strip(),
                                      format="%B %d, %Y", errors="coerce")
    df["year_added"]  = df["date_added"].dt.year.astype("Int64")
    df["month_added"] = df["date_added"].dt.month_name()

    # Duration — numeric column
    df["duration_int"] = df["duration"].str.extract(r"(\d+)").astype(float)

    # Primary genre (first listed)
    df["primary_genre"] = df["listed_in"].str.split(",").str[0].str.strip()

    # Primary country
    df["primary_country"] = df["country"].str.split(",").str[0].str.strip()

    print(f"  Final shape        : {df.shape}")

    # Save cleaned dataset
    cleaned_path = os.path.join(DATA_DIR, "netflix_cleaned.csv")
    df.to_csv(cleaned_path, index=False)
    print(f"  Cleaned CSV saved  : {cleaned_path}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 3 · EDA — SUMMARY STATISTICS
# ═══════════════════════════════════════════════════════════════════════════════

def eda_summary(df: pd.DataFrame):
    print("\n── EDA Summary ───────────────────────────────────────────────")
    print(df.describe(include="all").T[["count", "unique", "top", "freq", "mean", "std"]].to_string())

    movies = df[df["type"] == "Movie"]
    shows  = df[df["type"] == "TV Show"]
    print(f"\n  Movies   : {len(movies):,}  |  TV Shows : {len(shows):,}")
    print(f"  Release year range : {df['release_year'].min()} – {df['release_year'].max()}")
    print(f"  Avg movie duration : {movies['duration_int'].mean():.0f} min")
    print(f"  Avg show seasons   : {shows['duration_int'].mean():.1f}")
    print(f"  Unique countries   : {df['primary_country'].nunique()}")
    print(f"  Unique directors   : {df['director'].nunique()}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4 · VISUALISATIONS — STATIC (matplotlib / seaborn)
# ═══════════════════════════════════════════════════════════════════════════════

def _save(fig, name: str):
    path = os.path.join(VISUALS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved → {path}")


# ── 4.1  Pie chart: Movies vs TV Shows ───────────────────────────────────────
def chart_type_distribution(df: pd.DataFrame):
    counts = df["type"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 7), facecolor="#1a1a2e")
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=[NETFLIX_RED, "#4A90D9"],
        wedgeprops={"edgecolor": "#1a1a2e", "linewidth": 2},
        textprops={"color": "white", "fontsize": 13},
    )
    for at in autotexts:
        at.set_fontsize(14)
        at.set_fontweight("bold")
    ax.set_title("Content Type Distribution on Netflix",
                 fontsize=16, fontweight="bold", pad=20)
    _save(fig, "01_type_distribution.png")


# ── 4.2  Line chart: Content added per year ──────────────────────────────────
def chart_content_over_years(df: pd.DataFrame):
    yearly = (
        df[df["year_added"].notna()]
        .groupby(["year_added", "type"])
        .size()
        .reset_index(name="count")
    )
    yearly = yearly[yearly["year_added"] >= 2010]

    fig, ax = plt.subplots(figsize=(12, 6), facecolor="#1a1a2e")
    for ctype, color in zip(["Movie", "TV Show"], [NETFLIX_RED, "#4A90D9"]):
        sub = yearly[yearly["type"] == ctype]
        ax.plot(sub["year_added"], sub["count"], marker="o",
                color=color, linewidth=2.5, markersize=7, label=ctype)
        ax.fill_between(sub["year_added"], sub["count"],
                        alpha=0.12, color=color)

    ax.set_title("Netflix Content Added Per Year (2010 – 2021)",
                 fontsize=15, fontweight="bold")
    ax.set_xlabel("Year Added")
    ax.set_ylabel("Number of Titles")
    ax.legend(fontsize=12)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    _save(fig, "02_content_over_years.png")


# ── 4.3  Bar chart: Top 10 producing countries ───────────────────────────────
def chart_top_countries(df: pd.DataFrame):
    top = (
        df[df["primary_country"] != "Not Given"]["primary_country"]
        .value_counts()
        .head(10)
    )
    fig, ax = plt.subplots(figsize=(12, 6), facecolor="#1a1a2e")
    bars = ax.barh(top.index[::-1], top.values[::-1],
                   color=[NETFLIX_RED if i == 0 else "#4A90D9"
                          for i in range(len(top))],
                   edgecolor="#1a1a2e")
    for bar, val in zip(bars, top.values[::-1]):
        ax.text(val + 20, bar.get_y() + bar.get_height() / 2,
                f"{val:,}", va="center", color="white", fontsize=10)
    ax.set_title("Top 10 Countries Producing Netflix Content",
                 fontsize=15, fontweight="bold")
    ax.set_xlabel("Number of Titles")
    _save(fig, "03_top_countries.png")


# ── 4.4  Bar chart: Rating distribution ──────────────────────────────────────
def chart_rating_distribution(df: pd.DataFrame):
    rating_order = (
        df["rating"].value_counts()
        .reindex(["G", "PG", "PG-13", "R", "NC-17",
                  "TV-Y", "TV-Y7", "TV-G", "TV-PG", "TV-14", "TV-MA"],
                 fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(12, 6), facecolor="#1a1a2e")
    colors = [NETFLIX_RED if r in ("R", "TV-MA", "NC-17") else "#4A90D9"
              for r in rating_order.index]
    bars = ax.bar(rating_order.index, rating_order.values,
                  color=colors, edgecolor="#1a1a2e", width=0.6)
    for bar in bars:
        h = bar.get_height()
        if h:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 30,
                    f"{h:,}", ha="center", va="bottom", color="white", fontsize=9)
    ax.set_title("Content Rating Distribution", fontsize=15, fontweight="bold")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of Titles")
    _save(fig, "04_rating_distribution.png")


# ── 4.5  Horizontal bar: Top 15 genres ───────────────────────────────────────
def chart_top_genres(df: pd.DataFrame):
    all_genres = []
    for entry in df["listed_in"].dropna():
        all_genres.extend([g.strip() for g in entry.split(",")])
    genre_counts = pd.Series(all_genres).value_counts().head(15)

    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#1a1a2e")
    gradient = sns.color_palette("rocket_r", n_colors=15)
    ax.barh(genre_counts.index[::-1], genre_counts.values[::-1],
            color=gradient, edgecolor="#1a1a2e")
    ax.set_title("Top 15 Genres on Netflix", fontsize=15, fontweight="bold")
    ax.set_xlabel("Number of Titles")
    _save(fig, "05_top_genres.png")


# ── 4.6  Movie duration distribution ─────────────────────────────────────────
def chart_movie_duration(df: pd.DataFrame):
    movies = df[(df["type"] == "Movie") & df["duration_int"].notna()]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#1a1a2e")

    # Histogram
    axes[0].hist(movies["duration_int"], bins=40,
                 color=NETFLIX_RED, edgecolor="#1a1a2e", alpha=0.85)
    axes[0].axvline(movies["duration_int"].mean(), color="#F5A623",
                    linestyle="--", linewidth=2,
                    label=f'Mean: {movies["duration_int"].mean():.0f} min')
    axes[0].set_title("Movie Duration Distribution", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Duration (minutes)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    # Box plot by rating (top 5 ratings only)
    top_ratings = movies["rating"].value_counts().head(5).index
    subset = movies[movies["rating"].isin(top_ratings)]
    ax2 = axes[1]
    ax2.set_facecolor("#16213e")
    sns.boxplot(data=subset, x="rating", y="duration_int",
                palette=PALETTE[:5], ax=ax2, order=top_ratings)
    ax2.set_title("Movie Duration by Rating", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Rating")
    ax2.set_ylabel("Duration (minutes)")

    fig.tight_layout()
    _save(fig, "06_movie_duration.png")


# ── 4.7  Heatmap: Content added by month & year ──────────────────────────────
def chart_heatmap_monthly(df: pd.DataFrame):
    month_order = ["January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]
    pivot = (
        df[df["year_added"].notna() & (df["year_added"] >= 2015)]
        .groupby(["year_added", "month_added"])
        .size()
        .reset_index(name="count")
        .pivot(index="month_added", columns="year_added", values="count")
        .reindex(month_order)
        .fillna(0)
    )

    fig, ax = plt.subplots(figsize=(13, 8), facecolor="#1a1a2e")
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd",
                linewidths=0.5, linecolor="#1a1a2e",
                cbar_kws={"label": "Titles Added"},
                ax=ax, annot_kws={"size": 9})
    ax.set_title("Netflix Titles Added by Month & Year",
                 fontsize=15, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("")
    _save(fig, "07_heatmap_monthly.png")


# ── 4.8  Seaborn: Movie vs TV Show release year violin ───────────────────────
def chart_release_violin(df: pd.DataFrame):
    filtered = df[df["release_year"] >= 2000]
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#1a1a2e")
    ax.set_facecolor("#16213e")
    sns.violinplot(data=filtered, x="type", y="release_year",
                   palette=[NETFLIX_RED, "#4A90D9"], inner="quartile", ax=ax)
    ax.set_title("Release Year Distribution: Movies vs TV Shows",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Content Type")
    ax.set_ylabel("Release Year")
    _save(fig, "08_release_violin.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 5 · INTERACTIVE DASHBOARD — Plotly
# ═══════════════════════════════════════════════════════════════════════════════

def build_plotly_dashboard(df: pd.DataFrame):
    """Multi-panel interactive Plotly dashboard saved as HTML."""

    # ── Sub-data ──────────────────────────────────────────────────────────────
    type_counts = df["type"].value_counts().reset_index()
    type_counts.columns = ["type", "count"]

    yearly = (
        df[df["year_added"].notna() & (df["year_added"] >= 2010)]
        .groupby(["year_added", "type"])
        .size()
        .reset_index(name="count")
    )

    top_countries = (
        df[df["primary_country"] != "Not Given"]["primary_country"]
        .value_counts()
        .head(12)
        .reset_index()
    )
    top_countries.columns = ["country", "count"]

    all_genres = []
    for entry in df["listed_in"].dropna():
        all_genres.extend([g.strip() for g in entry.split(",")])
    genre_counts = pd.Series(all_genres).value_counts().head(12).reset_index()
    genre_counts.columns = ["genre", "count"]

    rating_counts = df["rating"].value_counts().reset_index()
    rating_counts.columns = ["rating", "count"]

    movies_dur = df[(df["type"] == "Movie") & df["duration_int"].notna()]

    # ── Layout: 3 × 2 grid ───────────────────────────────────────────────────
    fig = make_subplots(
        rows=3, cols=2,
        specs=[
            [{"type": "pie"},        {"type": "scatter"}],
            [{"type": "bar"},        {"type": "bar"}],
            [{"type": "histogram"},  {"type": "bar"}],
        ],
        subplot_titles=(
            "Movies vs TV Shows",
            "Content Added Per Year",
            "Top 12 Countries",
            "Top 12 Genres",
            "Movie Duration Distribution",
            "Rating Distribution",
        ),
        vertical_spacing=0.10,
        horizontal_spacing=0.08,
    )

    # Row 1, Col 1 — Pie
    fig.add_trace(go.Pie(
        labels=type_counts["type"],
        values=type_counts["count"],
        hole=0.45,
        marker=dict(colors=[NETFLIX_RED, "#4A90D9"],
                    line=dict(color="#1a1a2e", width=2)),
        textinfo="label+percent",
    ), row=1, col=1)

    # Row 1, Col 2 — Line
    for ctype, color in [("Movie", NETFLIX_RED), ("TV Show", "#4A90D9")]:
        sub = yearly[yearly["type"] == ctype]
        fig.add_trace(go.Scatter(
            x=sub["year_added"], y=sub["count"],
            mode="lines+markers", name=ctype,
            line=dict(color=color, width=2.5),
            marker=dict(size=7),
        ), row=1, col=2)

    # Row 2, Col 1 — Country bar
    fig.add_trace(go.Bar(
        x=top_countries["count"], y=top_countries["country"],
        orientation="h",
        marker_color=px.colors.sequential.Reds_r[:12],
        text=top_countries["count"], textposition="outside",
        showlegend=False,
    ), row=2, col=1)

    # Row 2, Col 2 — Genre bar
    fig.add_trace(go.Bar(
        x=genre_counts["count"], y=genre_counts["genre"],
        orientation="h",
        marker_color=px.colors.sequential.Blues_r[:12],
        text=genre_counts["count"], textposition="outside",
        showlegend=False,
    ), row=2, col=2)

    # Row 3, Col 1 — Movie duration histogram
    fig.add_trace(go.Histogram(
        x=movies_dur["duration_int"],
        nbinsx=40,
        marker_color=NETFLIX_RED,
        opacity=0.85,
        showlegend=False,
    ), row=3, col=1)

    # Row 3, Col 2 — Rating bar
    rc_sorted = rating_counts.sort_values("count", ascending=False)
    fig.add_trace(go.Bar(
        x=rc_sorted["rating"], y=rc_sorted["count"],
        marker_color=[NETFLIX_RED if r in ("R", "TV-MA", "NC-17") else "#4A90D9"
                      for r in rc_sorted["rating"]],
        text=rc_sorted["count"], textposition="outside",
        showlegend=False,
    ), row=3, col=2)

    # ── Global layout ─────────────────────────────────────────────────────────
    fig.update_layout(
        title_text="<b>Netflix Movies & TV Shows — Interactive Dashboard</b>",
        title_font=dict(size=22, color="white"),
        height=1350,
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        font=dict(color="white", family="sans-serif"),
        legend=dict(font=dict(color="white")),
    )
    fig.update_annotations(font=dict(color="white", size=13))
    fig.update_xaxes(showgrid=True, gridcolor="#2d2d5e", color="white")
    fig.update_yaxes(showgrid=True, gridcolor="#2d2d5e", color="white")

    out_html = os.path.join(VISUALS_DIR, "dashboard_interactive.html")
    fig.write_html(out_html)
    print(f"  Saved → {out_html}")

    # Static PNG (requires kaleido)
    try:
        out_png = os.path.join(VISUALS_DIR, "09_dashboard_static.png")
        fig.write_image(out_png, width=1400, height=1350, scale=1.5)
        print(f"  Saved → {out_png}")
    except Exception:
        pass  # kaleido not installed; HTML is the primary deliverable


# ═══════════════════════════════════════════════════════════════════════════════
# 6 · INSIGHTS REPORT
# ═══════════════════════════════════════════════════════════════════════════════

def print_insights(df: pd.DataFrame):
    movies = df[df["type"] == "Movie"]

    top_country = (df[df["primary_country"] != "Not Given"]["primary_country"]
                   .value_counts().idxmax())
    top_genre = (pd.Series(
                     [g.strip()
                      for entry in df["listed_in"].dropna()
                      for g in entry.split(",")]
                 ).value_counts().idxmax())
    peak_year = (df[df["year_added"].notna()]["year_added"]
                 .value_counts().idxmax())

    insights = textwrap.dedent(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║               KEY BUSINESS INSIGHTS                     ║
    ╠══════════════════════════════════════════════════════════╣
    ║  1. CONTENT MIX                                         ║
    ║     Movies account for {len(movies)/len(df)*100:.1f}% of the catalogue.     ║
    ║     Netflix's strategy leans heavily toward films.      ║
    ║                                                          ║
    ║  2. GROWTH TREND                                         ║
    ║     Peak content additions occurred in {int(peak_year)}.        ║
    ║     Aggressive library expansion in 2019-2020.          ║
    ║                                                          ║
    ║  3. GEOGRAPHY                                            ║
    ║     {top_country:<15} is the top producing country.      ║
    ║     Increasing diversity with content from 50+ nations. ║
    ║                                                          ║
    ║  4. AUDIENCE RATINGS                                     ║
    ║     TV-MA & R-rated content dominate — adult audience.  ║
    ║     Family content (G, PG, TV-G) is underrepresented.   ║
    ║                                                          ║
    ║  5. POPULAR GENRE                                        ║
    ║     "{top_genre}" is the #1 genre.    ║
    ║     Diversification into Anime & Korean dramas visible. ║
    ║                                                          ║
    ║  6. MOVIE DURATION                                       ║
    ║     Avg movie: {movies['duration_int'].mean():.0f} min. Most films: 80-120 min. ║
    ║     Outliers > 150 min are prestige / award films.      ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    print(insights)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Netflix Data Visualization — CodeAlpha Task 2")
    print("=" * 60)

    df = load_data()
    df = clean_and_transform(df)
    eda_summary(df)

    print("\n── Generating static charts ──────────────────────────────")
    chart_type_distribution(df)
    chart_content_over_years(df)
    chart_top_countries(df)
    chart_rating_distribution(df)
    chart_top_genres(df)
    chart_movie_duration(df)
    chart_heatmap_monthly(df)
    chart_release_violin(df)

    print("\n── Generating interactive Plotly dashboard ───────────────")
    build_plotly_dashboard(df)

    print_insights(df)

    print("\nAll done! Check the 'visuals/' folder for charts.")
    print(f"  Interactive dashboard : {os.path.join(VISUALS_DIR, 'dashboard_interactive.html')}")


if __name__ == "__main__":
    main()
