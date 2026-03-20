"""
Netflix Data Visualization — Streamlit Interactive Dashboard
=============================================================
Run:  uv run streamlit run dashboard.py
"""

import os
import sys
import warnings

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
DATASET     = os.path.join(DATA_DIR, "netflix_titles.csv")

# ── Theme colours ─────────────────────────────────────────────────────────────
RED    = "#E50914"
BLUE   = "#4A90D9"
ORANGE = "#F5A623"
BG     = "#141414"
CARD   = "#1f1f1f"

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Netflix Dashboard",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #141414;
    color: #ffffff;
}
[data-testid="stSidebar"] {
    background-color: #1f1f1f;
    border-right: 1px solid #333;
}
/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: #1f1f1f;
    border: 1px solid #333;
    border-radius: 10px;
    padding: 12px 18px;
}
[data-testid="metric-container"] label {
    color: #aaa !important;
    font-size: 0.78rem !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #E50914 !important;
    font-size: 1.6rem !important;
    font-weight: 700 !important;
}
/* ── Section headers ── */
.section-header {
    color: #E50914;
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 6px;
    border-bottom: 2px solid #E50914;
    padding-bottom: 4px;
}
/* ── Plotly chart bg ── */
.js-plotly-plot .plotly .bg {fill: #1f1f1f !important;}
/* ── Tabs ── */
[data-testid="stTab"] {
    background: #1f1f1f;
    border-radius: 6px 6px 0 0;
}
/* ── Divider ── */
hr {border-color: #333;}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING & CACHING
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Loading dataset …")
def load_data() -> pd.DataFrame:
    if not os.path.exists(DATASET):
        sys.path.insert(0, DATA_DIR)
        import generate_dataset  # noqa — writes CSV as side-effect

    df = pd.read_csv(DATASET)

    # ── Clean ──────────────────────────────────────────────────────────────────
    df.drop_duplicates(subset=["show_id"], inplace=True)
    df["director"].fillna("Not Given", inplace=True)
    df["country"].fillna("Not Given", inplace=True)
    df["rating"].fillna(df["rating"].mode()[0], inplace=True)
    df["date_added"].fillna("January 1, 2000", inplace=True)

    df["date_added"]  = pd.to_datetime(df["date_added"].str.strip(),
                                       format="%B %d, %Y", errors="coerce")
    df["year_added"]  = df["date_added"].dt.year.astype("Int64")
    df["month_added"] = df["date_added"].dt.month_name()
    df["month_num"]   = df["date_added"].dt.month.astype("Int64")

    df["duration_int"]    = df["duration"].str.extract(r"(\d+)").astype(float)
    df["primary_genre"]   = df["listed_in"].str.split(",").str[0].str.strip()
    df["primary_country"] = df["country"].str.split(",").str[0].str.strip()

    return df


df_full = load_data()

# ── All genres (exploded list) ─────────────────────────────────────────────────
@st.cache_data
def all_genres_series(df: pd.DataFrame) -> pd.Series:
    genres = []
    for entry in df["listed_in"].dropna():
        genres.extend([g.strip() for g in entry.split(",")])
    return pd.Series(genres)

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — GLOBAL FILTERS
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/0/08/Netflix_2015_logo.svg",
        width=140,
    )
    st.markdown("## Filters")

    # Content type
    content_types = st.multiselect(
        "Content Type",
        options=["Movie", "TV Show"],
        default=["Movie", "TV Show"],
    )

    # Year range
    yr_min = int(df_full["year_added"].dropna().min())
    yr_max = int(df_full["year_added"].dropna().max())
    year_range = st.slider(
        "Year Added", yr_min, yr_max, (yr_min, yr_max)
    )

    # Countries
    country_list = sorted(
        df_full[df_full["primary_country"] != "Not Given"]["primary_country"].unique()
    )
    sel_countries = st.multiselect(
        "Country (primary)",
        options=country_list,
        default=[],
        placeholder="All countries",
    )

    # Ratings
    rating_list = sorted(df_full["rating"].unique())
    sel_ratings = st.multiselect(
        "Rating",
        options=rating_list,
        default=[],
        placeholder="All ratings",
    )

    st.markdown("---")
    st.caption("CodeAlpha Internship · Task 2")

# ── Apply filters ─────────────────────────────────────────────────────────────
df = df_full.copy()
if content_types:
    df = df[df["type"].isin(content_types)]
df = df[
    df["year_added"].isna() |
    ((df["year_added"] >= year_range[0]) & (df["year_added"] <= year_range[1]))
]
if sel_countries:
    df = df[df["primary_country"].isin(sel_countries)]
if sel_ratings:
    df = df[df["rating"].isin(sel_ratings)]


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER — consistent Plotly dark layout
# ═══════════════════════════════════════════════════════════════════════════════

def dark_layout(fig, title="", height=420):
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(size=14, color="white")),
        height=height,
        paper_bgcolor="#1f1f1f",
        plot_bgcolor="#1f1f1f",
        font=dict(color="white", family="sans-serif", size=12),
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="white")),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#333", color="white",
                     zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#333", color="white",
                     zeroline=False)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown(
    "<h1 style='color:#E50914; font-size:2.4rem; margin-bottom:0;'>"
    "🎬 Netflix Analytics Dashboard</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='color:#aaa; margin-top:4px;'>"
    "Explore 8,800+ titles · Movies & TV Shows · 2008–2021</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# KPI CARDS
# ═══════════════════════════════════════════════════════════════════════════════

movies  = df[df["type"] == "Movie"]
shows   = df[df["type"] == "TV Show"]
n_total = len(df)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Titles",    f"{n_total:,}")
k2.metric("Movies",          f"{len(movies):,}")
k3.metric("TV Shows",        f"{len(shows):,}")
k4.metric("Avg Movie (min)", f"{movies['duration_int'].mean():.0f}" if len(movies) else "—")
k5.metric("Countries",       df[df["primary_country"] != "Not Given"]["primary_country"].nunique())

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "📈 Trends",
    "🌍 Geography",
    "🎭 Genres & Ratings",
    "🔍 Explore Titles",
])


# ───────────────────────────────────────────────────────────────────────────────
# TAB 1 — OVERVIEW
# ───────────────────────────────────────────────────────────────────────────────
with tab1:
    col_l, col_r = st.columns([1, 2])

    # Donut — content type
    with col_l:
        st.markdown('<div class="section-header">Content Split</div>',
                    unsafe_allow_html=True)
        tc = df["type"].value_counts().reset_index()
        tc.columns = ["type", "count"]
        fig_donut = px.pie(
            tc, names="type", values="count", hole=0.55,
            color="type",
            color_discrete_map={"Movie": RED, "TV Show": BLUE},
        )
        fig_donut.update_traces(
            textinfo="label+percent",
            marker=dict(line=dict(color=BG, width=3)),
        )
        dark_layout(fig_donut, height=360)
        st.plotly_chart(fig_donut, use_container_width=True)

    # Horizontal bar — top 10 countries
    with col_r:
        st.markdown('<div class="section-header">Top 10 Countries</div>',
                    unsafe_allow_html=True)
        top_c = (
            df[df["primary_country"] != "Not Given"]["primary_country"]
            .value_counts().head(10).reset_index()
        )
        top_c.columns = ["country", "count"]
        fig_ctry = px.bar(
            top_c, x="count", y="country", orientation="h",
            color="count",
            color_continuous_scale=[[0, "#1f1f1f"], [0.3, BLUE], [1, RED]],
            text="count",
        )
        fig_ctry.update_traces(textposition="outside",
                               textfont=dict(color="white"))
        fig_ctry.update_layout(coloraxis_showscale=False,
                               yaxis=dict(categoryorder="total ascending"))
        dark_layout(fig_ctry, height=380)
        st.plotly_chart(fig_ctry, use_container_width=True)

    st.markdown("---")

    # Rating distribution
    st.markdown('<div class="section-header">Rating Distribution</div>',
                unsafe_allow_html=True)
    rating_order = ["G", "PG", "PG-13", "R", "NC-17",
                    "TV-Y", "TV-Y7", "TV-G", "TV-PG", "TV-14", "TV-MA"]
    rc = df["rating"].value_counts().reindex(rating_order, fill_value=0).reset_index()
    rc.columns = ["rating", "count"]
    adult = ["R", "NC-17", "TV-MA"]
    rc["color"] = rc["rating"].apply(lambda r: RED if r in adult else BLUE)
    fig_rating = go.Figure(go.Bar(
        x=rc["rating"], y=rc["count"],
        marker_color=rc["color"],
        text=rc["count"], textposition="outside",
        textfont=dict(color="white"),
    ))
    dark_layout(fig_rating, "Content Ratings", height=380)
    st.plotly_chart(fig_rating, use_container_width=True)


# ───────────────────────────────────────────────────────────────────────────────
# TAB 2 — TRENDS
# ───────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Titles Added Per Year</div>',
                unsafe_allow_html=True)

    yearly = (
        df[df["year_added"].notna() & (df["year_added"] >= 2010)]
        .groupby(["year_added", "type"])
        .size()
        .reset_index(name="count")
    )
    fig_line = px.line(
        yearly, x="year_added", y="count", color="type",
        markers=True,
        color_discrete_map={"Movie": RED, "TV Show": BLUE},
        labels={"year_added": "Year", "count": "Titles Added", "type": ""},
    )
    fig_line.update_traces(line=dict(width=3), marker=dict(size=9))
    dark_layout(fig_line, height=400)
    st.plotly_chart(fig_line, use_container_width=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)

    # Monthly heatmap
    with col_a:
        st.markdown('<div class="section-header">Monthly Additions Heatmap</div>',
                    unsafe_allow_html=True)
        month_order = ["January", "February", "March", "April", "May", "June",
                       "July", "August", "September", "October", "November", "December"]
        heat_df = (
            df[df["year_added"].notna() & (df["year_added"] >= 2015)]
            .groupby(["year_added", "month_added"])
            .size()
            .reset_index(name="count")
        )
        pivot = (
            heat_df.pivot(index="month_added", columns="year_added", values="count")
            .reindex(month_order).fillna(0)
        )
        fig_heat = px.imshow(
            pivot,
            color_continuous_scale=[[0, "#1f1f1f"], [0.4, ORANGE], [1, RED]],
            text_auto=".0f",
            labels=dict(x="Year", y="", color="Titles"),
        )
        fig_heat.update_traces(textfont=dict(size=10))
        dark_layout(fig_heat, height=420)
        fig_heat.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_heat, use_container_width=True)

    # Release year violin
    with col_b:
        st.markdown('<div class="section-header">Release Year Distribution</div>',
                    unsafe_allow_html=True)
        vio_df = df[df["release_year"] >= 2000]
        fig_vio = px.violin(
            vio_df, x="type", y="release_year", color="type",
            box=True, points=False,
            color_discrete_map={"Movie": RED, "TV Show": BLUE},
            labels={"type": "", "release_year": "Release Year"},
        )
        dark_layout(fig_vio, height=420)
        st.plotly_chart(fig_vio, use_container_width=True)


# ───────────────────────────────────────────────────────────────────────────────
# TAB 3 — GEOGRAPHY
# ───────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">World Content Map</div>',
                unsafe_allow_html=True)

    country_agg = (
        df[df["primary_country"] != "Not Given"]
        .groupby("primary_country")
        .agg(
            titles=("show_id", "count"),
            movies=("type", lambda x: (x == "Movie").sum()),
            shows=("type", lambda x: (x == "TV Show").sum()),
        )
        .reset_index()
    )

    fig_map = px.choropleth(
        country_agg,
        locations="primary_country",
        locationmode="country names",
        color="titles",
        hover_name="primary_country",
        hover_data={"movies": True, "shows": True, "titles": True},
        color_continuous_scale=[[0, "#1f1f1f"], [0.2, "#4a1a1a"],
                                 [0.6, ORANGE], [1, RED]],
        labels={"titles": "Titles", "movies": "Movies", "shows": "TV Shows"},
    )
    fig_map.update_layout(
        paper_bgcolor="#1f1f1f",
        geo=dict(
            bgcolor="#1f1f1f",
            lakecolor="#1f1f1f",
            landcolor="#2a2a2a",
            showocean=True, oceancolor="#1a1a2e",
            showcoastlines=True, coastlinecolor="#444",
            showframe=False,
        ),
        height=480,
        margin=dict(l=0, r=0, t=40, b=0),
        coloraxis_colorbar=dict(
            title="Titles",
            tickfont=dict(color="white"),
            title_font=dict(color="white"),
        ),
        font=dict(color="white"),
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("---")

    col_x, col_y = st.columns(2)

    with col_x:
        st.markdown('<div class="section-header">Top 15 Countries — Treemap</div>',
                    unsafe_allow_html=True)
        top15 = (
            df[df["primary_country"] != "Not Given"]["primary_country"]
            .value_counts().head(15).reset_index()
        )
        top15.columns = ["country", "count"]
        fig_tree = px.treemap(
            top15, path=["country"], values="count",
            color="count",
            color_continuous_scale=[[0, "#1a1a2e"], [0.5, BLUE], [1, RED]],
        )
        fig_tree.update_layout(
            paper_bgcolor="#1f1f1f",
            margin=dict(l=0, r=0, t=30, b=0),
            height=380,
            coloraxis_showscale=False,
            font=dict(color="white"),
        )
        fig_tree.update_traces(textfont=dict(color="white", size=13))
        st.plotly_chart(fig_tree, use_container_width=True)

    with col_y:
        st.markdown('<div class="section-header">Content Type by Country</div>',
                    unsafe_allow_html=True)
        top10c = (
            df[df["primary_country"] != "Not Given"]["primary_country"]
            .value_counts().head(10).index
        )
        grouped = (
            df[df["primary_country"].isin(top10c)]
            .groupby(["primary_country", "type"])
            .size()
            .reset_index(name="count")
        )
        fig_grp = px.bar(
            grouped, x="primary_country", y="count", color="type",
            barmode="stack",
            color_discrete_map={"Movie": RED, "TV Show": BLUE},
            labels={"primary_country": "Country", "count": "Titles", "type": ""},
        )
        dark_layout(fig_grp, height=380)
        st.plotly_chart(fig_grp, use_container_width=True)


# ───────────────────────────────────────────────────────────────────────────────
# TAB 4 — GENRES & RATINGS
# ───────────────────────────────────────────────────────────────────────────────
with tab4:
    col_p, col_q = st.columns(2)

    with col_p:
        st.markdown('<div class="section-header">Top 20 Genres</div>',
                    unsafe_allow_html=True)
        n_genres = st.slider("Show top N genres", 5, 20, 15, key="genre_n")
        gc = all_genres_series(df).value_counts().head(n_genres).reset_index()
        gc.columns = ["genre", "count"]
        fig_genre = px.bar(
            gc, x="count", y="genre", orientation="h",
            color="count",
            color_continuous_scale=[[0, "#1a1a2e"], [0.5, BLUE], [1, RED]],
            text="count",
        )
        fig_genre.update_traces(textposition="outside",
                                textfont=dict(color="white"))
        fig_genre.update_layout(
            yaxis=dict(categoryorder="total ascending"),
            coloraxis_showscale=False,
        )
        dark_layout(fig_genre, height=480)
        st.plotly_chart(fig_genre, use_container_width=True)

    with col_q:
        st.markdown('<div class="section-header">Genre Breakdown — Sunburst</div>',
                    unsafe_allow_html=True)
        top_genres_list = (
            all_genres_series(df_full).value_counts().head(8).index.tolist()
        )
        sun_df = df[df["primary_genre"].isin(top_genres_list)].copy()
        sun_agg = (
            sun_df.groupby(["primary_genre", "type"])
            .size()
            .reset_index(name="count")
        )
        fig_sun = px.sunburst(
            sun_agg, path=["primary_genre", "type"], values="count",
            color="primary_genre",
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig_sun.update_layout(
            paper_bgcolor="#1f1f1f",
            height=480,
            margin=dict(l=0, r=0, t=30, b=0),
            font=dict(color="white"),
        )
        st.plotly_chart(fig_sun, use_container_width=True)

    st.markdown("---")

    # Movie duration deep-dive
    st.markdown('<div class="section-header">Movie Duration Analysis</div>',
                unsafe_allow_html=True)
    movies_clean = movies[movies["duration_int"].notna()].copy()

    col_hist, col_box = st.columns(2)

    with col_hist:
        fig_hist = px.histogram(
            movies_clean, x="duration_int", nbins=50,
            color_discrete_sequence=[RED],
            labels={"duration_int": "Duration (minutes)", "count": "Titles"},
        )
        fig_hist.add_vline(
            x=movies_clean["duration_int"].mean(),
            line_dash="dash", line_color=ORANGE,
            annotation_text=f"Mean: {movies_clean['duration_int'].mean():.0f} min",
            annotation_font_color=ORANGE,
        )
        dark_layout(fig_hist, "Runtime Distribution", height=360)
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_box:
        top5r = movies_clean["rating"].value_counts().head(5).index
        box_df = movies_clean[movies_clean["rating"].isin(top5r)]
        fig_box = px.box(
            box_df, x="rating", y="duration_int", color="rating",
            color_discrete_sequence=px.colors.qualitative.Bold,
            labels={"duration_int": "Duration (min)", "rating": "Rating"},
            points=False,
        )
        dark_layout(fig_box, "Duration by Rating", height=360)
        st.plotly_chart(fig_box, use_container_width=True)


# ───────────────────────────────────────────────────────────────────────────────
# TAB 5 — EXPLORE TITLES
# ───────────────────────────────────────────────────────────────────────────────
with tab5:
    st.markdown('<div class="section-header">Search & Browse Titles</div>',
                unsafe_allow_html=True)

    search_col, type_col, rating_col = st.columns([3, 1, 1])

    with search_col:
        search_term = st.text_input("Search title or director", placeholder="e.g. Stranger Things")
    with type_col:
        explore_type = st.selectbox("Type", ["All", "Movie", "TV Show"])
    with rating_col:
        explore_rating = st.selectbox("Rating", ["All"] + sorted(df["rating"].unique()))

    # Filter
    explore_df = df.copy()
    if search_term:
        mask = (
            explore_df["title"].str.contains(search_term, case=False, na=False) |
            explore_df["director"].str.contains(search_term, case=False, na=False)
        )
        explore_df = explore_df[mask]
    if explore_type != "All":
        explore_df = explore_df[explore_df["type"] == explore_type]
    if explore_rating != "All":
        explore_df = explore_df[explore_df["rating"] == explore_rating]

    st.caption(f"Showing {len(explore_df):,} results")

    display_cols = ["title", "type", "director", "primary_country",
                    "release_year", "rating", "duration", "primary_genre"]
    st.dataframe(
        explore_df[display_cols]
        .sort_values("release_year", ascending=False)
        .reset_index(drop=True),
        use_container_width=True,
        height=420,
    )

    st.markdown("---")

    # Quick-stats for the current search result
    if len(explore_df):
        st.markdown('<div class="section-header">Quick Stats for Current Results</div>',
                    unsafe_allow_html=True)
        qs1, qs2, qs3 = st.columns(3)

        with qs1:
            type_mini = explore_df["type"].value_counts().reset_index()
            type_mini.columns = ["type", "count"]
            fig_mini_pie = px.pie(
                type_mini, names="type", values="count", hole=0.5,
                color="type",
                color_discrete_map={"Movie": RED, "TV Show": BLUE},
            )
            dark_layout(fig_mini_pie, "Type Split", height=280)
            st.plotly_chart(fig_mini_pie, use_container_width=True)

        with qs2:
            genre_mini = all_genres_series(explore_df).value_counts().head(8).reset_index()
            genre_mini.columns = ["genre", "count"]
            fig_mini_genre = px.bar(
                genre_mini, x="count", y="genre", orientation="h",
                color_discrete_sequence=[BLUE],
            )
            fig_mini_genre.update_layout(yaxis=dict(categoryorder="total ascending"))
            dark_layout(fig_mini_genre, "Top Genres", height=280)
            st.plotly_chart(fig_mini_genre, use_container_width=True)

        with qs3:
            rating_mini = explore_df["rating"].value_counts().head(8).reset_index()
            rating_mini.columns = ["rating", "count"]
            fig_mini_rating = px.bar(
                rating_mini, x="rating", y="count",
                color_discrete_sequence=[RED],
                text="count",
            )
            fig_mini_rating.update_traces(textposition="outside",
                                          textfont=dict(color="white"))
            dark_layout(fig_mini_rating, "Ratings", height=280)
            st.plotly_chart(fig_mini_rating, use_container_width=True)
