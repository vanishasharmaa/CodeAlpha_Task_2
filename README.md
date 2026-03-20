# Netflix Data Visualization Project

> **CodeAlpha Internship — Task 2**
> A portfolio-ready data visualization project built with Python, pandas, seaborn, matplotlib, and Plotly.

---

## Dataset

**Netflix Movies and TV Shows**
Source: [Kaggle — shivamb/netflix-shows](https://www.kaggle.com/datasets/shivamb/netflix-shows)

| Field | Detail |
|---|---|
| Rows | 8,807 titles |
| Columns | `show_id`, `type`, `title`, `director`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in` |
| Coverage | Movies & TV Shows available on Netflix as of 2021 |

The project includes an automatic fallback: if Kaggle credentials are not configured, a statistically realistic sample dataset is generated that mirrors the original schema exactly.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| `uv` | Fast Python package manager |
| `pandas` | Data loading, cleaning, transformation |
| `matplotlib` | Static chart rendering |
| `seaborn` | Statistical visualizations |
| `plotly` | Interactive multi-panel dashboard |

---

## Project Structure

```
CodeAlpha_Task_2/
├── main.py                     # Entry point — runs full EDA + all charts
├── pyproject.toml              # uv project definition
├── data/
│   ├── generate_dataset.py     # Realistic sample data generator
│   ├── netflix_titles.csv      # Raw dataset
│   └── netflix_cleaned.csv     # Cleaned & feature-engineered dataset
├── visuals/
│   ├── 01_type_distribution.png
│   ├── 02_content_over_years.png
│   ├── 03_top_countries.png
│   ├── 04_rating_distribution.png
│   ├── 05_top_genres.png
│   ├── 06_movie_duration.png
│   ├── 07_heatmap_monthly.png
│   ├── 08_release_violin.png
│   └── dashboard_interactive.html   # Interactive Plotly dashboard
└── README.md
```

---

## How to Run

### 1. Install uv (if not installed)

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"

# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone / navigate to the project

```bash
cd CodeAlpha_Task_2
```

### 3. Install dependencies

```bash
uv add pandas matplotlib seaborn plotly kaggle
```

### 4. (Optional) Configure Kaggle credentials

Place your `kaggle.json` at `~/.kaggle/kaggle.json`.
If absent, the script auto-generates a realistic dataset — no action needed.

### 5. Run

```bash
# Windows
PYTHONIOENCODING=utf-8 uv run python main.py

# macOS / Linux
uv run python main.py
```

Charts are saved to the `visuals/` folder. Open `visuals/dashboard_interactive.html` in any browser for the interactive dashboard.

---

## Visualizations

| # | Chart | Type | Tool |
|---|---|---|---|
| 01 | Content type split (Movies vs TV Shows) | Pie | matplotlib |
| 02 | Titles added per year trend | Line | matplotlib |
| 03 | Top 10 content-producing countries | Horizontal bar | matplotlib |
| 04 | Rating distribution | Bar | matplotlib |
| 05 | Top 15 genres | Horizontal bar | seaborn |
| 06 | Movie duration histogram + boxplot by rating | Dual panel | seaborn |
| 07 | Monthly addition heatmap (2015–2021) | Heatmap | seaborn |
| 08 | Release year violin plot by content type | Violin | seaborn |
| 09 | Full interactive dashboard (6 panels) | Dashboard | Plotly |

---

## Key Insights

1. **Content Mix** — Movies dominate at ~71% of the catalogue; Netflix's library skews strongly toward films over TV series.

2. **Growth Peak** — Content additions peaked in 2019, reflecting Netflix's aggressive expansion phase. Slight slowdown in 2020 likely reflects COVID-era production delays.

3. **Geography** — The United States is the largest content producer by far. South Korea, India, the UK, and Japan are the next major contributors, signalling Netflix's push into international originals.

4. **Audience Targeting** — R-rated and TV-MA content together account for the largest share of ratings, confirming Netflix's primary audience is adults. Family/children's content (G, PG, TV-Y) is underrepresented relative to broadcast TV.

5. **Top Genre** — Documentaries lead genre counts, followed by Dramas and International Movies. This reflects both low production costs and growing demand for factual content.

6. **Movie Duration** — Average movie runtime is ~119 minutes. Most titles cluster between 80–130 min. Films exceeding 150 minutes tend to be prestige productions (awards bait or franchise films).

---

## Business Implications

- **Content strategy**: Expand family-friendly and children's content to reduce churn among household subscribers.
- **Regional production**: Double down on South Korean and Indian originals — these markets show fast-growing catalogs with strong global appeal.
- **Genre gap**: Sci-Fi & Fantasy is underrepresented relative to its demand; greenlit originals in this genre could capture Marvel/DC-displaced audiences.
