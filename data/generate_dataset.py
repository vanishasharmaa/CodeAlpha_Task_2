"""
Script to generate a realistic Netflix-like dataset for demonstration.
This mirrors the real Kaggle Netflix Movies & TV Shows dataset schema.
Run this if you don't have Kaggle API credentials.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

MOVIE_TITLES = [
    "The Crown", "Stranger Things", "Ozark", "Money Heist", "Dark",
    "Squid Game", "Bridgerton", "The Witcher", "Narcos", "Breaking Bad",
    "Inception", "Interstellar", "The Dark Knight", "Avengers: Endgame",
    "Parasite", "1917", "Joker", "Ford v Ferrari", "Knives Out", "Us",
    "Bird Box", "Extraction", "The Old Guard", "Project Power", "Enola Holmes",
    "Mank", "Malcolm & Marie", "The Dig", "Hillbilly Elegy", "Da 5 Bloods",
    "Lost in Space", "Altered Carbon", "Marco Polo", "Mindhunter", "Bloodline",
    "13 Reasons Why", "Daredevil", "Jessica Jones", "Luke Cage", "Punisher",
    "Cobra Kai", "You", "Emily in Paris", "Never Have I Ever", "Ginny & Georgia",
    "The Haunting of Hill House", "Midnight Mass", "The Fall of the House of Usher",
    "Castlevania", "Arcane", "Big Mouth", "BoJack Horseman", "F is for Family",
    "Love Death Robots", "Black Mirror", "Bandersnatch", "Maniac", "Unorthodox",
    "Tiger King", "Making a Murderer", "The Last Dance", "Icarus", "Our Planet",
]

DIRECTORS = [
    "Ava DuVernay", "Ryan Murphy", "Shonda Rhimes", "Alfonso Cuaron",
    "David Fincher", "Martin Scorsese", "Christopher Nolan", "Denis Villeneuve",
    "Bong Joon-ho", "Sam Mendes", "Todd Phillips", "James Mangold",
    "Rian Johnson", "Jordan Peele", "Mike Flanagan", "Lauren Schmidt Hissrich",
    "Not Given", "Not Given", "Not Given",  # Many have no director listed
]

COUNTRIES = [
    "United States", "United States", "United States", "United States",
    "United Kingdom", "United Kingdom", "India", "India", "Canada",
    "France", "Germany", "Spain", "South Korea", "Japan", "Brazil",
    "Australia", "Italy", "Mexico", "Argentina", "Nigeria",
]

RATINGS = ["G", "PG", "PG-13", "R", "NC-17", "TV-Y", "TV-Y7", "TV-G",
           "TV-PG", "TV-14", "TV-MA"]
RATING_WEIGHTS = [0.03, 0.07, 0.20, 0.25, 0.02, 0.03, 0.04, 0.04, 0.07, 0.12, 0.13]

GENRES = [
    "Dramas", "Comedies", "Action & Adventure", "Documentaries",
    "Thrillers", "Horror Movies", "Romantic Movies", "International Movies",
    "Children & Family Movies", "Anime Series", "Crime TV Shows",
    "Reality TV", "Stand-Up Comedy", "Sci-Fi & Fantasy",
    "British TV Shows", "Korean TV Shows", "Sports Movies",
]

n = 8807  # Matches real Netflix dataset size

types = np.random.choice(["Movie", "TV Show"], size=n, p=[0.70, 0.30])

years = np.random.choice(range(2008, 2022), size=n,
                         p=[0.01, 0.02, 0.03, 0.04, 0.05, 0.07,
                            0.08, 0.09, 0.10, 0.12, 0.13, 0.13, 0.08, 0.05])
months = np.random.choice(
    ["January", "February", "March", "April", "May", "June",
     "July", "August", "September", "October", "November", "December"],
    size=n
)
days = np.random.randint(1, 28, size=n)
date_added = [f"{m} {d}, {y}" for m, d, y in zip(months, days, years)]

release_years = years - np.random.randint(0, 3, size=n)

directors = np.random.choice(DIRECTORS, size=n)
countries = np.random.choice(COUNTRIES, size=n)
ratings = np.random.choice(RATINGS, size=n, p=RATING_WEIGHTS)

# Duration: movies in minutes, shows in seasons
durations = []
for t in types:
    if t == "Movie":
        durations.append(f"{np.random.randint(60, 180)} min")
    else:
        seasons = np.random.choice([1, 2, 3, 4, 5, 6], p=[0.35, 0.28, 0.18, 0.10, 0.06, 0.03])
        durations.append(f"{seasons} Season{'s' if seasons > 1 else ''}")

# Listed genres (1-3 per title)
listed_in = []
for _ in range(n):
    num_genres = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
    genres = np.random.choice(GENRES, size=num_genres, replace=False)
    listed_in.append(", ".join(genres))

# Introduce ~10% nulls in director, country (matches real dataset)
director_col = directors.copy().astype(object)
country_col = countries.copy().astype(object)
director_col[np.random.choice(n, size=int(n * 0.10), replace=False)] = np.nan
country_col[np.random.choice(n, size=int(n * 0.05), replace=False)] = np.nan

titles = np.random.choice(MOVIE_TITLES, size=n)
show_ids = [f"s{i+1}" for i in range(n)]

df = pd.DataFrame({
    "show_id": show_ids,
    "type": types,
    "title": titles,
    "director": director_col,
    "country": country_col,
    "date_added": date_added,
    "release_year": release_years,
    "rating": ratings,
    "duration": durations,
    "listed_in": listed_in,
})

out_path = os.path.join(os.path.dirname(__file__), "netflix_titles.csv")
df.to_csv(out_path, index=False)
print(f"Dataset saved to {out_path} ({len(df)} rows)")
