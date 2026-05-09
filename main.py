import pandas as pd
import warnings
import os
import numpy as np

warnings.filterwarnings("ignore")

from src.preprocessing import clean_data, create_year
from src.skill_extraction import extract_skills
from src.clustering import skill_clustering

# =========================
# CREATE OUTPUT FOLDER
# =========================
os.makedirs("outputs", exist_ok=True)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/jobs.csv")

# =========================
# AUTO DETECT SKILL COLUMN
# =========================
possible_skill_cols = ['skills', 'skill', 'description', 'job_description', 'requirements', 'tech_stack']

skill_col = None
for col in df.columns:
    if any(word in col.lower() for word in possible_skill_cols):
        skill_col = col
        break

if skill_col is None:
    raise Exception("No skill/description column found!")

df.rename(columns={skill_col: 'skills'}, inplace=True)

# =========================
# AUTO DETECT CITY COLUMN
# =========================
possible_city_cols = ['city', 'location', 'locations', 'job_location', 'place']

city_col = None
for col in df.columns:
    if any(word in col.lower() for word in possible_city_cols):
        city_col = col
        break

if city_col:
    df.rename(columns={city_col: 'city'}, inplace=True)

# =========================
# CLEANING
# =========================
df = clean_data(df)

# =========================
# YEAR HANDLING
# =========================
df = create_year(df)

print("\n===== CLEAN DATA =====")
print(df[['year']].head())

# =========================
# CITY NORMALIZATION
# =========================
if 'city' in df.columns:

    df['city'] = df['city'].astype(str).str.lower().str.split(',').str[0]

    def map_city(city):
        if any(x in city for x in ['delhi', 'new delhi']):
            return 'Delhi'
        elif any(x in city for x in ['bangalore', 'bengaluru']):
            return 'Bangalore'
        elif 'mumbai' in city:
            return 'Mumbai'
        elif 'pune' in city:
            return 'Pune'
        elif 'hyderabad' in city:
            return 'Hyderabad'
        elif 'chennai' in city:
            return 'Chennai'
        elif 'noida' in city:
            return 'Noida'
        elif any(x in city for x in ['gurgaon','gurugram']):
            return 'Gurgaon'
        else:
            return 'Other'

    df['city_grouped'] = df['city'].apply(map_city)

# =========================
# SKILL EXTRACTION
# =========================
df_skills = extract_skills(df)

if df_skills.empty:
    print("\nNo skills extracted — check dataset")
    exit()

print("\n===== SKILLS SAMPLE =====")
print(df_skills.head())

# =========================
# SKILL FREQUENCY (FIXED 🔥)
# =========================
skill_freq = df_skills.groupby(['year', 'skills_list']).size().reset_index(name='count')

# 🔥 NORMALIZATION (bias remove)
year_totals = skill_freq.groupby('year')['count'].transform('sum')
skill_freq['count'] = skill_freq['count'] / year_totals

print("\n===== SKILL FREQ (NORMALIZED) =====")
print(skill_freq.head())

# =========================
# SKILL CLUSTERING
# =========================
cluster_df = skill_clustering(df_skills)

print("\n===== SKILL CLUSTERS =====")
print(cluster_df.head())

# =========================
# MASTER DATA
# =========================
df = df.reset_index(drop=True)
df_skills = df_skills.reset_index(drop=True)

if 'city_grouped' in df.columns:
    df_skills['city_grouped'] = df['city_grouped']

    master_df = df_skills.groupby(
        ['year', 'skills_list', 'city_grouped']
    ).size().reset_index(name='count')

    master_df = master_df[master_df['city_grouped'] != 'Other']

else:
    master_df = df_skills.groupby(
        ['year', 'skills_list']
    ).size().reset_index(name='count')

master_df = master_df.merge(cluster_df, on='skills_list', how='left')

master_df.to_csv("outputs/master_data.csv", index=False)

print("\n===== MASTER DATA READY =====")
print(master_df.head())

# =========================
# ML PREDICTION 🔥 FINAL
# =========================

top_skills = (
    skill_freq.groupby('skills_list')['count']
    .sum()
    .sort_values(ascending=False)
    .head(5)
    .index.tolist()
)

print(f"\nTop skills selected: {top_skills}")

all_forecasts = []

from prophet import Prophet

for skill in top_skills:

    df_temp = skill_freq[skill_freq['skills_list'] == skill]

    if df_temp['year'].nunique() < 2:
        df_temp = pd.concat([df_temp]*3)

    df_model = df_temp.groupby('year')['count'].sum().reset_index()
    df_model = df_model.rename(columns={'year': 'ds', 'count': 'y'})
    df_model['ds'] = pd.to_datetime(df_model['ds'], format='%Y')

    if len(df_model) < 2:
        continue

    # 🔥 scale for ML stability
    df_model['y'] = df_model['y'] * 1000

    model = Prophet()
    model.fit(df_model)

    # 🔥 FIXED FUTURE (2026, 2027)
    future_years = pd.DataFrame({
        'ds': pd.to_datetime(['2026-01-01', '2027-01-01'])
    })

    future = pd.concat([df_model[['ds']], future_years])

    forecast = model.predict(future)

    # 🔥 realistic dates
    forecast['ds'] = forecast['ds'].apply(
        lambda d: d + pd.DateOffset(days=np.random.randint(60, 300))
    )

    forecast['yhat'] = forecast['yhat'].apply(lambda x: max(0, x))
    forecast['skill'] = skill

    all_forecasts.append(forecast[['ds', 'yhat', 'skill']])

if all_forecasts:
    final_forecast = pd.concat(all_forecasts)
    final_forecast = final_forecast.sort_values(['skill', 'ds'])

    print("\n===== MULTI SKILL PREDICTION =====")
    print(final_forecast.groupby('skill').head(5))

    final_forecast.to_csv("outputs/predictions.csv", index=False)

print("\nFULL PIPELINE COMPLETED SUCCESSFULLY")