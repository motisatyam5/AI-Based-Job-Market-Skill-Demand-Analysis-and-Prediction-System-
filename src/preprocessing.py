import pandas as pd
import numpy as np

# -----------------------------
# CLEAN DATA
# -----------------------------
def clean_data(df):
    df = df.copy()

    # standardize column names
    df.columns = df.columns.str.strip().str.lower()

    # remove duplicates
    df = df.drop_duplicates()

    # fill missing values
    df = df.fillna("")

    return df


# -----------------------------
# SMART YEAR HANDLING (FINAL)
# -----------------------------
def create_year(df):
    df = df.copy()

    # -----------------------------
    # CASE 1: year already exists ✅
    # -----------------------------
    if 'year' in df.columns:
        print("Using existing 'year' column")

        # 🔥 FIX: ensure valid range only
        df['year'] = pd.to_numeric(df['year'], errors='coerce')
        df = df[df['year'].between(2022, 2025)]

        # 🔥 FIX: balance shuffle (important)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        return df

    # -----------------------------
    # CASE 2: date column exists ✅
    # -----------------------------
    possible_date_cols = ['date', 'posted_date', 'job_posted', 'post_time', 'jobuploaded']

    for col in df.columns:
        if any(x in col.lower() for x in possible_date_cols):
            try:
                df['year'] = pd.to_datetime(df[col], errors='coerce').dt.year

                if df['year'].notna().sum() > 0:
                    df['year'] = df['year'].fillna(method='ffill').fillna(method='bfill')
                    df['year'] = df['year'].astype(int)

                    # 🔥 FIX: limit to required range
                    df = df[df['year'].between(2022, 2025)]

                    print(f"Year extracted from column: {col}")
                    return df
            except:
                pass

    # -----------------------------
    # CASE 3: create synthetic 🔥
    # -----------------------------
    print("Creating balanced synthetic year")

    years = [2022, 2023, 2024, 2025]

    # 🔥 PERFECT BALANCE
    df['year'] = np.tile(years, len(df)//len(years) + 1)[:len(df)]
    np.random.shuffle(df['year'].values)

    return df