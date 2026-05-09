from prophet import Prophet
import pandas as pd
import sys
sys.stdout.reconfigure(encoding='utf-8')

def train_prophet(skill_freq, skill_name):

    df = skill_freq[skill_freq['skills_list'] == skill_name]

    df = df.groupby('year')['count'].sum().reset_index()

    # 🔥 SAFETY CHECK
    if len(df) < 2:
        print(f"\nNot enough data for '{skill_name}' - skipping ML")
        return pd.DataFrame()

    df = df.rename(columns={'year': 'ds', 'count': 'y'})
    df['ds'] = pd.to_datetime(df['ds'], format='%Y')

    model = Prophet()
    model.fit(df)

    future = model.make_future_dataframe(periods=3, freq='YE')
    forecast = model.predict(future)

    forecast['yhat'] = forecast['yhat'].apply(lambda x: max(0, x))

    return forecast[['ds', 'yhat']]