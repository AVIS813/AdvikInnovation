import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Load the data
df_2022 = pd.read_csv(r"C:\Users\antim\Downloads\2022_RR_Weather.csv")
df_2023 = pd.read_csv(r"C:\Users\antim\Downloads\2023_RR_Weather.csv")
df_2024 = pd.read_csv(r"C:\Users\antim\Downloads\2024_RR_Weather.csv")

df = pd.concat([df_2022, df_2023, df_2024], ignore_index=True)
df.columns = df.columns.str.strip()
df['tornado'] = df['tornado'].fillna('no')
df['tornado'] = (df['tornado'].str.strip().str.lower() == 'yes').astype(int)

print("="*60)
print("DATASET LOADED")
print("="*60)
print(f"Total records: {len(df)}")
print(f"Tornado occurrences: {df['tornado'].sum()}")

feature_columns = ['tavg', 'tmin', 'tmax', 'prcp', 'wspd', 'pres']
df_model = df[feature_columns + ['tornado']].copy()

for col in feature_columns:
    df_model[col] = df_model[col].fillna(df_model[col].median())


X = df_model[feature_columns]
y = df_model['tornado']

# Standardize features to avoid numerical issues
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=feature_columns)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42, stratify=None)

print("")
print(f"Training set: {len(X_train)} records ({y_train.sum()} tornados)")
print(f"Test set: {len(X_test)} records ({y_test.sum()} tornados)")

if y_train.sum() == 0:
    print("")
    print("WARNING: No tornado in training set. Adjusting split...")
    for seed in range(100):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=seed, stratify=None)
        if y_train.sum() > 0:
            print(f"Found valid split with random_state={seed}")
            print(f"Training set: {len(X_train)} records ({y_train.sum()} tornados)")
            print(f"Test set: {len(X_test)} records ({y_test.sum()} tornados)")
            break

model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

print("")
print("="*60)
print("MODEL TRAINED SUCCESSFULLY!")
print("="*60)

print("")
print("Feature Importance:")
#for feature, coef in zip(feature_columns, model.coef_):
#    print(f"  {feature:6s}: {coef:8.4f}")

print("")
print("="*60)
print("EXAMPLE PREDICTION")
print("="*60)

new_weather = pd.DataFrame({
    'tavg': [20.0],
    'tmin': [15.0],
    'tmax': [25.0],
    'prcp': [10.0],
    'wspd': [25.0],
    'pres': [1010.0]
})

# Scale the input using the same scaler
new_weather_scaled = scaler.transform(new_weather)

tornado_probability = model.predict_proba(new_weather_scaled)[0, 1]
print("")
print("Input weather conditions:")
print(new_weather.to_string(index=False))
print("")
print(f"Tornado Probability: {tornado_probability:.4f} ({tornado_probability*100:.2f}%)")

print("")
print("="*60)
print("MAKE YOUR OWN PREDICTIONS")
print("="*60)
print("Enter weather values (or press Ctrl+C to exit):")
print("")

while True:
    try:
        tavg = float(input("Average temperature (C): "))
        tmin = float(input("Minimum temperature (C): "))
        tmax = float(input("Maximum temperature (C): "))
        prcp = float(input("Precipitation (mm): "))
        wspd = float(input("Wind speed (km/h): "))
        pres = float(input("Atmospheric pressure (hPa): "))

        user_weather = pd.DataFrame({
            'tavg': [tavg],
            'tmin': [tmin],
            'tmax': [tmax],
            'prcp': [prcp],
            'wspd': [wspd],
            'pres': [pres]
        })

        # Scale the input
        user_weather_scaled = scaler.transform(user_weather)

        probability = model.predict_proba(user_weather_scaled)[0, 1]
        print("")
        print(f"Tornado Probability: {probability:.4f} ({probability*100:.2f}%)")

        if probability < 0.4:
            print("  Risk Level: Very Low")
        elif probability < 0.5:
            print("  Risk Level: Low")
        elif probability < 0.6:
            print("  Risk Level: Moderate")
        elif probability < 0.53:
            print("  Risk Level: High")
        else:
            print("  Risk Level: High")
        print("")




    except KeyboardInterrupt:
        print("")
        print("")
        print("Exiting. Thank you!")
        break
    except ValueError:
        print("Invalid input. Please enter numeric values.")
        print("")