"""
automate_Arsyrizkia.py
======================
Otomatisasi data preprocessing dataset Heart Disease (Heart Failure Prediction,
fedesoriano/Kaggle). Tahapan di file ini adalah konversi 1:1 dari eksperimen
manual pada `Eksperimen_Arsyrizkia.ipynb`:

1. Menghapus data duplikat.
2. Menangani "hidden missing values": nilai 0 pada kolom `Cholesterol` dan
   `RestingBP` secara medis tidak mungkin, sehingga dianggap missing lalu
   diimputasi dengan median.
3. Capping outlier numerik dengan metode IQR (1.5 * IQR).
4. One-hot encoding untuk seluruh fitur kategorikal.
5. Standarisasi fitur numerik kontinu dengan StandardScaler.

Output: file CSV yang siap dilatih (fitur terenkode + target `HeartDisease`).
"""

import argparse
import os

import pandas as pd
from sklearn.preprocessing import StandardScaler

TARGET_COL = "HeartDisease"
ZERO_AS_MISSING_COLS = ["Cholesterol", "RestingBP"]
CATEGORICAL_COLS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
NUMERIC_COLS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]


def load_data(path: str) -> pd.DataFrame:
    """Memuat dataset mentah dari file CSV."""
    return pd.read_csv(path)


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Tahap 1 - menghapus baris duplikat."""
    return df.drop_duplicates().reset_index(drop=True)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Tahap 2 - nilai 0 pada kolom medis dianggap missing, diimputasi median."""
    df = df.copy()
    for col in ZERO_AS_MISSING_COLS:
        df[col] = df[col].astype(float).replace(0.0, float("nan"))
        median_value = df[col].median()
        df[col] = df[col].fillna(median_value)
    return df


def cap_outliers_iqr(df: pd.DataFrame, columns=NUMERIC_COLS, factor: float = 1.5) -> pd.DataFrame:
    """Tahap 3 - capping outlier: nilai di luar [Q1 - 1.5*IQR, Q3 + 1.5*IQR] dipangkas."""
    df = df.copy()
    for col in columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Tahap 4 - one-hot encoding fitur kategorikal (drop_first menghindari dummy trap)."""
    return pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True, dtype=int)


def scale_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Tahap 5 - standarisasi fitur numerik kontinu (mean=0, std=1)."""
    df = df.copy()
    scaler = StandardScaler()
    df[NUMERIC_COLS] = scaler.fit_transform(df[NUMERIC_COLS])
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Menjalankan seluruh tahapan preprocessing dan mengembalikan data siap latih."""
    df = drop_duplicates(df)
    df = handle_missing_values(df)
    df = cap_outliers_iqr(df)
    df = encode_categorical(df)
    df = scale_numeric(df)
    return df


def main():
    parser = argparse.ArgumentParser(description="Otomatisasi preprocessing dataset Heart Disease")
    parser.add_argument(
        "--input",
        default=os.path.join("..", "heart_disease_raw", "heart.csv"),
        help="Path file CSV mentah",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("heart_disease_preprocessing", "heart_preprocessed.csv"),
        help="Path file CSV hasil preprocessing",
    )
    args = parser.parse_args()

    raw_df = load_data(args.input)
    print(f"Data mentah        : {raw_df.shape[0]} baris x {raw_df.shape[1]} kolom")

    processed_df = preprocess_data(raw_df)
    print(f"Data siap latih    : {processed_df.shape[0]} baris x {processed_df.shape[1]} kolom")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    processed_df.to_csv(args.output, index=False)
    print(f"Tersimpan ke       : {args.output}")


if __name__ == "__main__":
    main()
