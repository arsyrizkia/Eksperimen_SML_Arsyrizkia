# Eksperimen_SML_Arsyrizkia

Kriteria 1 — Proyek Akhir kelas **Membangun Sistem Machine Learning** (Dicoding).

Dataset: [Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) (918 baris × 12 kolom, klasifikasi biner penyakit jantung).

## Struktur

```
├── .github/workflows/preprocessing.yml     # workflow otomatisasi preprocessing
├── heart_disease_raw/heart.csv             # dataset mentah
└── preprocessing/
    ├── Eksperimen_Arsyrizkia.ipynb          # eksperimen manual (template MSML): load, EDA, preprocessing
    ├── automate_Arsyrizkia.py               # otomatisasi preprocessing (konversi dari notebook)
    └── heart_disease_preprocessing/
        └── heart_preprocessed.csv           # dataset siap latih
```

## Menjalankan preprocessing otomatis

```bash
cd preprocessing
python automate_Arsyrizkia.py --input ../heart_disease_raw/heart.csv --output heart_disease_preprocessing/heart_preprocessed.csv
```

Workflow GitHub Actions (`Preprocessing Otomatis`) berjalan setiap kali dataset mentah / script otomatisasi berubah (atau dipicu manual), lalu meng-commit dataset hasil preprocessing terbaru ke repository dan mengunggahnya sebagai artifact.
