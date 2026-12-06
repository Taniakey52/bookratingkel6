# BookPulse (Streamlit)

Porting dari aplikasi R Shiny BookPulse ke Python Streamlit, sudah dibundel bersama `df_model_ready.csv`.

## Isi Paket
- `app.py` — Dashboard interaktif (Beranda & Tren, Rekomendasi Hibrida SVD, Analisis Asosiasi Apriori 1->1, Katalog Lengkap)
- `df_model_ready.csv` — Dataset siap pakai (144.590 baris, 12 kolom)
- `requirements.txt` — Dependensi ringan tanpa `mlxtend`
- `.streamlit/config.toml` — Tema gelap Midnight Navy

## Cara Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

`app.py` otomatis membaca `df_model_ready.csv` dari folder yang sama.
