# Project 3 Data Sains - BPNN (Klasifikasi & Regresi)

## Dataset (unduh manual, taruh di folder `data/`)
| Tugas | Dataset | File | Sumber |
|---|---|---|---|
| Regresi | Combined Cycle Power Plant (9.568 data, 2006-2011) | `Folds5x2_pp.xlsx` | https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant |
| Klasifikasi | Electrical Grid Stability Simulated Data (10.000 data) | `Data_for_UCI_named.csv` | https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data |

## Menjalankan
```
pip install -r requirements.txt
python train_regresi.py          # hasil: models/, hasil/eksperimen_regresi.csv, grafik
python train_klasifikasi.py      # hasil: models/, hasil/eksperimen_klasifikasi.csv, grafik
streamlit run app.py
```
Model terbaik dipilih dari metrik VALIDASI; angka pada data UJI dilaporkan untuk semua eksperimen.
Konfigurasi eksperimen ada di dict `EKSPERIMEN` pada tiap skrip train (ubah sesuai kebutuhan).
