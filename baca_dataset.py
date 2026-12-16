
import pandas as pd
from pathlib import Path

# Lokasi folder dataset
folder_data = Path("data")

# Mencari file CSV selain referensi.csv
file_csv = [
    file for file in folder_data.glob("*.csv")
    if file.name != "referensi.csv"
]

if not file_csv:
    print("Dataset CSV tidak ditemukan.")
else:
    file = file_csv[0]
    df = pd.read_csv(file)

    print("Dataset berhasil dibaca!")
    print("Nama file:", file.name)
    print("Jumlah artikel:", len(df))
    print("Nama kolom:", list(df.columns))

    print("\nContoh 3 artikel:")
    print(df.head(3).to_string(index=False))
