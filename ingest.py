
import pandas as pd
import ollama
import chromadb
import os

# =====================================
# 1. KONFIGURASI
# =====================================

FILE_CSV = "data/skripsi_unair.csv"
MODEL_EMBEDDING = "embeddinggemma:300m"

# Database baru, terpisah dari database dummy
client = chromadb.PersistentClient(
    path="database_unair"
)

collection = client.get_or_create_collection(
    name="skripsi_unair"
)

# =====================================
# 2. MEMBACA DATA CSV
# =====================================

print("Membaca database skripsi UNAIR...")

df = pd.read_csv(FILE_CSV)

# Membersihkan nama kolom
df.columns = df.columns.str.strip().str.upper()

kolom_wajib = [
    "JUDUL",
    "PENULIS",
    "TAHUN",
    "ABSTRAK",
    "KEYWORD",
    "SUBYEK",
    "LINK SKRIPSI"
]

for kolom in kolom_wajib:
    if kolom not in df.columns:
        raise ValueError(
            f"Kolom {kolom} tidak ditemukan dalam CSV."
        )

df = df.fillna("")

print("Jumlah data ditemukan:", len(df))

# =====================================
# 3. MEMASUKKAN DATA KE DATABASE
# =====================================

for indeks, row in df.iterrows():

    nomor = indeks + 1

    judul = str(row["JUDUL"]).strip()
    penulis = str(row["PENULIS"]).strip()
    tahun = str(row["TAHUN"]).strip()
    abstrak = str(row["ABSTRAK"]).strip()
    keyword = str(row["KEYWORD"]).strip()
    subyek = str(row["SUBYEK"]).strip()
    link = str(row["LINK SKRIPSI"]).strip()

    teks = f"""
    Judul: {judul}
    Penulis: {penulis}
    Tahun: {tahun}
    Abstrak: {abstrak}
    Keyword: {keyword}
    Subyek: {subyek}
    Link Skripsi: {link}
    """

    hasil_embedding = ollama.embed(
        model=MODEL_EMBEDDING,
        input=teks
    )

    collection.upsert(
        ids=[f"skripsi_{nomor:04d}"],
        documents=[teks],
        embeddings=[
            hasil_embedding["embeddings"][0]
        ],
        metadatas=[{
            "judul": judul,
            "penulis": penulis,
            "tahun": tahun,
            "keyword": keyword,
            "subyek": subyek,
            "link_skripsi": link
        }]
    )

    print(
        f"[{nomor}/{len(df)}] Berhasil: {judul}"
    )

# =====================================
# 4. VERIFIKASI DATABASE
# =====================================

print("\n=================================")
print("PROSES IMPORT SELESAI!")
print("=================================")

print(
    "Jumlah skripsi dalam database:",
    collection.count()
)
