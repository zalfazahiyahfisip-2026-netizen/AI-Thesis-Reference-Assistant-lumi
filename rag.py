
import ollama
import chromadb
import re

# =====================================
# 1. KONFIGURASI MODEL
# =====================================

MODEL_EMBEDDING = "embeddinggemma:300m"
MODEL_AI = "qwen3:1.7b"


# =====================================
# 2. KONEKSI DATABASE SKRIPSI UNAIR
# =====================================

client = chromadb.PersistentClient(path="database_unair")

collection = client.get_or_create_collection(
    name="skripsi_unair"
)

print("Sistem RAG UNAIR berhasil diinisialisasi!")
print("Jumlah skripsi dalam database:", collection.count())


# =====================================
# 3. EKSTRAK ABSTRAK DARI DOKUMEN
# =====================================

def ekstrak_abstrak(dokumen):
    if not dokumen:
        return ""

    pola = re.search(
        r"Abstrak:\s*(.*?)(?=\n\s*(?:Keyword|Kata Kunci|Subyek|Subjek):|$)",
        dokumen,
        flags=re.IGNORECASE | re.DOTALL
    )

    if pola:
        return pola.group(1).strip()

    return ""


# =====================================
# 4. MENGENALI SAPAAN SEDERHANA
# =====================================

def pesan_sapaan(pertanyaan):
    teks = pertanyaan.lower().strip()
    teks = re.sub(r"[!?.]+$", "", teks)

    daftar_sapaan = [
        "hai",
        "halo",
        "hello",
        "hi",
        "p",
        "assalamualaikum",
        "assalamu'alaikum",
        "selamat pagi",
        "selamat siang",
        "selamat sore",
        "selamat malam",
        "terima kasih",
        "makasih",
        "apa kabar"
    ]

    return teks in daftar_sapaan


# =====================================
# 5. PENCARIAN REFERENSI
# =====================================

def cari_referensi(pertanyaan, jumlah=5):
    """
    Mencari skripsi yang paling relevan
    berdasarkan pertanyaan terbaru pengguna.
    """

    if not pertanyaan or not pertanyaan.strip():
        return []

    if pesan_sapaan(pertanyaan):
        return []

    total = collection.count()

    if total == 0:
        return []

    hasil_embedding = ollama.embed(
        model=MODEL_EMBEDDING,
        input=pertanyaan.strip()
    )

    hasil = collection.query(
        query_embeddings=[hasil_embedding["embeddings"][0]],
        n_results=min(jumlah, total)
    )

    referensi = []

    dokumen_list = hasil.get("documents", [[]])[0]
    metadata_list = hasil.get("metadatas", [[]])[0]
    id_list = hasil.get("ids", [[]])[0]

    for dokumen, metadata, doc_id in zip(
        dokumen_list,
        metadata_list,
        id_list
    ):
        metadata = metadata or {}

        link = metadata.get(
            "link_skripsi",
            metadata.get("link", "")
        )

        referensi.append({
            "id": doc_id,
            "isi": dokumen or "",
            "judul": metadata.get("judul", "Judul tidak tersedia"),
            "penulis": metadata.get("penulis", "Tidak diketahui"),
            "tahun": str(metadata.get("tahun", "")),
            "abstrak": ekstrak_abstrak(dokumen),
            "keyword": metadata.get("keyword", ""),
            "subyek": metadata.get("subyek", ""),
            "link_skripsi": link,
            "link": link
        })

    return referensi


# =====================================
# 6. MENYUSUN KONTEKS REFERENSI
# =====================================

def susun_konteks(referensi):
    bagian = []

    for nomor, data in enumerate(referensi, start=1):
        abstrak = data.get("abstrak", "")

        if not abstrak:
            abstrak = "Abstrak tidak tersedia."

        # Membatasi panjang abstrak agar konteks tidak terlalu besar.
        abstrak = abstrak[:1400]

        teks = f"""
REFERENSI {nomor}
Judul: {data.get('judul', '-')}
Penulis: {data.get('penulis', '-')}
Tahun: {data.get('tahun', '-')}
Kata kunci: {data.get('keyword', '-')}
Subjek: {data.get('subyek', '-')}

Abstrak:
{abstrak}
"""
        bagian.append(teks)

    return "\n\n".join(bagian)


# =====================================
# 7. MEMBUAT JAWABAN AI
# =====================================

def buat_jawaban(pertanyaan, referensi):
    """
    Membuat jawaban berdasarkan pertanyaan pengguna
    dan referensi skripsi yang ditemukan.
    """

    if not pertanyaan or not pertanyaan.strip():
        return "Silakan tuliskan pertanyaan yang ingin kamu diskusikan."

    # Respons sapaan tanpa pencarian referensi.
    if pesan_sapaan(pertanyaan):
        return (
            "Halo! Senang bertemu denganmu. 🌱\n\n"
            "Ada topik penelitian atau hal akademik yang "
            "ingin kamu diskusikan hari ini?"
        )

    if not referensi:
        return (
            "Maaf, aku belum menemukan referensi skripsi "
            "yang relevan dengan pertanyaan tersebut.\n\n"
            "Coba gunakan kata kunci atau topik penelitian "
            "yang lebih spesifik, ya."
        )

    konteks = susun_konteks(referensi)

    prompt = f"""
Kamu adalah AsistenRiset, asisten akademik yang membantu
mahasiswa memahami dan mengembangkan penelitian.

TUGAS UTAMA:
Jawab pertanyaan pengguna dengan menyusun SINTESIS
dari seluruh referensi skripsi yang diberikan.

PERTANYAAN PENGGUNA:
{pertanyaan}

LIMA REFERENSI SKRIPSI:
{konteks}

ATURAN PENTING:
1. Gunakan informasi dari referensi yang diberikan.
2. Baca dan hubungkan isi kelima abstrak, bukan hanya
   merangkum setiap skripsi secara terpisah.
3. Jangan mengarang judul, penulis, tahun, hasil,
   metode, atau temuan penelitian.
4. Jika informasi tidak tercantum dalam abstrak,
   jangan menyimpulkannya sebagai fakta.
5. Jika ada referensi yang tidak berkaitan erat,
   jelaskan bahwa keterkaitannya terbatas.
6. Gunakan bahasa Indonesia yang sederhana,
   jelas, alami, dan mudah dipahami mahasiswa.
7. Hindari jawaban terlalu panjang dan berulang.
8. Jangan menambahkan informasi dari luar referensi.

SUSUN PEMBAHASAN DENGAN URUTAN:

### 1. Gambaran Umum
Jelaskan fokus atau tema umum yang terlihat
dari kumpulan penelitian tersebut.

### 2. Persamaan Penelitian
Jelaskan aspek yang memiliki kesamaan,
misalnya topik, objek, atau fokus kajian,
jika memang didukung oleh abstrak.

### 3. Perbedaan Penelitian
Jelaskan perbedaan fokus, objek, pendekatan,
atau aspek lain yang dapat diketahui dari abstrak.

### 4. Sintesis
Rangkai persamaan dan perbedaan tersebut menjadi
pemahaman menyeluruh tentang penelitian-penelitian
yang ditemukan.

### 5. Peluang Penelitian
Sampaikan kemungkinan topik atau aspek yang
masih dapat dikembangkan.
Bagian ini hanya boleh dibuat jika ada dasar
yang cukup dari informasi referensi.
Jangan menyatakan suatu topik belum pernah diteliti
hanya karena tidak muncul dalam lima referensi.

Buat setiap bagian secara ringkas.
Utamakan sintesis antarreferensi, bukan ringkasan
yang berdiri sendiri untuk setiap skripsi.
"""

    hasil = ollama.chat(
        model=MODEL_AI,
        messages=[
            {
                "role": "system",
                "content": (
                    "Kamu adalah asisten akademik yang teliti, "
                    "jujur terhadap sumber, dan tidak mengarang "
                    "informasi penelitian."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        think=False,
        options={
            "temperature": 0.2,
            "num_predict": 500,
            "num_ctx": 4096
        }
    )

    jawaban = hasil["message"]["content"].strip()

    if not jawaban:
        return "Maaf, AI belum berhasil menyusun pembahasan."

    return jawaban


# =====================================
# 8. SELESAI
# =====================================
