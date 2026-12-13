import re
import nltk

# Download stopwords bahasa Inggris jika belum tersedia
try:
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words("english"))


def preprocessing_teks(teks):
    """
    Membersihkan teks ulasan sebelum diproses oleh model AI.
    """

    # Mengubah teks menjadi string dan huruf kecil
    teks = str(teks).lower()

    # Menghapus URL
    teks = re.sub(r"http\S+|www\S+", "", teks)

    # Menghapus angka
    teks = re.sub(r"\d+", "", teks)

    # Menghapus karakter selain huruf Inggris
    teks = re.sub(r"[^a-z\s]", " ", teks)

    # Menghapus spasi berlebih
    teks = re.sub(r"\s+", " ", teks).strip()

    # Menghapus stopwords bahasa Inggris
    kata = [
        word for word in teks.split()
        if word not in stop_words
    ]

    return " ".join(kata)
