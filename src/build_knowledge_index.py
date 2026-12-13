import json
import os
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from onnxruntime.quantization import quantize_dynamic, QuantType

DOCUMENTS = [
    {
        "id": "DUK-01",
        "category": "Administrasi Kependudukan (Dukcapil)",
        "title": "Pembuatan & Perekaman KTP Elektronik (e-KTP) Baru",
        "agency": "Dinas Kependudukan dan Pencatatan Sipil (Disdukcapil) Kabupaten/Kota",
        "fee": "Gratis (Rp 0 — Pasal 79A UU No. 24 Tahun 2013)",
        "sla": "1–3 Hari Kerja (tergantung ketersediaan blangko)",
        "keywords": "ktp baru e-ktp perekaman usia 17 tahun kartu tanda penduduk dukcapil",
        "requirements": [
            "Telah berusia 17 tahun atau sudah/pernah menikah.",
            "Fotokopi Kartu Keluarga (KK) terbaru.",
            "Dokumen perjalanan/paspor (khusus WNA dengan izin tinggal tetap)."
        ],
        "steps": [
            "Datang ke kantor Kecamatan atau Mal Pelayanan Publik (MPP) / Disdukcapil setempat.",
            "Serahkan fotokopi KK ke petugas loket verifikasi.",
            "Lakukan pengambilan foto wajah, tanda tangan digital, serta pemindaian sidik jari dan iris mata.",
            "Terima tanda bukti perekaman untuk pengambilan fisik e-KTP atau aktivasi Identitas Kependudukan Digital (IKD)."
        ],
        "source": "Permendagri No. 72 Tahun 2022 & UU No. 24 Tahun 2013"
    },
    {
        "id": "DUK-02",
        "category": "Administrasi Kependudukan (Dukcapil)",
        "title": "Penggantian e-KTP Hilang atau Rusak",
        "agency": "Disdukcapil / Mal Pelayanan Publik",
        "fee": "Gratis (Rp 0)",
        "sla": "1 Hari Kerja (langsung cetak jika blangko tersedia)",
        "keywords": "ktp hilang ktp rusak ganti ktp patah buram surat kehilangan polisi",
        "requirements": [
            "Surat Keterangan Kehilangan dari Kepolisian (khusus kasus hilang).",
            "Fisik e-KTP lama (khusus kasus rusak/terkelupas/patah).",
            "Fotokopi Kartu Keluarga (KK)."
        ],
        "steps": [
            "Jika hilang, buat Surat Tanda Penerimaan Laporan Kehilangan di Polsek terdekat terlebih dahulu.",
            "Bawa surat kehilangan (atau fisik KTP rusak) beserta fotokopi KK ke loket Disdukcapil.",
            "Petugas mencetak ulang e-KTP sesuai data biometrik yang sudah tersimpan tanpa perekaman ulang."
        ],
        "source": "Permendagri No. 109 Tahun 2019"
    },
    {
        "id": "DUK-03",
        "category": "Administrasi Kependudukan (Dukcapil)",
        "title": "Penerbitan Akta Kelahiran Baru",
        "agency": "Disdukcapil Kabupaten/Kota",
        "fee": "Gratis (Rp 0)",
        "sla": "1–2 Hari Kerja",
        "keywords": "akta kelahiran bayi baru lahir surat keterangan lahir buku nikah kk",
        "requirements": [
            "Surat Keterangan Kelahiran dari Dokter/Bidan/Rumah Sakit/Puskesmas.",
            "Fotokopi Buku Nikah / Kutipan Akta Perkawinan orang tua (dilegalisir atau tunjukkan aslinya).",
            "Kartu Keluarga (KK) asli orang tua untuk pembaruan anggota keluarga.",
            "Fotokopi e-KTP kedua orang tua."
        ],
        "steps": [
            "Ajukan permohonan melalui aplikasi layanan online Disdukcapil daerah atau datang langsung ke loket.",
            "Unggah/serahkan berkas persyaratan asli untuk verifikasi operator.",
            "Dokumen Akta Kelahiran dan KK baru diterbitkan dalam format PDF ber-TTE (Tanda Tangan Elektronik) yang dapat dicetak mandiri di kertas HVS A4 80 gram."
        ],
        "source": "Perpres No. 96 Tahun 2018 tentang Persyaratan dan Tata Cara Pendaftaran Penduduk"
    },
    {
        "id": "DUK-04",
        "category": "Administrasi Kependudukan (Dukcapil)",
        "title": "Surat Pindah Domisili Antar Kabupaten/Kota (SKPWNI)",
        "agency": "Disdukcapil Daerah Asal & Daerah Tujuan",
        "fee": "Gratis (Rp 0)",
        "sla": "1–3 Hari Kerja",
        "keywords": "pindah domisili skpwni pindah alamat pindah kota ubah kk",
        "requirements": [
            "Kartu Keluarga (KK) asli daerah asal.",
            "e-KTP asli pemohon.",
            "Alamat lengkap tujuan pindah (RT/RW, Kelurahan, Kecamatan, Kabupaten/Kota)."
        ],
        "steps": [
            "Tidak perlu lagi surat pengantar RT/RW/Kelurahan sesuai Perpres 96/2018.",
            "Ajukan penerbitan Surat Keterangan Pindah Warga Negara Indonesia (SKPWNI) di Disdukcapil asal.",
            "Bawa SKPWNI ke Disdukcapil daerah tujuan untuk penerbitan KK dan e-KTP alamat baru."
        ],
        "source": "Perpres No. 96 Tahun 2018 Pasal 25"
    },
    {
        "id": "BPJS-01",
        "category": "Jaminan Kesehatan (BPJS Kesehatan)",
        "title": "Pendaftaran Peserta Baru BPJS Kesehatan Mandiri (PBPU)",
        "agency": "BPJS Kesehatan (Kanal Mobile JKN / PANDAWA / Kantor Cabang)",
        "fee": "Iuran Bulanan: Kelas III Rp 35.000 (disubsidi Rp 7.000), Kelas II Rp 100.000, Kelas I Rp 150.000",
        "sla": "Aktivasi kartu setelah 14 hari kalender sejak pendaftaran & pembayaran pertama",
        "keywords": "daftar bpjs kesehatan mandiri mobile jkn pandawa iuran kelas 1 2 3",
        "requirements": [
            "Kartu Keluarga (KK) dan e-KTP seluruh anggota keluarga yang terdaftar dalam satu KK.",
            "Buku tabungan (BRI, BNI, Mandiri, BTN, atau BCA) untuk pendaftaran autodebit.",
            "Nomor ponsel aktif dan alamat email."
        ],
        "steps": [
            "Unduh aplikasi Mobile JKN atau hubungi layanan WhatsApp PANDAWA BPJS Kesehatan (08118165165).",
            "Pilih menu Pendaftaran Peserta Baru dan masukkan NIK sesuai KK (pendaftaran wajib mencakup seluruh anggota dalam satu KK).",
            "Pilih Fasilitas Kesehatan Tingkat Pertama (FKTP — Puskesmas/Klinik) terdekat dan kelas rawat.",
            "Lakukan pembayaran iuran pertama setelah masa tunggu 14 hari kalender agar kartu aktif."
        ],
        "source": "Perpres No. 64 Tahun 2020 tentang Jaminan Kesehatan"
    },
    {
        "id": "BPJS-02",
        "category": "Jaminan Kesehatan (BPJS Kesehatan)",
        "title": "Alur Rujukan Berjenjang dari Puskesmas/Klinik ke Rumah Sakit",
        "agency": "FKTP (Puskesmas/Klinik) & Rumah Sakit Rujukan",
        "fee": "Ditanggung penuh oleh BPJS Kesehatan sesuai indikasi medis",
        "sla": "Surat rujukan berlaku selama 90 hari kalender",
        "keywords": "rujukan bpjs puskesmas rumah sakit poli spesialis gawat darurat igd",
        "requirements": [
            "Kartu JKN-KIS aktif (fisik atau digital di Mobile JKN) dan e-KTP.",
            "Surat Rujukan elektronik dari FKTP terdaftar (kecuali kondisi gawat darurat medis di IGD).",
            "Nomor antrean online melalui fitur Pendaftaran Pelayanan di Mobile JKN."
        ],
        "steps": [
            "Periksakan keluhan terlebih dahulu ke FKTP tempat Anda terdaftar (Puskesmas/Klinik).",
            "Jika dokter FKTP menilai perlu penanganan dokter spesialis, sistem menerbitkan Surat Rujukan online ke RS tujuan.",
            "Ambil nomor antrean poli spesialis melalui aplikasi Mobile JKN sebelum datang ke rumah sakit.",
            "Catatan: Dalam kondisi gawat darurat medis (mengancam nyawa), pasien dapat langsung menuju IGD RS mana pun tanpa surat rujukan."
        ],
        "source": "Permenkes No. 1 Tahun 2012 & Panduan Layanan JKN"
    },
    {
        "id": "UMKM-01",
        "category": "Perizinan Usaha & UMKM (OSS RBA)",
        "title": "Pembuatan Nomor Induk Berusaha (NIB) Perseorangan / UMKM",
        "agency": "Kementerian Investasi / BKPM (Portal OSS RBA) & DPMPTSP",
        "fee": "Gratis (Rp 0)",
        "sla": "Terbit instan dalam ±15–30 menit secara daring",
        "keywords": "nib nomor induk berusaha oss umkm izin usaha mikro kecil kbli",
        "requirements": [
            "e-KTP dan NIK pemilik usaha.",
            "Nomor Pokok Wajib Pajak (NPWP) pribadi (jika sudah memiliki).",
            "Alamat email aktif dan nomor WhatsApp.",
            "Informasi bidang usaha (kode KBLI 5 digit), lokasi usaha, dan perkiraan modal usaha."
        ],
        "steps": [
            "Buka portal resmi oss.go.id dan pilih Daftar -> Skala Usaha UMK (Usaha Mikro dan Kecil).",
            "Lakukan verifikasi data diri menggunakan NIK dan email.",
            "Isi detail kegiatan usaha, pilih kode KBLI yang sesuai (misal: industri makanan ringan atau perdagangan eceran), serta lengkapi pernyataan mandiri.",
            "Klik Terbitkan NIB; dokumen NIB sekaligus berlaku sebagai Tanda Daftar Perusahaan (TDP) dan akses pengajuan Sertifikat Halal / P-IRT."
        ],
        "source": "PP No. 5 Tahun 2021 tentang Penyelenggaraan Perizinan Berusaha Berbasis Risiko"
    },
    {
        "id": "NKR-01",
        "category": "Ketenagakerjaan & Jaminan Sosial (BPJamsostek)",
        "title": "Klaim Pencairan Jaminan Hari Tua (JHT) Resign / Habis Kontrak",
        "agency": "BPJS Ketenagakerjaan (Aplikasi JMO / Lapak Asik)",
        "fee": "Gratis (Rp 0 — dana ditransfer langsung ke rekening peserta)",
        "sla": "1 Hari Kerja via JMO (saldo < Rp 10 juta) atau 5 Hari Kerja via Lapak Asik",
        "keywords": "jht bpjs ketenagakerjaan cairkan jht resign paklaring lapak asik jmo",
        "requirements": [
            "Kartu Peserta BPJS Ketenagakerjaan (KPJ).",
            "e-KTP dan Kartu Keluarga (KK).",
            "Surat Keterangan Berhenti Bekerja (Paklaring) atau surat habis kontrak dari perusahaan.",
            "Buku tabungan aktif atas nama peserta sendiri dan NPWP (untuk saldo di atas Rp 50 juta)."
        ],
        "steps": [
            "Pastikan status kepesertaan sudah nonaktif minimal 1 bulan sejak berhenti bekerja.",
            "Untuk saldo di bawah Rp 10 juta, ajukan langsung melalui aplikasi Jamsostek Mobile (JMO) dengan verifikasi biometrik wajah.",
            "Untuk saldo di atas Rp 10 juta, unggah dokumen melalui portal lapakasik.bpjsketenagakerjaan.go.id dan ikuti wawancara video call singkat."
        ],
        "source": "Permenaker No. 4 Tahun 2022 tentang Tata Cara dan Persyaratan Pembayaran Manfaat JHT"
    }
]

def build_and_export():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    with open("data/layanan_publik.json", "w", encoding="utf-8") as f:
        json.dump(DOCUMENTS, f, ensure_ascii=False, indent=2)

    corpus = [
        f"{d['category']} {d['title']} {d['keywords']} {' '.join(d['requirements'])} {' '.join(d['steps'])}"
        for d in DOCUMENTS
    ]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    tfidf_matrix = vectorizer.fit_transform(corpus).astype(np.float32)

    n_comp = min(6, tfidf_matrix.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    norm = Normalizer(copy=False)
    dense_projector = make_pipeline(svd, norm)
    doc_embeddings = dense_projector.fit_transform(tfidf_matrix).astype(np.float32)

    joblib.dump(vectorizer, "outputs/tfidf_vectorizer.pkl")
    joblib.dump(tfidf_matrix, "outputs/tfidf_matrix.pkl")
    joblib.dump(doc_embeddings, "outputs/doc_embeddings.pkl")

    # Ekspor proyeksi semantik SVD+Normalizer ke ONNX INT8
    initial_type = [("float_input", FloatTensorType([None, tfidf_matrix.shape[1]]))]
    onnx_model = convert_sklearn(dense_projector, initial_types=initial_type, target_opset=15)
    fp32_path = "outputs/semantic_proj_fp32.onnx"
    int8_path = "outputs/semantic_proj_int8.onnx"
    with open(fp32_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)
    print(f"Indexed {len(DOCUMENTS)} official service documents.")
    print(f"Semantic ONNX INT8 model size: {os.path.getsize(int8_path)/1024:.2f} KB")

if __name__ == "__main__":
    build_and_export()
