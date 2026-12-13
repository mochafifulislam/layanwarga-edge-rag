import json
import time
import joblib
import numpy as np
import onnxruntime as ort
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="LayanWarga — Asisten Offline Layanan Publik & Administrasi",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1220px; }

.hero-banner {
    background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%);
    color: #f8fafc; padding: 1.45rem 1.75rem; border-radius: 16px; margin-bottom: 1.2rem;
    border: 1px solid rgba(129, 140, 248, 0.3);
}
.hero-title { font-size: 1.6rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; color: #ffffff; }
.hero-sub { font-size: 0.92rem; color: #c7d2fe; margin-top: 0.35rem; }
.badge-edge {
    display: inline-block; background: rgba(99, 102, 241, 0.22); color: #a5b4fc;
    padding: 0.22rem 0.7rem; border-radius: 999px; font-size: 0.73rem; font-weight: 700;
    border: 1px solid rgba(129, 140, 248, 0.4); margin-bottom: 0.5rem;
}
.empty-state {
    background: #1e293b; border: 2px dashed #475569; border-radius: 16px;
    padding: 2.5rem 1.6rem; text-align: center; color: #e2e8f0; margin-top: 0.4rem;
}
.doc-card {
    background: #ffffff; border-radius: 14px; padding: 1.35rem 1.55rem;
    border-left: 7px solid #4f46e5; border-top: 1px solid #cbd5e1;
    border-right: 1px solid #cbd5e1; border-bottom: 1px solid #cbd5e1;
    box-shadow: 0 4px 14px rgba(0,0,0,0.08); margin-bottom: 1rem;
}
.meta-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px; margin: 0.85rem 0;
}
.meta-box {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.65rem 0.85rem;
}
.step-row {
    background: #eef2ff; border-left: 4px solid #4f46e5; padding: 0.6rem 0.85rem;
    border-radius: 6px; margin-bottom: 0.5rem; font-size: 0.89rem; color: #0f172a;
}
.source-tag {
    display: inline-block; background: #f1f5f9; color: #334155; padding: 0.25rem 0.65rem;
    border-radius: 6px; font-size: 0.78rem; font-weight: 600; border: 1px solid #cbd5e1;
}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_rag_assets():
    with open("data/layanan_publik.json", "r", encoding="utf-8") as f:
        docs = json.load(f)
    vec = joblib.load("outputs/tfidf_vectorizer.pkl")
    tfidf_mat = joblib.load("outputs/tfidf_matrix.pkl")
    doc_emb = joblib.load("outputs/doc_embeddings.pkl")
    sess = ort.InferenceSession("outputs/semantic_proj_int8.onnx", providers=["CPUExecutionProvider"])
    return docs, vec, tfidf_mat, doc_emb, sess

DOCUMENTS, vectorizer, tfidf_matrix, doc_embeddings, onnx_sess = load_rag_assets()

if "active_query" not in st.session_state:
    st.session_state.active_query = ""

QUICK_QUESTIONS = [
    "Syarat dan biaya mengurus e-KTP yang hilang atau rusak",
    "Cara membuat Akta Kelahiran bayi baru lahir",
    "Pindah domisili antar kota apakah masih perlu pengantar RT/RW?",
    "Cara daftar BPJS Kesehatan mandiri dan besaran iurannya",
    "Alur rujukan BPJS dari Puskesmas ke Rumah Sakit",
    "Cara bikin NIB untuk usaha mikro / UMKM secara gratis",
    "Syarat mencairkan saldo JHT BPJS Ketenagakerjaan setelah resign"
]

def retrieve_hybrid(query: str, top_k: int = 2):
    t0 = time.perf_counter()
    q_tfidf = vectorizer.transform([query]).toarray().astype(np.float32)
    q_emb = onnx_sess.run(None, {"float_input": q_tfidf})[0]

    lex_scores = cosine_similarity(q_tfidf, tfidf_matrix)[0]
    sem_scores = cosine_similarity(q_emb, doc_embeddings)[0]
    hybrid_scores = 0.65 * lex_scores + 0.35 * np.maximum(0.0, sem_scores)

    ranked_idx = np.argsort(hybrid_scores)[::-1][:top_k]
    results = []
    for idx in ranked_idx:
        if hybrid_scores[idx] > 0.05:
            results.append((DOCUMENTS[idx], float(hybrid_scores[idx])))

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return results, latency_ms

st.markdown('<div class="hero-banner"><div class="badge-edge">● 100% ON-DEVICE HYBRID RAG • ZERO-HALLUCINATION GROUNDED RETRIEVAL</div><div class="hero-title">LayanWarga — Panduan Offline Administrasi & Layanan Publik</div><div class="hero-sub">Cek syarat dokumen, biaya resmi (Rp 0), alur pengurusan, dan dasar hukum KTP, KK, BPJS, hingga NIB UMKM tanpa kuota internet.</div></div>', unsafe_allow_html=True)

col_left, col_right = st.columns([1, 1.3], gap="large")

with col_left:
    st.markdown("#### 1. Ajukan Pertanyaan atau Pilih Topik")
    user_q = st.text_input(
        "Ketik kebutuhan layanan publik Anda:",
        value=st.session_state.active_query,
        placeholder="Contoh: syarat ganti ktp hilang, daftar bpjs mandiri, bikin nib..."
    )
    if st.button("🔍 Cari Panduan Resmi", type="primary", use_container_width=True):
        st.session_state.active_query = user_q.strip()

    st.markdown("**Atau pilih pertanyaan yang paling sering dicari warga:**")
    for q_preset in QUICK_QUESTIONS:
        if st.button(f"📌 {q_preset}", use_container_width=True):
            st.session_state.active_query = q_preset

with col_right:
    st.markdown("#### 2. Panduan Resmi & Checklist Persyaratan")
    query_now = st.session_state.active_query.strip()

    if not query_now:
        st.markdown('<div class="empty-state"><div style="font-size:2.2rem; margin-bottom:0.5rem;">🏛️</div><div style="font-size:1.1rem; font-weight:700; color:#ffffff;">Belum Ada Layanan yang Dicari</div><div style="font-size:0.9rem; margin-top:0.4rem; color:#cbd5e1;">Ketik pertanyaan Anda di kotak pencarian sebelah kiri atau klik salah satu <b>topik populer</b> untuk menampilkan syarat berkas, biaya resmi, dan langkah pengurusan.</div></div>', unsafe_allow_html=True)
    else:
        hits, lat_ms = retrieve_hybrid(query_now, top_k=2)
        if not hits:
            st.warning("⚠️ Topik belum ditemukan dalam basis pengetahuan terkurasi. Coba gunakan kata kunci seperti **KTP, Akta Kelahiran, Pindah Domisili, BPJS, Rujukan, NIB, atau JHT**.")
        else:
            st.caption(f"⚡ Ditemukan **{len(hits)} panduan resmi** terverifikasi secara lokal dalam **{lat_ms:.2f} ms** (tanpa halusinasi AI).")
            top_doc, top_score = hits[0]

            card_html = (
                f'<div class="doc-card">'
                f'<div style="display:flex; justify-content:space-between; align-items:flex-start; gap:10px;">'
                f'<div><span style="font-size:0.75rem; font-weight:700; color:#4f46e5; text-transform:uppercase;">{top_doc["category"]}</span>'
                f'<div style="font-size:1.22rem; font-weight:800; color:#0f172a; margin-top:2px;">{top_doc["title"]}</div></div>'
                f'<span style="background:#e0e7ff; color:#3730a3; padding:0.2rem 0.6rem; border-radius:999px; font-size:0.74rem; font-weight:700; white-space:nowrap;">Relevansi {min(99, int(top_score*100))}%</span></div>'
                f'<div class="meta-grid">'
                f'<div class="meta-box"><div style="font-size:0.72rem; color:#64748b; font-weight:700;">INSTANSI PELAKSANA</div><div style="font-size:0.86rem; color:#0f172a; font-weight:600; margin-top:2px;">{top_doc["agency"]}</div></div>'
                f'<div class="meta-box"><div style="font-size:0.72rem; color:#64748b; font-weight:700;">BIAYA RESMI</div><div style="font-size:0.86rem; color:#059669; font-weight:700; margin-top:2px;">{top_doc["fee"]}</div></div>'
                f'<div class="meta-box"><div style="font-size:0.72rem; color:#64748b; font-weight:700;">ESTIMASI WAKTU</div><div style="font-size:0.86rem; color:#0f172a; font-weight:600; margin-top:2px;">{top_doc["sla"]}</div></div>'
                f'</div>'
                f'<div style="margin-top:0.5rem;"><span class="source-tag">📜 Dasar Hukum: {top_doc["source"]}</span></div>'
                f'</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)

            st.markdown("##### ✅ Checklist Dokumen Persyaratan (Centang Sebelum Berangkat):")
            for idx_req, req in enumerate(top_doc["requirements"]):
                st.checkbox(req, key=f"chk_{top_doc['id']}_{idx_req}")

            st.markdown("##### 🪜 Alur Langkah Pengurusan:")
            for idx_step, step in enumerate(top_doc["steps"], start=1):
                st.markdown(f'<div class="step-row"><b>Langkah {idx_step}:</b> {step}</div>', unsafe_allow_html=True)

            if len(hits) > 1:
                sec_doc, _ = hits[1]
                with st.expander(f"🔎 Layanan Terkait Lainnya: {sec_doc['title']}", expanded=False):
                    st.write(f"**Instansi:** {sec_doc['agency']} | **Biaya:** {sec_doc['fee']}")
                    for r in sec_doc["requirements"]:
                        st.markdown(f"- {r}")
