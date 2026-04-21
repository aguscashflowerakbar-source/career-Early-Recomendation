import streamlit as st
import numpy as np
import pandas as pd
import joblib
model = joblib.load("model.pkl")
print(model.classes_)
import plotly.graph_objects as go

# ── PAGE CONFIG ─────────────────────────────────────────────
st.set_page_config(
    page_title="Elite Career Path Finder",
    page_icon="💎",
    layout="wide"
)

# ── ELITE CUSTOM CSS ──────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #050510;
        color: #E0E0E0;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0A0A1A;
        border-right: 1px solid #D4AF37;
    }
    
    /* Metric cards */
    div[data-testid="stMetricValue"] {
        color: #D4AF37;
        font-family: 'serif';
        font-weight: bold;
    }
    
    /* Success/Info box premium feel */
    .stAlert {
        background-color: #0D1117;
        border: 1px solid #D4AF37;
        color: #D4AF37;
        border-radius: 10px;
    }

    /* Button styling */
    .stButton>button {
        background-color: #D4AF37;
        color: black;
        font-weight: bold;
        border-radius: 5px;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #B8962E;
        color: white;
    }

    /* Circular images in sidebar */
    [data-testid="stSidebar"] img {
        border-radius: 50%;
        border: 2px solid #D4AF37;
    }

    /* Title color */
    [data-testid="stSidebar"] h1 {
        color: #D4AF37;
        margin: 0;
    }

    /* Circular images in sidebar */
    [data-testid="stSidebar"] img {
        border-radius: 50%;
        border: 2px solid #D4AF37;
    }

    /* Title color */
    [data-testid="stSidebar"] h1 {
        color: #D4AF37;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

# ── DUMMY MODEL (SINKRON DENGAN DATASET IPYNB) ──────────────
class DummyModel:
    def predict(self, X):
        return ["Data Scientist"]

    def predict_proba(self, X):
        # 6 Kelas: Accountant, Data Scientist, Doctor, Entrepreneur, Software Engineer, Teacher
        return np.array([[0.05, 0.70, 0.05, 0.05, 0.10, 0.05]])

    @property
    def classes_(self):
        return np.array(["Accountant", "Data Scientist", "Doctor", "Entrepreneur", "Software Engineer", "Teacher"])

class DummyScaler:
    def transform(self, X):
        return X

# ── LOAD MODEL ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model = joblib.load("model.pkl")
        scaler = joblib.load("scaler.pkl")
        return model, scaler, True
    except:
        return DummyModel(), DummyScaler(), False

model, scaler, real_model = load_model()

# ── SIDEBAR ────────────────────────────────────────────────
with st.sidebar:
    # Jika file gambar bernama 'logo.png' dan ada di folder yang sama dengan app.py
    try:
        st.markdown('<div style="text-align: center;">', unsafe_allow_html=True)
        st.image("download.jpg", width=300)
        st.markdown('</div>', unsafe_allow_html=True)
    except:
        st.markdown('<div style="text-align: center;">💎</div>', unsafe_allow_html=True)
        
    col1, col2 = st.columns([1, 4])
    with col1:
        st.image("logo.png", width=100)
    with col2:
        st.title("Career Path Finder")
    st.markdown("---")
    page = st.radio("Navigasi Utama", [
        "🏠 Dashboard",
        "📊 Performa Model",
        "🧠 Tes Karir",
        "🎯 Hasil Prediksi"
    ])

# ── 1. DASHBOARD (ANALISIS KOMBINASI) ──────────────────────

if page == "🏠 Dashboard":
    st.title("🎯 Analisis Kecenderungan Karir")
    st.markdown("### Memahami Hubungan Antara Skill dan Profesi")

    # Update Data: Menambahkan Science Score
    skills_data = pd.DataFrame({
        "Karir": ["Accountant", "Data Scientist", "Doctor", "Entrepreneur", "Software Engineer", "Teacher"],
        "Math Score": [4.8, 4.5, 4.2, 3.0, 4.0, 3.2],
        "Programming": [2.0, 4.9, 1.5, 2.5, 4.7, 1.8],
        "Science Score": [2.5, 4.4, 4.9, 3.1, 3.6, 3.5], # Kolom baru ditambahkan
        "Communication": [3.5, 3.0, 4.5, 4.9, 3.2, 4.8],
        "Logical Ability": [4.5, 4.7, 4.8, 4.2, 4.6, 3.5]
    })

    st.subheader("📊 Radar Kombinasi Skill & Science")
    
    fig = go.Figure()
    # Menambahkan Science Score ke dalam list kategori
    categories = ['Math Score', 'Programming', 'Science Score', 'Communication', 'Logical Ability']

    for _, row in skills_data.iterrows():
        fig.add_trace(go.Scatterpolar(
            r=[row[c] for c in categories],
            theta=categories,
            fill='toself',
            name=row["Karir"]
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 5], color="#888"),
            bgcolor="#050510"
        ),
        paper_bgcolor="#050510",
        font=dict(color="#D4AF37", size=12),
        showlegend=True
    )
    st.plotly_chart(fig, use_container_width=True)

    st.write("""
    **Insight Strategis Terbaru:**
    - **Doctor:** Kini terlihat sangat dominan di sisi *Science Score* dan *Logical Ability*.
    - **Data Scientist:** Memiliki profil yang kuat di *Programming* dan *Science*.
    - **Entrepreneur:** Tetap unggul di sisi *Communication*.
    """)
# ── 2. PERFORMA MODEL (70:30 SPLIT) ─────────────────────────
elif page == "📊 Performa Model":
    st.title("📈 Evaluasi Model Machine Learning")
    st.markdown("#### Hasil Pengujian Menggunakan Metode 70:30 Split")

    # Nilai Akurasi sesuai dengan Notebook (Split 70:30)
    svm_acc = 0.9458333333333333
    knn_acc = 0.925
    rf_acc = 0.95

    col1, col2, col3 = st.columns(3)
    col1.metric("SVM Accuracy", f"{svm_acc*100:.2f}%", delta="+0.00%")
    col2.metric("KNN Accuracy", f"{knn_acc*100:.2f}%", delta="+0.00%")
    col3.metric("Random Forest", f"{rf_acc*100:.2f}%", delta="Best Model ⭐", delta_color="normal")

    # Bar Chart Performa
    df_perf = pd.DataFrame({
        "Algorithm": ["SVM", "KNN", "Random Forest"],
        "Accuracy": [svm_acc, knn_acc, rf_acc]
    })

    fig = go.Figure(go.Bar(
        x=df_perf["Algorithm"],
        y=df_perf["Accuracy"],
        marker_color=['#D4AF37', '#B8962E', '#FFD700'],
        text=[f"{x*100:.2f}%" for x in df_perf["Accuracy"]],
        textposition='auto'
    ))

    fig.update_layout(
        title="Perbandingan Akurasi Algoritma (Data Split 70:30)",
        xaxis_title="Algoritma Machine Learning",
        yaxis_title="Akurasi (%)",
        paper_bgcolor="#050510",
        plot_bgcolor="#050510",
        font=dict(color="white"),
        yaxis=dict(range=[0, 1])
    )
    st.plotly_chart(fig, use_container_width=True)

    # Insight dari hasil evaluasi
    st.subheader("📌 Insight Evaluasi Model")
    st.write("""
    **Kesimpulan:**
    - **Random Forest** menunjukkan performa terbaik dengan akurasi **95.00%**
    - **SVM** mencapai akurasi **94.58%**, menunjukkan performa yang sangat kompetitif
    - **KNN** memiliki akurasi **92.50%**, masih solid namun sedikit lebih rendah
    
    Ketiga algoritma menunjukkan performa yang sangat baik dalam klasifikasi karir, 
    dengan selisih akurasi kurang dari 2.5% antar model.
    """)



# ── 3. TES KARIR (INSTRUMEN FULL-INTEGRATED) ─────────────────
elif page == "🧠 Tes Karir":
    st.title("🧠 Instrumen Penelusuran Karir Elite")
    st.markdown("""
    Jawablah pernyataan di bawah ini dengan sejujurnya. Sistem akan menganalisis pola jawaban Anda 
    dan mencocokkannya dengan profil karir terbaik.
    """)

    st.info("""
    **Panduan Skor (1-5):**
    - 1 = Sangat Tidak Setuju / Sangat Kurang
    - 2 = Tidak Setuju / Kurang
    - 3 = Netral / Cukup
    - 4 = Setuju / Baik
    - 5 = Sangat Setuju / Sangat Baik

    **Tips untuk Pengisian Efektif:**
    - Isi dengan tenang dan jujur berdasarkan pengalaman nyata Anda.
    - Pikirkan situasi sehari-hari, bukan asumsi atau harapan.
    - Jangan terburu-buru; hasil akurat bergantung pada kejujuran Anda.
    """)

    if "current_tab" not in st.session_state:
        st.session_state.current_tab = 1

    if st.session_state.current_tab == 1:
        with st.form("tab1_form"):
            st.markdown("### 💻 Eksplorasi Teknologi")
            t1 = st.selectbox("Saya sering mengutak-atik aplikasi/perangkat untuk tahu cara kerjanya.", options=[1,2,3,4,5], index=None)
            t2 = st.selectbox("Saya mencoba mengubah sesuatu pada aplikasi/perangkat meski tidak diminta.", options=[1,2,3,4,5], index=None)
            t3 = st.selectbox("Saya mencoba memperbaiki sendiri perangkat (HP/laptop) sebelum minta bantuan.", options=[1,2,3,4,5], index=None)
            t4 = st.selectbox("Saya suka mencoba hal baru di bidang teknologi.", options=[1,2,3,4,5], index=None)
            t5 = st.selectbox("Saya tidak mudah menyerah saat memperbaiki sesuatu yang rusak.", options=[1,2,3,4,5], index=None)
            
            st.markdown("### 🧩 Logika & Analisis")
            l1 = st.selectbox("Saya memecah tugas sulit menjadi beberapa bagian agar mudah dikerjakan.", options=[1,2,3,4,5], index=None)
            l2 = st.selectbox("Saya mencari penyebab masalah sebelum mengambil tindakan.", options=[1,2,3,4,5], index=None)
            l3 = st.selectbox("Saya mempertimbangkan beberapa kemungkinan sebelum mengambil keputusan penting.", options=[1,2,3,4,5], index=None)
            l4 = st.selectbox("Saya dapat mengenali pola untuk menghindari kesalahan yang sama.", options=[1,2,3,4,5], index=None)
            l5 = st.selectbox("Saya benar-benar mempertimbangkan konsekuensi dari dua pilihan.", options=[1,2,3,4,5], index=None)

            if st.form_submit_button("Next"):
                all_vars = [t1, t2, t3, t4, t5, l1, l2, l3, l4, l5]
                if any(var is None for var in all_vars):
                    st.error("Harap isi semua pertanyaan di tab ini.")
                else:
                    st.session_state.tab1 = {"t1": t1, "t2": t2, "t3": t3, "t4": t4, "t5": t5, "l1": l1, "l2": l2, "l3": l3, "l4": l4, "l5": l5}
                    st.session_state.current_tab = 2
                    st.rerun()

    if st.session_state.current_tab == 2:
        with st.form("tab2_form"):
            st.markdown("### 🗣️ Interaksi & Komunikasi")
            c1 = st.selectbox("Saya berani menyampaikan pendapat dalam diskusi/kelas.", options=[1,2,3,4,5], index=None)
            c2 = st.selectbox("Saya menyesuaikan cara bicara dengan orang yang lebih tua agar sopan.", options=[1,2,3,4,5], index=None)
            c3 = st.selectbox("Saya dapat menjelaskan sesuatu agar mudah dipahami orang lain.", options=[1,2,3,4,5], index=None)
            c4 = st.selectbox("Saya aktif berinteraksi dengan teman dalam kelompok.", options=[1,2,3,4,5], index=None)
            c5 = st.selectbox("Saya mampu memahami dan merespon dengan baik saat orang lain berbicara.", options=[1,2,3,4,5], index=None)

            col1, col2 = st.columns(2)
            with col1:
                if st.form_submit_button("Previous"):
                    st.session_state.current_tab = 1
                    st.rerun()
            with col2:
                if st.form_submit_button("Next"):
                    all_vars = [c1, c2, c3, c4, c5]
                    if any(var is None for var in all_vars):
                        st.error("Harap isi semua pertanyaan di tab ini.")
                    else:
                        st.session_state.tab2 = {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5}
                        st.session_state.current_tab = 3
                        st.rerun()

    if st.session_state.current_tab == 3:
        with st.form("tab3_form"):
            st.markdown("### 🧭 Inventori Kepribadian (RIASEC)")
            st.info("Pilih seberapa setuju Anda dengan aktivitas berikut (1 = Sangat Tidak Setuju, 5 = Sangat Setuju)")
            r = st.selectbox("Suka kegiatan praktik langsung (memperbaiki/merakit alat).", options=[1,2,3,4,5], index=None, key="r_key")
            i = st.selectbox("Terdorong mencari tahu lebih dalam tentang hal yang menarik.", options=[1,2,3,4,5], index=None, key="i_key")
            a = st.selectbox("Suka mengekspresikan ide melalui karya (tulisan/gambar/musik).", options=[1,2,3,4,5], index=None, key="a_key")
            s = st.selectbox("Senang membantu orang lain menyelesaikan masalah mereka.", options=[1,2,3,4,5], index=None, key="s_key")
            e = st.selectbox("Sering mengambil inisiatif memulai kegiatan tanpa perintah.", options=[1,2,3,4,5], index=None, key="e_key")
            c = st.selectbox("Terbiasa menyusun/merencanakan pekerjaan agar teratur.", options=[1,2,3,4,5], index=None, key="c_key")

            col1, col2 = st.columns(2)
            with col1:
                if st.form_submit_button("Previous"):
                    st.session_state.current_tab = 2
                    st.rerun()
            with col2:
                if st.form_submit_button("Next"):
                    all_vars = [r, i, a, s, e, c]
                    if any(var is None for var in all_vars):
                        st.error("Harap isi semua pertanyaan di tab ini.")
                    else:
                        st.session_state.tab3 = {"r": r, "i": i, "a": a, "s": s, "e": e, "c": c}
                        st.session_state.current_tab = 4
                        st.rerun()

    if st.session_state.current_tab == 4:
        with st.form("final_form"):
            st.markdown("### 🎓 Riwayat Akademik")
            st.caption("Masukkan nilai asli dari Ijazah Anda (Skala 0 - 100)")
            col1, col2 = st.columns(2)
            with col1:
                nilai_math = st.number_input("Nilai Matematika", min_value=0.0, max_value=100.0)
                nilai_bio = st.number_input("Nilai Biologi", min_value=0.0, max_value=100.0)
            with col2:
                nilai_kim = st.number_input("Nilai Kimia", min_value=0.0, max_value=100.0)
                nilai_fis = st.number_input("Nilai Fisika", min_value=0.0, max_value=100.0)

            if st.form_submit_button("Previous"):
                st.session_state.current_tab = 3
                st.rerun()

            # Save academic data
            if st.form_submit_button("Save Academic"):
                academic_vars = [nilai_math, nilai_bio, nilai_kim, nilai_fis]
                if any(var is None or var == 0 for var in academic_vars):
                    st.error("Harap isi semua nilai akademik.")
                else:
                    st.session_state.academic = {"nilai_math": nilai_math, "nilai_bio": nilai_bio, "nilai_kim": nilai_kim, "nilai_fis": nilai_fis}
                    st.success("Data akademik disimpan.")

    # Final submit button outside forms
    if st.session_state.current_tab == 4 and "academic" in st.session_state:
        if st.button("Analisis Karir Saya 🚀"):
            # Get all data
            tab1 = st.session_state.tab1
            tab2 = st.session_state.tab2
            tab3 = st.session_state.tab3
            academic = st.session_state.academic

            # Calculate scores
            prog_score = (tab1["t1"] + tab1["t2"] + tab1["t3"] + tab1["t4"] + tab1["t5"]) / 5
            logic_score = (tab1["l1"] + tab1["l2"] + tab1["l3"] + tab1["l4"] + tab1["l5"]) / 5
            comm_score = (tab2["c1"] + tab2["c2"] + tab2["c3"] + tab2["c4"] + tab2["c5"]) / 5

            math_score_scaled = academic["nilai_math"] / 20.0
            science_score_scaled = ((academic["nilai_bio"] + academic["nilai_kim"] + academic["nilai_fis"]) / 3) / 20.0

            # Simpan input dengan urutan 11 fitur yang benar:
            # 1. Math_Score
            # 2. Science_Score
            # 3. Programming_Skill
            # 4. Communication_Skill
            # 5. Logical_Ability
            # 6. R
            # 7. I
            # 8. A
            # 9. S
            # 10. E
            # 11. C
            st.session_state["input"] = [
                math_score_scaled,           # 1. Math_Score
                science_score_scaled,        # 2. Science_Score
                prog_score,                  # 3. Programming_Skill
                comm_score,                  # 4. Communication_Skill
                logic_score,                 # 5. Logical_Ability
                tab3["r"],                   # 6. R
                tab3["i"],                   # 7. I
                tab3["a"],                   # 8. A
                tab3["s"],                   # 9. S
                tab3["e"],                   # 10. E
                tab3["c"]                    # 11. C
            ]
            
            st.success("✅ Instrumen berhasil diproses! Sistem telah menemukan pola kemampuan Anda.")
            st.info("👉 Buka menu **'🎯 Hasil Prediksi'** di panel kiri untuk melihat profesi masa depan Anda.")
# ── 4. HASIL PREDIKSI ───────────────────────────────────────
# ── 4. HASIL PREDIKSI ───────────────────────────────────────
elif page == "🎯 Hasil Prediksi":
    st.title("🎯 Hasil Rekomendasi Karir")

    if "input" not in st.session_state:
        st.warning("Silakan isi data pada halaman 'Tes Karir' terlebih dahulu.")
        st.stop()

    # --- BAGIAN PERHITUNGAN ---
    input_data = np.array([st.session_state["input"]])
    scaled_data = scaler.transform(input_data)
    
    # 1. TARUH DI SINI (Setelah scaled_data, sebelum ditampilkan)
    profesi_dict = {
        0: "Accountant",
        1: "Data Scientist",
        2: "Doctor",
        3: "Entrepreneur",
        4: "Software Engineer",
        5: "Teacher"
    }

    prediction_raw = model.predict(scaled_data)[0]
    
    # Mengubah angka ke teks
    if isinstance(prediction_raw, (int, np.integer)):
        prediction = profesi_dict.get(prediction_raw, f"Unknown ({prediction_raw})")
    else:
        prediction = prediction_raw
    
    st.markdown(f"""
    <div style="text-align: center; padding: 20px; border: 2px solid #D4AF37; border-radius: 15px;">
        <h2 style="color: white; margin-bottom: 0;">Karir dengan Kecenderungan Berpikir yang sama #Top1:</h2>
        <h1 style="color: #D4AF37; font-size: 50px; margin-top: 10px;">{prediction}</h1>
    </div>
    """, unsafe_allow_html=True)

    # Probabilitas - Menampilkan semua 6 profesi dengan persentase
    if hasattr(model, "predict_proba"):
        st.subheader("📊 Detail Probabilitas Semua Profesi")
        proba = model.predict_proba(scaled_data)[0]
        classes = model.classes_

        # Dictionary untuk mapping angka ke nama profesi
        profesi_dict = {
            0: "Accountant",
            1: "Data Scientist",
            2: "Doctor",
            3: "Entrepreneur",
            4: "Software Engineer",
            5: "Teacher"
        }

        # Map classes ke nama profesi
        profesi_names = [profesi_dict.get(cls, f"Unknown ({cls})") if isinstance(cls, (int, np.integer)) else cls for cls in classes]

        # Membuat DataFrame dengan semua profesi
        df_prob = pd.DataFrame({
            "Profesi": profesi_names,
            "Persentase (%)": [f"{p*100:.2f}%" for p in proba],
            "Score": proba * 100
        }).sort_values("Score", ascending=False).reset_index(drop=True)

        # Tampilkan tabel
        st.dataframe(df_prob[["Profesi", "Persentase (%)"]], use_container_width=True)

        # Visualisasi bar chart - urutan dari tertinggi ke terendah
        fig = go.Figure(go.Bar(
            x=df_prob["Score"],
            y=df_prob["Profesi"],
            orientation='h',
            marker=dict(
                color=df_prob["Score"],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Persentase (%)")
            ),
            text=[f"{s:.2f}%" for s in df_prob["Score"]],
            textposition='auto'
        ))
        
        fig.update_layout(
            title="Persentase Kecocokan untuk Semua Profesi Karir",
            xaxis_title="Persentase Kecocokan (%)",
            yaxis_title="Profesi",
            paper_bgcolor='#050510',
            plot_bgcolor='#050510',
            font=dict(color='white', size=12),
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

        # Insights
        st.subheader("💡 Analisis Hasil")
        top_3 = df_prob.head(3)
        st.write(f"""
        **Top 3 Profesi Terbaik Untuk Anda:**
        1. **{top_3.iloc[0]['Profesi']}** - {top_3.iloc[0]['Persentase (%)']}
        2. **{top_3.iloc[1]['Profesi']}** - {top_3.iloc[1]['Persentase (%)']}
        3. **{top_3.iloc[2]['Profesi']}** - {top_3.iloc[2]['Persentase (%)']}
        
        Hasil ini menunjukkan kecocokan profil Anda dengan berbagai jalur karir berdasarkan 
        pola pembelajaran dari dataset. Profesi dengan persentase tertinggi adalah pilihan yang 
        paling sesuai dengan kemampuan dan minat Anda.
        """)