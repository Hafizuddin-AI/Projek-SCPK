import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="SPK Kualitas Pola Tidur Mahasiswa - AHP",
    page_icon="🌙",
    layout="wide"
)
@st.cache_data
def load_data():
    df = pd.read_csv("Data Pola Tidur.csv")
    return df

def convert_slider_to_saaty(value):
    """
    Slider bernilai -9 sampai 9.
    Nilai positif: kriteria pertama lebih penting.
    Nilai negatif: kriteria kedua lebih penting.
    Nilai 0/1/-1 diperlakukan sebagai sama penting.
    """
    if value == 0:
        return 1
    elif value > 0:
        return value
    else:
        return 1 / abs(value)

def build_pairwise_matrix(criteria, pairwise_values):
    n = len(criteria)
    matrix = np.ones((n, n))

    for (i, j), value in pairwise_values.items():
        matrix[i, j] = convert_slider_to_saaty(value)
        matrix[j, i] = 1 / matrix[i, j]

    return matrix

def calculate_ahp(pairwise_matrix):
    column_sum = pairwise_matrix.sum(axis=0)
    normalized_matrix = pairwise_matrix / column_sum
    weights = normalized_matrix.mean(axis=1)

    weighted_sum = pairwise_matrix @ weights
    consistency_vector = weighted_sum / weights
    lambda_max = consistency_vector.mean()

    n = pairwise_matrix.shape[0]
    ci = (lambda_max - n) / (n - 1)

    random_index = {
        1: 0.00,
        2: 0.00,
        3: 0.58,
        4: 0.90,
        5: 1.12,
        6: 1.24,
        7: 1.32,
        8: 1.41,
        9: 1.45,
        10: 1.49
    }

    ri = random_index.get(n, 1.49)
    cr = 0 if ri == 0 else ci / ri

    return normalized_matrix, weights, lambda_max, ci, cr

def normalize_alternatives(df):
    result = pd.DataFrame()
    result["Student_ID"] = df["Student_ID"]

    result["C1_Durasi_Tidur"] = 1 - (abs(df["Sleep_Duration"] - 8) / 8)
    result["C1_Durasi_Tidur"] = result["C1_Durasi_Tidur"].clip(lower=0)

    result["C2_Kualitas_Tidur"] = df["Sleep_Quality"] / df["Sleep_Quality"].max()

    result["C3_Screen_Time"] = df["Screen_Time"].min() / df["Screen_Time"]

    max_caffeine = df["Caffeine_Intake"].max()
    min_caffeine = df["Caffeine_Intake"].min()
    if max_caffeine == min_caffeine:
        result["C4_Konsumsi_Kafein"] = 1
    else:
        result["C4_Konsumsi_Kafein"] = (max_caffeine - df["Caffeine_Intake"]) / (max_caffeine - min_caffeine)

    result["C5_Aktivitas_Fisik"] = df["Physical_Activity"] / df["Physical_Activity"].max()

    return result

def calculate_ranking(df, weights):
    normalized = normalize_alternatives(df)

    criteria_columns = [
        "C1_Durasi_Tidur",
        "C2_Kualitas_Tidur",
        "C3_Screen_Time",
        "C4_Konsumsi_Kafein",
        "C5_Aktivitas_Fisik"
    ]

    normalized["Skor_Akhir"] = normalized[criteria_columns].values @ weights
    ranking = normalized.sort_values(by="Skor_Akhir", ascending=False).reset_index(drop=True)
    ranking.insert(0, "Peringkat", range(1, len(ranking) + 1))

    final = ranking.merge(df, on="Student_ID", how="left")

    selected_columns = [
        "Peringkat", "Student_ID", "Skor_Akhir",
        "C1_Durasi_Tidur", "C2_Kualitas_Tidur", "C3_Screen_Time",
        "C4_Konsumsi_Kafein", "C5_Aktivitas_Fisik",
        "Sleep_Duration", "Sleep_Quality", "Screen_Time",
        "Caffeine_Intake", "Physical_Activity", "Study_Hours", "Age",
        "Gender", "University_Year"
    ]

    return final[selected_columns], normalized

df = load_data()

st.sidebar.title("Navigasi")
page = st.sidebar.radio(
    "Pilih Halaman",
    ["Beranda", "Dataset", "Perhitungan AHP", "Profil Kelompok"]
)

if page == "Beranda":
    st.title("SPK Penilaian Kualitas Pola Tidur Mahasiswa")
    st.subheader("Menggunakan Metode Analytical Hierarchy Process (AHP)")

    st.write(
        "Aplikasi ini digunakan untuk menentukan peringkat kualitas pola tidur mahasiswa "
        "berdasarkan beberapa kriteria yang berhubungan dengan kebiasaan tidur dan gaya hidup."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Jumlah Data", f"{df.shape[0]} baris")
    with col2:
        st.metric("Jumlah Kolom", f"{df.shape[1]} kolom")
    with col3:
        st.metric("Metode", "AHP")

    st.markdown("### Kriteria yang Digunakan")
    kriteria_info = pd.DataFrame({
        "Kode": ["C1", "C2", "C3", "C4", "C5"],
        "Kriteria": [
            "Durasi Tidur",
            "Kualitas Tidur",
            "Waktu Layar / Screen Time",
            "Konsumsi Kafein",
            "Aktivitas Fisik"
        ],
        "Kolom Dataset": [
            "Sleep_Duration",
            "Sleep_Quality",
            "Screen_Time",
            "Caffeine_Intake",
            "Physical_Activity"
        ],
        "Jenis": ["Benefit / Ideal", "Benefit", "Cost", "Cost", "Benefit"]
    })
    st.dataframe(kriteria_info, use_container_width=True)

    st.info(
        "Catatan: Durasi tidur dinilai berdasarkan kedekatan terhadap 8 jam. "
        "Screen time dan konsumsi kafein dianggap cost karena semakin kecil nilainya semakin baik."
    )

elif page == "Dataset":
    st.title("Halaman Dataset")
    st.write("Dataset mentah yang digunakan dalam sistem:")
    st.dataframe(df, use_container_width=True)

    st.markdown("### Ringkasan Dataset")
    st.write(df.describe())

    st.markdown("### Informasi Kolom")
    info_df = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str).values,
        "Jumlah Missing Value": df.isnull().sum().values
    })
    st.dataframe(info_df, use_container_width=True)

elif page == "Perhitungan AHP":
    st.title("Perhitungan SPK Menggunakan Metode AHP")

    st.write(
        "Atur tingkat kepentingan antar kriteria menggunakan slider. "
        "Nilai positif berarti kriteria pertama lebih penting, nilai negatif berarti kriteria kedua lebih penting."
    )

    criteria = [
        "Durasi Tidur",
        "Kualitas Tidur",
        "Screen Time",
        "Konsumsi Kafein",
        "Aktivitas Fisik"
    ]

    st.markdown("### Input Perbandingan Berpasangan")
    st.caption("Skala 1 sampai 9 mengikuti skala Saaty. 1 berarti sama penting, 9 berarti sangat mutlak lebih penting.")

    pairwise_values = {}

    for i in range(len(criteria)):
        for j in range(i + 1, len(criteria)):
            label = f"{criteria[i]} dibanding {criteria[j]}"
            pairwise_values[(i, j)] = st.slider(
                label,
                min_value=-9,
                max_value=9,
                value=1,
                step=1,
                help=f"Positif: {criteria[i]} lebih penting. Negatif: {criteria[j]} lebih penting."
            )

    top_n = st.number_input(
        "Jumlah ranking teratas yang ingin ditampilkan pada grafik",
        min_value=5,
        max_value=50,
        value=10,
        step=1
    )

    if st.button("Hitung AHP dan Tampilkan Ranking"):
        pairwise_matrix = build_pairwise_matrix(criteria, pairwise_values)
        normalized_matrix, weights, lambda_max, ci, cr = calculate_ahp(pairwise_matrix)
        ranking, normalized_alternatives = calculate_ranking(df, weights)

        st.markdown("## 1. Matriks Perbandingan Berpasangan")
        pairwise_df = pd.DataFrame(pairwise_matrix, columns=criteria, index=criteria)
        st.dataframe(pairwise_df.style.format("{:.3f}"), use_container_width=True)

        st.markdown("## 2. Matriks Normalisasi AHP")
        norm_df = pd.DataFrame(normalized_matrix, columns=criteria, index=criteria)
        st.dataframe(norm_df.style.format("{:.3f}"), use_container_width=True)

        st.markdown("## 3. Bobot Prioritas Kriteria")
        weight_df = pd.DataFrame({
            "Kriteria": criteria,
            "Bobot": weights
        }).sort_values(by="Bobot", ascending=False)
        st.dataframe(weight_df.style.format({"Bobot": "{:.4f}"}), use_container_width=True)

        st.markdown("## 4. Uji Konsistensi")
        col1, col2, col3 = st.columns(3)
        col1.metric("Lambda Max", f"{lambda_max:.4f}")
        col2.metric("Consistency Index (CI)", f"{ci:.4f}")
        col3.metric("Consistency Ratio (CR)", f"{cr:.4f}")

        if cr <= 0.10:
            st.success("Nilai CR <= 0.10, maka matriks perbandingan konsisten dan dapat digunakan.")
        else:
            st.error("Nilai CR > 0.10, maka matriks belum konsisten. Silakan ubah nilai perbandingan.")

        st.markdown("## 5. Tabel Hasil Perangkingan")
        st.dataframe(ranking.style.format({
            "Skor_Akhir": "{:.4f}",
            "C1_Durasi_Tidur": "{:.4f}",
            "C2_Kualitas_Tidur": "{:.4f}",
            "C3_Screen_Time": "{:.4f}",
            "C4_Konsumsi_Kafein": "{:.4f}",
            "C5_Aktivitas_Fisik": "{:.4f}"
        }), use_container_width=True)

        st.markdown("## 6. Grafik Hasil Akhir")
        chart_data = ranking.head(top_n)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(chart_data["Student_ID"].astype(str), chart_data["Skor_Akhir"])
        ax.set_xlabel("Student ID")
        ax.set_ylabel("Skor Akhir")
        ax.set_title(f"Top {top_n} Mahasiswa dengan Kualitas Pola Tidur Terbaik")
        plt.xticks(rotation=45)
        st.pyplot(fig)

        st.markdown("## 7. Kesimpulan")
        best = ranking.iloc[0]
        st.write(
            f"Berdasarkan hasil perhitungan AHP, mahasiswa dengan kualitas pola tidur terbaik "
            f"adalah Student_ID {int(best['Student_ID'])} dengan skor akhir {best['Skor_Akhir']:.4f}."
        )

elif page == "Profil Kelompok":
    st.title("Anggota Kelompok")

    profil = pd.DataFrame({
        "Nama": ["Anugrah Rajendra Hafizuddin", "Gunawan Ilham Ramadhan"],
        "NIM": ["123240165", "123240179"],
        "Kelas": ["IF-B", "IF-B"]
    })

    st.dataframe(profil, use_container_width=True)
