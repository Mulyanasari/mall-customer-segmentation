# Mall Customer Segmentation — Streamlit

Aplikasi UAS Machine Learning untuk EDA, K-Means clustering, Elbow Method, dan evaluasi metrik.

## Menjalankan di komputer
1. Install Python 3.10 atau lebih baru.
2. Buka terminal pada folder proyek.
3. Jalankan:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Deploy gratis ke Streamlit Community Cloud
1. Buat repository baru di GitHub.
2. Upload `app.py`, `mall_customers.csv`, dan `requirements.txt`.
3. Buka https://share.streamlit.io/ lalu login dengan GitHub.
4. Pilih **Create app**, repository, branch `main`, dan file utama `app.py`.
5. Klik **Deploy**. Setelah selesai, salin URL aplikasi untuk dikumpulkan.

## Dataset dan metode
Dataset diambil dari dokumen dataset yang diberikan. Aplikasi memakai Annual Income (k$) dan Spending Score (1-100) untuk clustering, dengan StandardScaler dan K-Means. Evaluasi menampilkan Inertia/WCSS, Silhouette Score, dan Davies-Bouldin Index.

Catatan: dokumen sumber memuat 198 baris pelanggan (CustomerID 1–198), bukan 200. Data pada CSV mengikuti isi tabel dokumen tersebut; periksa kembali ke dataset asli kelompok bila dosen meminta versi 200 baris.
