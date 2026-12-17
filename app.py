import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

st.set_page_config(page_title="Mall Customer Segmentation", page_icon="🛍️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background:#f4f6fb; padding:16px; border-radius:12px;}
</style>
""", unsafe_allow_html=True)

st.title("🛍️ Mall Customer Segmentation")
st.caption("Analisis EDA dan pengelompokan pelanggan menggunakan K-Means Clustering")

@st.cache_data
def load_default():
    return pd.read_csv("mall_customers.csv")

with st.sidebar:
    st.header("Pengaturan Analisis")
    uploaded = st.file_uploader("Unggah dataset CSV (opsional)", type=["csv"])
    st.caption("Kolom wajib: CustomerID, Genre, Age, Annual Income (k$), Spending Score (1-100).")
    k = st.slider("Jumlah cluster (K)", min_value=2, max_value=10, value=5)
    st.markdown("---")
    st.write("**Metode:** K-Means + StandardScaler")
    st.write("**Fitur clustering:** Annual Income dan Spending Score")

try:
    data = pd.read_csv(uploaded) if uploaded else load_default()
except Exception as e:
    st.error(f"Dataset tidak dapat dibaca: {e}")
    st.stop()

required = ["CustomerID", "Genre", "Age", "Annual Income (k$)", "Spending Score (1-100)"]
missing_cols = [c for c in required if c not in data.columns]
if missing_cols:
    st.error("Kolom berikut belum tersedia: " + ", ".join(missing_cols))
    st.stop()

data = data[required].copy()
for col in ["CustomerID", "Age", "Annual Income (k$)", "Spending Score (1-100)"]:
    data[col] = pd.to_numeric(data[col], errors="coerce")
raw_n = len(data)
data = data.dropna(subset=required).drop_duplicates(subset=["CustomerID"])
if len(data) < raw_n:
    st.warning(f"{raw_n-len(data)} baris dihapus karena memiliki nilai kosong/tidak valid atau CustomerID duplikat.")
if len(data) < 3:
    st.error("Data terlalu sedikit untuk proses clustering.")
    st.stop()

income = "Annual Income (k$)"
spending = "Spending Score (1-100)"
features = data[[income, spending]]
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

k = min(k, len(data)-1)
model = KMeans(n_clusters=k, random_state=42, n_init=10)
data["Cluster"] = model.fit_predict(scaled) + 1

sil = silhouette_score(scaled, data["Cluster"])
dbi = davies_bouldin_score(scaled, data["Cluster"])
inertia = model.inertia_

tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard & EDA", "🎯 Clustering", "📈 Evaluasi Model", "📋 Data"])

with tab1:
    st.subheader("Ringkasan Dataset")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Jumlah pelanggan", f"{len(data):,}")
    c2.metric("Rata-rata usia", f"{data['Age'].mean():.1f} tahun")
    c3.metric("Rata-rata pendapatan", f"{data[income].mean():.2f} k$")
    c4.metric("Rata-rata spending", f"{data[spending].mean():.2f}")
    st.markdown("#### Pemeriksaan data")
    q1,q2,q3 = st.columns(3)
    q1.metric("Nilai kosong tersisa", int(data.isna().sum().sum()))
    q2.metric("Data duplikat", int(data.duplicated().sum()))
    q3.metric("Jumlah fitur", 4)
    left,right = st.columns(2)
    with left:
        st.markdown("**Distribusi usia pelanggan**")
        fig=px.histogram(data,x="Age",nbins=20,color_discrete_sequence=["#5470C6"])
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("**Komposisi gender**")
        gender=data["Genre"].value_counts().reset_index()
        gender.columns=["Genre","Jumlah"]
        fig=px.pie(gender,names="Genre",values="Jumlah",hole=.45)
        st.plotly_chart(fig,use_container_width=True)
    left,right=st.columns(2)
    with left:
        st.markdown("**Distribusi pendapatan tahunan**")
        st.plotly_chart(px.box(data,y=income),use_container_width=True)
    with right:
        st.markdown("**Distribusi spending score**")
        st.plotly_chart(px.histogram(data,x=spending,nbins=20),use_container_width=True)
    st.markdown("**Hubungan pendapatan dan pengeluaran**")
    st.plotly_chart(px.scatter(data,x=income,y=spending,color="Genre",opacity=.7),use_container_width=True)

with tab2:
    st.subheader("Hasil K-Means Clustering")
    st.info("Clustering memakai dua fitur sesuai rancangan analisis: Annual Income (k$) sebagai sumbu X dan Spending Score (1–100) sebagai sumbu Y. Kedua fitur distandardisasi sebelum K-Means.")
    fig=px.scatter(data,x=income,y=spending,color=data["Cluster"].astype(str),
                   hover_data=["CustomerID","Genre","Age"],color_discrete_sequence=px.colors.qualitative.Bold,
                   labels={"color":"Cluster"})
    centers=scaler.inverse_transform(model.cluster_centers_)
    fig.add_scatter(x=centers[:,0],y=centers[:,1],mode="markers",
                    marker=dict(symbol="x",size=17,color="black",line=dict(width=2)),
                    name="Centroid")
    st.plotly_chart(fig,use_container_width=True)
    counts=data["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Jumlah pelanggan")
    st.markdown("**Jumlah pelanggan pada setiap cluster**")
    st.plotly_chart(px.bar(counts,x="Cluster",y="Jumlah pelanggan",color="Cluster"),use_container_width=True)
    st.dataframe(counts,use_container_width=True,hide_index=True)
    st.download_button("⬇️ Unduh hasil clustering CSV",data.to_csv(index=False).encode("utf-8"),
                       file_name="hasil_clustering_mall.csv",mime="text/csv")

with tab3:
    st.subheader("Evaluasi dan Optimasi Model")
    st.write("Elbow Method membandingkan nilai inertia/Within-Cluster Sum of Squares (WCSS) untuk beberapa nilai K. Silhouette Score dan Davies-Bouldin Index digunakan sebagai metrik evaluasi tambahan.")
    ks=list(range(2,min(11,len(data))))
    inertia_values=[]
    silhouette_values=[]
    db_values=[]
    for n in ks:
        m=KMeans(n_clusters=n,random_state=42,n_init=10).fit(scaled)
        inertia_values.append(m.inertia_)
        silhouette_values.append(silhouette_score(scaled,m.labels_))
        db_values.append(davies_bouldin_score(scaled,m.labels_))
    elbow=pd.DataFrame({"K":ks,"Inertia / WCSS":inertia_values,
                        "Silhouette Score":silhouette_values,"Davies-Bouldin Index":db_values})
    st.plotly_chart(px.line(elbow,x="K",y="Inertia / WCSS",markers=True,title="Elbow Method"),use_container_width=True)
    m1,m2,m3=st.columns(3)
    m1.metric("Silhouette Score",f"{sil:.3f}",help="Semakin mendekati 1 semakin baik pemisahan cluster.")
    m2.metric("Davies-Bouldin Index",f"{dbi:.3f}",help="Semakin kecil umumnya semakin baik.")
    m3.metric("Inertia / WCSS",f"{inertia:.2f}",help="Jumlah kuadrat jarak anggota cluster ke centroid.")
    st.plotly_chart(px.line(elbow,x="K",y="Silhouette Score",markers=True,title="Silhouette Score per nilai K"),use_container_width=True)
    st.plotly_chart(px.line(elbow,x="K",y="Davies-Bouldin Index",markers=True,title="Davies-Bouldin Index per nilai K"),use_container_width=True)
    st.dataframe(elbow.round(4),use_container_width=True,hide_index=True)
    st.caption("Nilai K pada sidebar dapat diubah untuk membandingkan hasil. Pemilihan K sebaiknya mempertimbangkan grafik Elbow, Silhouette, Davies-Bouldin, dan kemudahan interpretasi bisnis.")

with tab4:
    st.subheader("Data Pelanggan")
    st.dataframe(data,use_container_width=True,hide_index=True)
    st.download_button("⬇️ Unduh dataset yang digunakan",data=data[required].to_csv(index=False).encode("utf-8"),
                       file_name="mall_customers_used.csv",mime="text/csv")

with st.expander("Penjelasan singkat variabel"):
    st.write("- **CustomerID:** identitas unik pelanggan, tidak dipakai sebagai fitur clustering.")
    st.write("- **Genre:** kategori gender untuk analisis demografi.")
    st.write("- **Age:** usia pelanggan dalam tahun.")
    st.write("- **Annual Income (k$):** pendapatan tahunan dalam ribuan dolar.")
    st.write("- **Spending Score (1-100):** skor perilaku pengeluaran pelanggan.")
st.caption("Proyek UAS Machine Learning | Customer Segmentation (Mall) | K-Means Clustering")
