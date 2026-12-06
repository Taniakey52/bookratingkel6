from __future__ import annotations

from itertools import combinations
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

st.set_page_config(
    page_title="BookPulse — Intelijen Pembaca",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  :root {
    --bg-canvas: #070d19;
    --bg-sidebar: #040812;
    --bg-surface: #0f172a;
    --border-subtle: #1e293b;
    --border-accent: #38bdf8;
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --accent: #38bdf8;
    --accent-strong: #0ea5e9;
    --gold: #fbbf24;
  }

  .stApp {
    background: radial-gradient(circle at 18% 0%, #0f1f3d 0%, var(--bg-canvas) 48%);
    color: var(--text-secondary);
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
  }

  [data-testid="stSidebar"] {
    background-color: var(--bg-sidebar);
    border-right: 1px solid var(--border-subtle);
  }

  [data-testid="stSidebar"] * {
    color: var(--text-secondary);
  }

  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
  }

  .brand-lockup {
    padding: 0.25rem 0 1.05rem 0;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 1rem;
  }

  .brand-name {
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--text-primary);
  }

  .brand-name span {
    color: var(--accent);
  }

  .brand-sub {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 0.15rem;
  }

  .page-header {
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 0.85rem;
    margin-bottom: 1.25rem;
  }

  .page-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--accent);
  }

  .page-title {
    font-size: 1.55rem;
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.02em;
    margin: 0.15rem 0 0 0;
  }

  .kpi-card {
    background: linear-gradient(180deg, rgba(19, 31, 56, 0.92), rgba(15, 23, 42, 0.96));
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1rem 1.15rem;
  }

  .kpi-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    font-weight: 600;
  }

  .kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: var(--text-primary);
    margin-top: 0.25rem;
    font-variant-numeric: tabular-nums;
  }

  .kpi-foot {
    font-size: 0.77rem;
    color: var(--accent);
    margin-top: 0.15rem;
  }

  .section-panel {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
  }

  .section-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.15rem;
  }

  .section-desc {
    font-size: 0.83rem;
    color: var(--text-muted);
  }

  .book-card {
    background: linear-gradient(160deg, #132241 0%, #0d1629 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.95rem;
    margin-bottom: 0.5rem;
  }

  .book-rank {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #04111d;
    background: var(--accent);
    border-radius: 999px;
    padding: 0.14rem 0.55rem;
    margin-bottom: 0.6rem;
  }

  .book-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.3;
    min-height: 2.5rem;
  }

  .book-author {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-top: 0.2rem;
    margin-bottom: 0.5rem;
  }

  .book-meta {
    font-size: 0.82rem;
    color: var(--gold);
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }

  .assoc-card {
    background: #081020;
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.75rem;
    text-align: center;
  }

  .assoc-title {
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-top: 0.45rem;
    line-height: 1.25;
  }

  .assoc-sub {
    font-size: 0.73rem;
    color: var(--text-muted);
    margin-top: 0.25rem;
    font-variant-numeric: tabular-nums;
  }

  .status-banner {
    border-radius: 10px;
    padding: 0.7rem 0.95rem;
    font-size: 0.85rem;
    font-weight: 600;
    margin: 0.65rem 0 1rem 0;
  }

  .status-info {
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #bae6fd;
  }

  .status-ok {
    background: rgba(52, 211, 153, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #a7f3d0;
  }

  .stButton > button {
    background-color: var(--accent-strong);
    color: #03111c;
    font-weight: 700;
    border: none;
    border-radius: 8px;
    padding: 0.45rem 0.9rem;
  }

  .stButton > button:hover {
    background-color: var(--accent);
    color: #03111c;
  }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
FALLBACK_COVER = "https://via.placeholder.com/120x180/0f172a/94a3b8?text=No+Cover"
INVALID_COUNTRIES = {"Unknown", "N/A", "Na", "None", ""}


def extract_country(location: object) -> str:
    if pd.isna(location):
        return "Unknown"
    parts = str(location).rsplit(",", 1)
    country = parts[-1].strip().title()
    if not country or country in INVALID_COUNTRIES or re.search(r"[0-9]", country):
        return "Unknown"
    if country == "Usa":
        return "USA"
    return country


def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().replace("-", "_") for c in df.columns]

    required = {
        "User_ID",
        "ISBN",
        "Book_Rating",
        "Book_Title",
        "Book_Author",
        "Year_Of_Publication",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(sorted(missing))}")

    if "Location" not in df.columns:
        df["Location"] = "Unknown"
    if "Age" not in df.columns:
        df["Age"] = np.nan
    if "Image_URL_M" not in df.columns:
        df["Image_URL_M"] = FALLBACK_COVER

    df["User_ID"] = df["User_ID"].astype(str).str.strip()
    df["ISBN"] = df["ISBN"].astype(str).str.strip()
    df["Book_Title"] = df["Book_Title"].fillna("Tanpa Judul").astype(str).str.strip()
    df["Book_Author"] = df["Book_Author"].fillna("Tidak Diketahui").astype(str).str.strip()
    df["Book_Rating"] = pd.to_numeric(df["Book_Rating"], errors="coerce")
    df["Year_Of_Publication"] = pd.to_numeric(df["Year_Of_Publication"], errors="coerce")
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df["Image_URL_M"] = (
        df["Image_URL_M"].fillna(FALLBACK_COVER).astype(str).replace("", FALLBACK_COVER)
    )
    df["Clean_Country"] = df["Location"].map(extract_country)
    return df


def read_any_dataset(source: object, filename: str) -> pd.DataFrame:
    lower = filename.lower()
    if lower.endswith(".parquet"):
        raw = pd.read_parquet(source)
    elif lower.endswith(".csv"):
        raw = pd.read_csv(source, low_memory=False)
    else:
        raise ValueError("Format didukung: .csv atau .parquet")
    return standardize_dataframe(raw)


@st.cache_data(show_spinner=False)
def load_local_dataset(path_str: str) -> pd.DataFrame:
    return read_any_dataset(path_str, path_str)


@st.cache_resource(show_spinner=False)
def build_svd_index(df: pd.DataFrame, max_rows: int = 30_000, n_factors: int = 20):
    sample = (
        df[["User_ID", "ISBN", "Book_Rating"]]
        .dropna(subset=["Book_Rating"])
        .drop_duplicates()
        .head(max_rows)
    )
    users = sample["User_ID"].astype("category")
    items = sample["ISBN"].astype("category")

    n_users = len(users.cat.categories)
    n_items = len(items.cat.categories)
    if n_users < 3 or n_items < 3:
        return None

    mat = csr_matrix(
        (
            sample["Book_Rating"].astype(np.float32).to_numpy(),
            (users.cat.codes.to_numpy(), items.cat.codes.to_numpy()),
        ),
        shape=(n_users, n_items),
        dtype=np.float32,
    )

    user_means = np.zeros(n_users, dtype=np.float32)
    for u_idx in range(n_users):
        row_vals = mat.data[mat.indptr[u_idx] : mat.indptr[u_idx + 1]]
        if row_vals.size > 0:
            user_means[u_idx] = float(row_vals.mean())

    centered = mat.copy()
    for u_idx in range(n_users):
        start, end = centered.indptr[u_idx], centered.indptr[u_idx + 1]
        if end > start:
            centered.data[start:end] -= user_means[u_idx]

    k = max(2, min(n_factors, min(n_users, n_items) - 1))
    u_mat, sigma, vt_mat = svds(centered, k=k)
    order = np.argsort(sigma)[::-1]
    u_mat = u_mat[:, order]
    sigma = sigma[order]
    vt_mat = vt_mat[order, :]

    user_to_idx = {uid: idx for idx, uid in enumerate(users.cat.categories)}
    idx_to_isbn = list(items.cat.categories)

    seen_by_user: dict[str, set[str]] = {}
    for uid, isbn in zip(sample["User_ID"], sample["ISBN"]):
        seen_by_user.setdefault(uid, set()).add(isbn)

    return {
        "U": u_mat,
        "sigma": sigma,
        "Vt": vt_mat,
        "user_means": user_means,
        "user_to_idx": user_to_idx,
        "idx_to_isbn": idx_to_isbn,
        "seen_by_user": seen_by_user,
    }


def predict_svd_isbns(svd_bundle: dict | None, user_id: str, top_n: int = 10) -> list[str]:
    if not svd_bundle or user_id not in svd_bundle["user_to_idx"]:
        return []
    u_idx = svd_bundle["user_to_idx"][user_id]
    scores = (
        svd_bundle["U"][u_idx] * svd_bundle["sigma"]
    ) @ svd_bundle["Vt"] + svd_bundle["user_means"][u_idx]

    seen = svd_bundle["seen_by_user"].get(user_id, set())
    ranked_idx = np.argsort(scores)[::-1]
    recs: list[str] = []
    for item_idx in ranked_idx:
        isbn = svd_bundle["idx_to_isbn"][item_idx]
        if isbn not in seen:
            recs.append(isbn)
            if len(recs) >= top_n:
                break
    return recs


@st.cache_data(show_spinner=False)
def build_book_master(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("Book_Title", as_index=False).agg(
        Image_URL_M=("Image_URL_M", "first"),
        Book_Author=("Book_Author", "first"),
        Year_Of_Publication=("Year_Of_Publication", "first"),
        Avg_Rating=("Book_Rating", "mean"),
        Total_Readers=("Book_Rating", "size"),
    )


@st.cache_data(show_spinner=False)
def mine_apriori_rules(
    df: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    max_items: int = 300,
) -> pd.DataFrame:
    """Exact 1->1 Apriori itemset counts on Book_Rating >= 5 baskets."""
    tx = (
        df.loc[df["Book_Rating"] >= 5, ["User_ID", "Book_Title"]]
        .dropna()
        .drop_duplicates()
    )
    if tx.empty:
        return pd.DataFrame(columns=["LHS", "RHS", "support", "confidence", "lift"])

    top_titles = tx["Book_Title"].value_counts().head(max_items).index
    tx = tx[tx["Book_Title"].isin(top_titles)]

    baskets = tx.groupby("User_ID")["Book_Title"].apply(lambda s: sorted(set(s))).tolist()
    n_tx = len(baskets)
    if n_tx == 0:
        return pd.DataFrame(columns=["LHS", "RHS", "support", "confidence", "lift"])

    item_counts: dict[str, int] = {}
    pair_counts: dict[tuple[str, str], int] = {}
    for basket in baskets:
        for item in basket:
            item_counts[item] = item_counts.get(item, 0) + 1
        if len(basket) >= 2:
            for a, b in combinations(basket, 2):
                pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1

    rows: list[dict] = []
    for (a, b), cnt in pair_counts.items():
        supp = cnt / n_tx
        if supp < min_support:
            continue
        p_a = item_counts[a] / n_tx
        p_b = item_counts[b] / n_tx

        conf_ab = cnt / item_counts[a]
        if conf_ab >= min_confidence:
            rows.append(
                {
                    "LHS": a,
                    "RHS": b,
                    "support": supp,
                    "confidence": conf_ab,
                    "lift": conf_ab / p_b,
                }
            )

        conf_ba = cnt / item_counts[b]
        if conf_ba >= min_confidence:
            rows.append(
                {
                    "LHS": b,
                    "RHS": a,
                    "support": supp,
                    "confidence": conf_ba,
                    "lift": conf_ba / p_a,
                }
            )

    if not rows:
        return pd.DataFrame(columns=["LHS", "RHS", "support", "confidence", "lift"])
    return pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)


def trunc(text: str, limit: int = 44) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


@st.dialog("Detail Buku & Analisis Asosiasi", width="large")
def show_book_detail(book: dict, df_all: pd.DataFrame, book_master: pd.DataFrame) -> None:
    col_img, col_info = st.columns([1, 2], gap="large")
    with col_img:
        st.image(book.get("Image_URL_M") or FALLBACK_COVER, use_container_width=True)
        st.caption(
            "Dataset BX tidak menyertakan sinopsis resmi. Keterkaitan dihitung "
            "dari irisan riwayat rating >= 5 antar pembaca."
        )

    with col_info:
        st.subheader(book["Book_Title"])
        st.markdown(f"**Penulis:** {book['Book_Author']}")
        year_val = book.get("Year_Of_Publication")
        year_str = str(int(year_val)) if pd.notna(year_val) else "-"
        st.markdown(f"**Tahun Terbit:** {year_str}")
        avg_val = float(book.get("Avg_Rating", 0.0))
        st.markdown(f"**Rata-rata Rating:** {avg_val:.1f} / 10")

        st.divider()
        st.markdown("**Setelah membaca buku ini, pembaca cenderung lanjut ke:**")

        rules_df = mine_apriori_rules(
            df_all,
            min_support=0.0005,
            min_confidence=0.05,
            max_items=300,
        )
        matched = (
            rules_df[rules_df["LHS"] == book["Book_Title"]]
            .sort_values("confidence", ascending=False)
            .head(4)
        )

        if matched.empty:
            st.info("Belum ada pola bacaan lanjutan di cakupan 300 judul teratas.")
            return

        master_lookup = book_master.set_index("Book_Title").to_dict(orient="index")
        cols = st.columns(len(matched))
        for col, (_, rule_row) in zip(cols, matched.iterrows()):
            rhs_title = rule_row["RHS"]
            ref = master_lookup.get(rhs_title, {})
            with col:
                st.markdown('<div class="assoc-card">', unsafe_allow_html=True)
                st.image(ref.get("Image_URL_M") or FALLBACK_COVER, use_container_width=True)
                st.markdown(
                    f'<div class="assoc-title">{trunc(rhs_title, 28)}</div>',
                    unsafe_allow_html=True,
                )
                ref_rating = ref.get("Avg_Rating")
                ref_readers = ref.get("Total_Readers")
                rtg_txt = f"{ref_rating:.1f}/10" if ref_rating is not None else "-"
                rdr_txt = f"{int(ref_readers):,} pembaca" if ref_readers is not None else "-"
                st.markdown(
                    f'<div class="assoc-sub">{rtg_txt} · {rdr_txt}<br>'
                    f'Conf {rule_row["confidence"]:.2f} · Lift {rule_row["lift"]:.1f}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown("</div>", unsafe_allow_html=True)


def find_default_dataset() -> Path | None:
    for name in ("df_model_ready.parquet", "df_model_ready.csv"):
        candidate = BASE_DIR / name
        if candidate.exists():
            return candidate
    return None


with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
          <div class="brand-name">Book<span>Pulse</span></div>
          <div class="brand-sub">Analitik Pembaca & Rekomendasi Hibrida</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigasi",
        [
            "Beranda & Tren",
            "Rekomendasi Hibrida",
            "Analisis Asosiasi",
            "Katalog Lengkap",
        ],
        label_visibility="collapsed",
    )

    st.markdown("### Sumber Data")
    uploaded = st.file_uploader(
        "Ganti dataset (.csv / .parquet)",
        type=["csv", "parquet"],
    )

df: pd.DataFrame | None = None
data_source_label = ""
try:
    if uploaded is not None:
        df = read_any_dataset(uploaded, uploaded.name)
        data_source_label = uploaded.name
    else:
        local_path = find_default_dataset()
        if local_path is not None:
            df = load_local_dataset(str(local_path))
            data_source_label = local_path.name
except Exception as exc:
    st.error(f"Gagal memuat dataset: {exc}")
    st.stop()

if df is None:
    st.error("File `df_model_ready.csv` tidak ditemukan. Upload lewat sidebar kiri.")
    st.stop()

country_list = (
    df.loc[df["Clean_Country"] != "Unknown", "Clean_Country"]
    .value_counts()
    .index.tolist()
)
min_yr_data = int(np.nanmin(df["Year_Of_Publication"]))
max_yr_data = int(np.nanmax(df["Year_Of_Publication"]))

with st.sidebar:
    st.markdown("### Filter Global")
    selected_country = st.selectbox(
        "Negara Target",
        options=["ALL"] + country_list,
        format_func=lambda x: "Semua Negara" if x == "ALL" else x,
    )
    year_range = st.slider(
        "Tahun Terbit",
        min_value=min_yr_data,
        max_value=max(max_yr_data, 2026),
        value=(max(min_yr_data, 1950), max(max_yr_data, 2026)),
        step=1,
    )
    min_rating = st.slider(
        "Minimum Rating",
        min_value=1,
        max_value=10,
        value=1,
        step=1,
    )

filtered_df = df[
    df["Year_Of_Publication"].between(year_range[0], year_range[1], inclusive="both")
    & df["Book_Rating"].ge(min_rating)
]
if selected_country != "ALL":
    filtered_df = filtered_df[filtered_df["Clean_Country"] == selected_country]

book_master = build_book_master(df)

st.markdown(
    f"""
    <div class="page-header">
      <div>
        <div class="page-kicker">BookPulse · {data_source_label}</div>
        <h1 class="page-title">Dashboard Buku & Intelijen Pembaca</h1>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
avg_rating_global = filtered_df["Book_Rating"].mean() if not filtered_df.empty else 0.0
kpi_specs = [
    ("Interaksi Tersaring", f"{len(filtered_df):,}", f"Dari {len(df):,} total baris"),
    ("Judul Unik", f"{filtered_df['Book_Title'].nunique():,}", "Dalam cakupan filter"),
    ("Pembaca Unik", f"{filtered_df['User_ID'].nunique():,}", "Profil pengguna"),
    ("Rata-rata Rating", f"{avg_rating_global:.2f}", "Skala 1 – 10"),
]
for col, (label, val, foot) in zip((k1, k2, k3, k4), kpi_specs):
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">{label}</div>
              <div class="kpi-value">{val}</div>
              <div class="kpi-foot">{foot}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

if page == "Beranda & Tren":
    st.markdown(
        """
        <div class="section-panel">
          <div class="section-title">Top 3 Buku Teratas</div>
          <div class="section-desc">Diurutkan berdasarkan volume interaksi pada filter aktif.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top3 = (
        filtered_df.groupby(
            ["Book_Title", "Book_Author", "Year_Of_Publication", "Image_URL_M"],
            as_index=False,
        )
        .agg(Total_Rating=("Book_Rating", "size"), Avg_Rating=("Book_Rating", "mean"))
        .sort_values("Total_Rating", ascending=False)
        .head(3)
    )

    if top3.empty:
        st.warning("Tidak ada data untuk kombinasi filter ini.")
    else:
        cols = st.columns(len(top3), gap="medium")
        for idx, (col, (_, row)) in enumerate(zip(cols, top3.iterrows()), start=1):
            with col:
                st.markdown('<div class="book-card">', unsafe_allow_html=True)
                st.markdown(f'<span class="book-rank">Rank #{idx}</span>', unsafe_allow_html=True)
                c_img, c_txt = st.columns([1, 2])
                with c_img:
                    st.image(row["Image_URL_M"] or FALLBACK_COVER, use_container_width=True)
                with c_txt:
                    st.markdown(
                        f'<div class="book-title">{trunc(row["Book_Title"], 44)}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="book-author">{trunc(row["Book_Author"], 32)}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="book-meta">{row["Avg_Rating"]:.1f}/10 · '
                        f'{int(row["Total_Rating"]):,} rating</div>',
                        unsafe_allow_html=True,
                    )
                if st.button("Lihat Detail", key=f"top_detail_{idx}", use_container_width=True):
                    show_book_detail(row.to_dict(), df, book_master)
                st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1.65, 1], gap="medium")

    with col_left:
        st.markdown(
            """
            <div class="section-panel">
              <div class="section-title">Ranking Top 10 Buku</div>
              <div class="section-desc">Jumlah interaksi pembaca per judul.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        top10 = (
            filtered_df.groupby("Book_Title", as_index=False)
            .size()
            .rename(columns={"size": "Total_Rating"})
            .sort_values("Total_Rating", ascending=False)
            .head(10)
        )
        if not top10.empty:
            top10["Short_Title"] = top10["Book_Title"].map(lambda s: trunc(s, 36))
            fig_bar = px.bar(
                top10.sort_values("Total_Rating", ascending=True),
                x="Total_Rating",
                y="Short_Title",
                orientation="h",
                hover_data={"Book_Title": True, "Short_Title": False},
                color_discrete_sequence=["#38bdf8"],
            )
            fig_bar.update_layout(
                paper_bgcolor="#0f172a",
                plot_bgcolor="#0f172a",
                font_color="#cbd5e1",
                margin=dict(l=10, r=16, t=10, b=10),
                xaxis_title="Total Interaksi",
                yaxis_title=None,
                height=340,
            )
            fig_bar.update_xaxes(gridcolor="#1e293b")
            fig_bar.update_yaxes(gridcolor="#1e293b")
            st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.markdown(
            """
            <div class="section-panel">
              <div class="section-title">Distribusi Umur Pembaca</div>
              <div class="section-desc">Rentang usia 1 – 100 tahun (pengguna unik).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        age_df = filtered_df.drop_duplicates(subset=["User_ID"]).loc[
            lambda d: d["Age"].between(1, 100, inclusive="both")
        ]
        if not age_df.empty:
            fig_age = px.histogram(
                age_df,
                x="Age",
                nbins=18,
                color_discrete_sequence=["#818cf8"],
            )
            fig_age.update_layout(
                paper_bgcolor="#0f172a",
                plot_bgcolor="#0f172a",
                font_color="#cbd5e1",
                margin=dict(l=10, r=16, t=10, b=10),
                xaxis_title="Umur",
                yaxis_title="Jumlah Pengguna",
                bargap=0.08,
                height=340,
            )
            fig_age.update_xaxes(gridcolor="#1e293b")
            fig_age.update_yaxes(gridcolor="#1e293b")
            st.plotly_chart(fig_age, use_container_width=True)
        else:
            st.info("Data umur tidak tersedia pada filter ini.")

elif page == "Rekomendasi Hibrida":
    st.markdown(
        """
        <div class="section-panel">
          <div class="section-title">Mesin Rekomendasi Buku Hibrida</div>
          <div class="section-desc">
            Truncated SVD (20 faktor laten, mean-centered per pengguna pada 30.000 interaksi awal)
            dipadukan dengan fallback demografi untuk cold-start.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    svd_bundle = build_svd_index(df)
    sample_ids = []
    if svd_bundle:
        sample_ids = sorted(
            svd_bundle["seen_by_user"].keys(),
            key=lambda uid: len(svd_bundle["seen_by_user"][uid]),
            reverse=True,
        )[:8]

    c1, c2, c3 = st.columns(3)
    with c1:
        target_user_id = st.text_input(
            "ID Pengguna (kosongkan untuk cold-start)",
            placeholder=f"Contoh aktif: {', '.join(sample_ids[:3])}",
        ).strip()
    with c2:
        target_age = st.slider("Rentang Umur Target", 10, 80, (20, 35))
    with c3:
        recom_country = st.selectbox(
            "Negara Asal Pembaca",
            options=["ALL"] + country_list,
            format_func=lambda x: "Semua Negara" if x == "ALL" else x,
        )

    if sample_ids:
        st.caption(f"ID pengguna aktif di sampel SVD: {', '.join(sample_ids)}")

    demo_df = df[
        df["Age"].between(target_age[0], target_age[1], inclusive="both")
        & df["Book_Rating"].notna()
    ]
    if recom_country != "ALL":
        demo_df = demo_df[demo_df["Clean_Country"] == recom_country]

    user_known = bool(
        target_user_id and svd_bundle and target_user_id in svd_bundle["user_to_idx"]
    )

    if not user_known:
        candidate_df = demo_df
        st.markdown(
            '<div class="status-banner status-info">'
            "Pengguna baru atau di luar sampel SVD — menampilkan tren segmen demografi."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        svd_isbns = predict_svd_isbns(svd_bundle, target_user_id, top_n=10)
        candidate_df = demo_df[
            demo_df["ISBN"].isin(svd_isbns) | demo_df["Book_Rating"].ge(8)
        ]
        st.markdown(
            '<div class="status-banner status-ok">'
            f"Pengguna {target_user_id} ditemukan — menggabungkan kandidat SVD dan segmen demografi."
            "</div>",
            unsafe_allow_html=True,
        )

    hybrid_df = candidate_df.groupby(
        ["Book_Title", "Book_Author", "Image_URL_M", "Year_Of_Publication"],
        as_index=False,
    ).agg(Avg_Rating=("Book_Rating", "mean"), n=("Book_Rating", "size"))

    if hybrid_df.empty:
        st.warning("Data tidak cukup untuk segmen ini. Longgarkan filter umur atau negara.")
    else:
        hybrid_df["Skor_Rekomendasi"] = (
            hybrid_df["Avg_Rating"] * np.log1p(hybrid_df["n"])
        ).round(2)
        hybrid_df = (
            hybrid_df.sort_values("Skor_Rekomendasi", ascending=False)
            .head(5)
            .reset_index(drop=True)
        )

        for idx, row in hybrid_df.iterrows():
            r_img, r_meta, r_score, r_act = st.columns([0.8, 3.8, 1.3, 1.1])
            with r_img:
                st.image(row["Image_URL_M"] or FALLBACK_COVER, width=56)
            with r_meta:
                st.markdown(f"**{row['Book_Title']}**")
                st.caption(
                    f"{row['Book_Author']} · Rating {row['Avg_Rating']:.1f}/10 · "
                    f"{int(row['n']):,} interaksi"
                )
            with r_score:
                st.metric("Skor", f"{row['Skor_Rekomendasi']:.2f}")
            with r_act:
                if st.button("Detail", key=f"hybrid_detail_{idx}", use_container_width=True):
                    show_book_detail(row.to_dict(), df, book_master)

elif page == "Analisis Asosiasi":
    st.markdown(
        """
        <div class="section-panel">
          <div class="section-title">Analisis Pergerakan Pembaca (Apriori 1 → 1)</div>
          <div class="section-desc">
            Pasangan buku yang sering diberi rating >= 5 oleh pembaca yang sama
            (300 judul teratas).
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        book_query = st.text_input(
            "Cari Buku Acuan (LHS / RHS)",
            placeholder="Contoh: Dark Tower atau Harry Potter",
        ).strip()
    with c2:
        min_supp = st.slider("Min Support", 0.0005, 0.02, 0.002, step=0.0005, format="%.4f")
    with c3:
        min_conf = st.slider("Min Confidence", 0.05, 1.0, 0.20, step=0.05)

    rules = mine_apriori_rules(df, min_support=min_supp, min_confidence=min_conf)
    if book_query:
        q_low = book_query.lower()
        rules = rules[
            rules["LHS"].str.lower().str.contains(q_low, na=False)
            | rules["RHS"].str.lower().str.contains(q_low, na=False)
        ]

    if rules.empty:
        st.warning("Aturan tidak ditemukan. Turunkan Min Support atau Min Confidence.")
    else:
        display_rules = rules.head(20).copy()
        display_rules["support"] = display_rules["support"].round(4)
        display_rules["confidence"] = display_rules["confidence"].round(2)
        display_rules["lift"] = display_rules["lift"].round(2)
        st.dataframe(
            display_rules.rename(
                columns={
                    "LHS": "Jika Baca (LHS)",
                    "RHS": "Maka Baca (RHS)",
                    "support": "Support",
                    "confidence": "Confidence",
                    "lift": "Lift",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

else:
    st.markdown(
        """
        <div class="section-panel">
          <div class="section-title">Katalog Lengkap</div>
          <div class="section-desc">Pencarian langsung berdasarkan judul atau penulis.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    search_text = st.text_input(
        "Cari Judul / Penulis",
        placeholder="Ketik 'Harry Potter' atau 'Rowling'...",
    ).strip()

    cat_df = filtered_df
    if search_text:
        q = search_text.lower()
        cat_df = cat_df[
            cat_df["Book_Title"].str.lower().str.contains(q, na=False)
            | cat_df["Book_Author"].str.lower().str.contains(q, na=False)
        ]

    catalog = (
        cat_df.groupby(["Image_URL_M", "ISBN", "Book_Title", "Book_Author"], as_index=False)
        .agg(Interaksi=("Book_Rating", "size"), Rating=("Book_Rating", "mean"))
        .sort_values("Interaksi", ascending=False)
        .head(50)
    )
    catalog["Rating"] = catalog["Rating"].round(1)

    if catalog.empty:
        st.warning("Buku tidak ditemukan.")
    else:
        st.dataframe(
            catalog.rename(
                columns={
                    "Image_URL_M": "Sampul",
                    "Book_Title": "Judul",
                    "Book_Author": "Penulis",
                }
            ),
            column_config={
                "Sampul": st.column_config.ImageColumn("Sampul", width="small"),
                "Rating": st.column_config.NumberColumn("Rating", format="%.1f"),
            },
            use_container_width=True,
            hide_index=True,
            height=540,
        )
