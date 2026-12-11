import html
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Dashboard Perencanaan Produksi dan Biaya UMKM", layout="wide")

# ---------- Palet warna: Navy, Putih, Beige/Krem ----------
NAVY = "#1B2A4A"        # warna utama (biru dongker)
NAVY_TUA = "#111C33"    # navy lebih gelap untuk gradasi/hover
NAVY_MUDA = "#3E5A8A"   # navy terang untuk garis sekunder grafik
PUTIH = "#FFFFFF"
KREM = "#F7F2E8"        # latar halaman
KREM_TUA = "#E8DCC4"    # garis, border, grid
EMAS = "#B8975A"        # aksen beige tua (tan)

CSS = """
<style>
/* ---- Latar dan tipografi umum ---- */
.stApp { background-color: #F7F2E8; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4 { color: #1B2A4A !important; }
h3 { border-bottom: 2px solid #E8DCC4; padding-bottom: .35rem; }
[data-testid="stCaptionContainer"] { color: #5A6478; }

/* ---- Banner judul ---- */
.hero {
    background: linear-gradient(120deg, #111C33 0%, #1B2A4A 60%, #2A3F66 100%);
    border-radius: 14px; padding: 1.6rem 2rem; margin-bottom: 1.2rem;
    border-bottom: 5px solid #B8975A; box-shadow: 0 4px 14px rgba(27,42,74,.18);
}
.hero h1 { color: #FFFFFF !important; margin: .2rem 0 .4rem 0; font-size: 2rem; border: none; }
.hero p { color: #E8DCC4; margin: 0; font-size: .95rem; }
.hero-tag {
    display: inline-block; background: #E8DCC4; color: #1B2A4A; font-size: .75rem;
    font-weight: 700; letter-spacing: .04em; padding: .2rem .7rem; border-radius: 20px;
}

/* ---- Panel kiri (sidebar) navy ---- */
[data-testid="stSidebar"] { background-color: #1B2A4A; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #FFFFFF !important; border-bottom-color: #B8975A;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stExpander"] summary p { color: #F7F2E8 !important; }
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"],
[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] { color: #E8DCC4 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] details {
    background: rgba(255,255,255,.05); border: 1px solid rgba(232,220,196,.35); border-radius: 10px;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #F7F2E8; border: 1px dashed #B8975A;
}

/* ---- Tombol ---- */
.stButton > button, .stDownloadButton > button {
    background: #1B2A4A; color: #FFFFFF; border: 1px solid #1B2A4A;
    border-radius: 8px; font-weight: 600; transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #B8975A; border-color: #B8975A; color: #FFFFFF;
}
.stButton > button:disabled { background: #C9CED8; border-color: #C9CED8; color: #F7F2E8; }
/* Tombol di sidebar: krem di atas navy agar kontras */
[data-testid="stSidebar"] .stButton > button {
    background: transparent; color: #F7F2E8; border: 1px solid #E8DCC4; width: 100%;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: #E8DCC4; color: #1B2A4A; border-color: #E8DCC4;
}
[data-testid="stSidebar"] .stButton > button:hover { background: #B8975A; color: #FFFFFF; border-color: #B8975A; }

/* ---- Tab ---- */
[data-baseweb="tab-list"] { gap: .4rem; }
button[data-baseweb="tab"] {
    background: #EFE6D3; color: #1B2A4A; border-radius: 8px 8px 0 0; padding: .5rem 1.1rem;
}
button[data-baseweb="tab"] p { font-weight: 600; }
button[data-baseweb="tab"][aria-selected="true"] { background: #1B2A4A; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #FFFFFF; }
[data-baseweb="tab-highlight"] { background-color: #B8975A; }
[data-baseweb="tab-border"] { background-color: #E8DCC4; }

/* ---- Kartu metrik ---- */
[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E8DCC4; border-left: 6px solid #1B2A4A;
    border-radius: 10px; padding: .8rem 1rem; box-shadow: 0 2px 6px rgba(27,42,74,.06);
}
[data-testid="stMetricLabel"] p { color: #5A6478; font-weight: 600; }
[data-testid="stMetricValue"] { color: #1B2A4A; }

/* ---- Tabel (semua isi rata tengah) ---- */
.tbl-wrap {
    background: #FFFFFF; border: 1px solid #E8DCC4; border-radius: 10px;
    overflow: auto; margin-bottom: 1rem; box-shadow: 0 2px 6px rgba(27,42,74,.05);
}
.tbl { width: 100%; border-collapse: collapse; font-size: .9rem; }
.tbl th, .tbl td { text-align: center !important; vertical-align: middle; padding: .55rem .8rem; }
.tbl thead th {
    background: #1B2A4A; color: #FFFFFF; font-weight: 600;
    position: sticky; top: 0; border-bottom: 3px solid #B8975A; white-space: nowrap;
}
.tbl tbody td { color: #1B2A4A; border-bottom: 1px solid #F0E8D8; }
.tbl tbody tr:nth-child(even) td { background: #FBF8F2; }
.tbl tbody tr:hover td { background: #F3EBDA; }

/* ---- Grafik, notifikasi ---- */
[data-testid="stPlotlyChart"] {
    background: #FFFFFF; border: 1px solid #E8DCC4; border-radius: 10px; padding: .3rem;
}
[data-testid="stAlert"] { border-radius: 10px; }

/* ---- Kartu langkah pada tampilan awal ---- */
.step {
    background: #FFFFFF; border: 1px solid #E8DCC4; border-top: 5px solid #1B2A4A;
    border-radius: 12px; padding: 1rem 1.1rem; height: 100%;
    box-shadow: 0 2px 8px rgba(27,42,74,.06);
}
.step-no {
    width: 2rem; height: 2rem; border-radius: 50%; background: #1B2A4A; color: #FFFFFF;
    display: flex; align-items: center; justify-content: center; font-weight: 700; margin-bottom: .5rem;
}
.step-title { color: #1B2A4A; font-weight: 700; margin-bottom: .3rem; }
.step-text { color: #5A6478; font-size: .9rem; }

/* ---- Footer ---- */
.footer { text-align: center; color: #5A6478; font-size: .85rem; padding: .4rem 0 1rem 0; }
hr { border-color: #E8DCC4 !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def gaya_grafik(fig):
    """Samakan tampilan grafik Plotly dengan palet dashboard."""
    fig.update_layout(
        paper_bgcolor=PUTIH, plot_bgcolor="#FBF8F2",
        font=dict(color=NAVY, family="sans-serif"),
        colorway=[NAVY, EMAS, NAVY_MUDA, "#8C6D3F"],
        legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor=KREM_TUA, borderwidth=1),
        margin=dict(l=40, r=20, t=30, b=40), hovermode="x unified")
    fig.update_xaxes(gridcolor=KREM_TUA, linecolor=KREM_TUA, zeroline=False)
    fig.update_yaxes(gridcolor=KREM_TUA, linecolor=KREM_TUA, zeroline=False)
    return fig


def _sel(v):
    """Format satu sel tabel: bilangan bulat tanpa desimal, pecahan maksimal 2 desimal."""
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return str(v)
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "–"
        if np.isinf(v):
            return "∞"
        return f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}".rstrip("0").rstrip(".")
    return html.escape(str(v))


def tabel(df, tinggi=None):
    """Tampilkan DataFrame sebagai tabel HTML bertema navy–krem dengan semua isi rata tengah."""
    kepala = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    baris = "".join("<tr>" + "".join(f"<td>{_sel(v)}</td>" for v in r) + "</tr>"
                    for r in df.itertuples(index=False))
    gaya = f' style="max-height:{tinggi}px"' if tinggi else ""
    st.markdown(f'<div class="tbl-wrap"{gaya}><table class="tbl"><thead><tr>{kepala}</tr></thead>'
                f"<tbody>{baris}</tbody></table></div>", unsafe_allow_html=True)


# ---------- Data contoh (SIMULASI) ----------
SALES0 = pd.DataFrame({
    "bulan": [f"M{i}" for i in range(1, 13)],
    "permintaan": [3960, 4100, 4020, 4280, 4460, 4400, 4620, 4860, 4760, 5000, 5180, 5100],
})
BOM0 = pd.DataFrame({
    "bahan": ["Daging ayam", "Tepung dan bumbu", "Kemasan dan tusuk"],
    "satuan": ["gram", "gram", "pcs"],
    "per_butir": [12.0, 8.0, 1.0],
    "harga": [40.0, 15.0, 100.0],
    "stok_awal": [20000.0, 10000.0, 3000.0],
})
METODE = ["Rata-rata bergerak", "Holt (tren)"]
WARNA_METODE = {"Rata-rata bergerak": EMAS, "Holt (tren)": NAVY_MUDA}


def rp(x):
    return "Rp{:,.0f}".format(x).replace(",", ".")


def fp(p):
    return "< 0,001" if p < 0.001 else f"{p:.3f}"


# ---------- Peramalan ----------
def f_ma(y, n):
    f = [np.nan] * n + [y[i - n:i].mean() for i in range(n, len(y))]
    return np.array(f), (lambda h: np.full(h, y[-n:].mean()))


def f_holt(y, a, b):
    lvl, tr, f = y[0], y[1] - y[0], [np.nan]
    for t in range(1, len(y)):
        p = lvl + tr
        f.append(p if t >= 2 else np.nan)  # galat bulan ke-2 selalu nol (inisialisasi), tidak dihitung
        new = a * y[t] + (1 - a) * p
        tr = b * (new - lvl) + (1 - b) * tr
        lvl = new
    return np.array(f), (lambda h: np.array([lvl + (i + 1) * tr for i in range(h)]))


def fit(nama, y, cfg):
    n, a2, b2 = cfg
    if nama == METODE[0]:
        return f_ma(y, max(1, min(n, len(y) - 1)))
    return f_holt(y, a2, b2)


def analisis(y, cfg, n_test, h):
    latih, uji = y[:-n_test], y[-n_test:]
    out = {}
    for nm in METODE:
        _, fn = fit(nm, latih, cfg)
        err = uji - np.maximum(fn(n_test), 0)
        full, fnf = fit(nm, y, cfg)
        out[nm] = dict(mad=np.abs(err).mean(),
                       mape=(np.abs(err) / np.where(uji == 0, 1, uji)).mean() * 100,
                       fitted=full, next1=float(fnf(1)[0]))
    best = min(out, key=lambda k: out[k]["mape"])
    fitted, fn = fit(best, y, cfg)
    resid = (y - fitted)[~np.isnan(fitted)]
    return out, best, np.maximum(fn(h), 0), fitted, resid


# ---------- Produksi dan biaya ----------
def plan(fc, par, ss):
    rows, stok = [], par["stok_produk"]
    yld, kap = par["yield_"] / 100, par["jam"] * 60 / par["waktu"]
    for i, d in enumerate(fc, 1):
        prod = max(0.0, d + ss - stok)
        mulai = prod / yld
        stok = stok + prod - d
        rows.append(dict(bulan=f"Bulan +{i}", ramalan=round(d), stok_pengaman=round(ss),
                         produksi_baik=round(prod), butir_dimulai=round(mulai), kapasitas=round(kap),
                         utilisasi_persen=round(mulai / kap * 100, 1), stok_akhir=round(stok)))
    return pd.DataFrame(rows)


def hitung(par, bom, vol, harga=None):
    yld = par["yield_"] / 100
    bahan = (bom["per_butir"] * bom["harga"]).sum()
    tk = par["waktu"] / 60 * par["tarif"]
    total_var = vol / yld * (bahan + tk + par["oh_var"])
    total = total_var + par["oh_tetap"]
    hpp = total / vol
    harga = harga if harga else hpp * (1 + par["markup"] / 100)
    vc = total_var / vol
    bep = par["oh_tetap"] / (harga - vc) if harga > vc else np.inf
    return dict(bahan=bahan, tk=tk, hpp=hpp, harga=harga, bep=bep, laba=(harga - hpp) * vol, total=total)


def hitung_semua(y, cfg, n_test, h, par, bom, layanan, L):
    out, best, fc, fitted, resid = analisis(y, cfg, n_test, h)
    n, s = len(resid), float(resid.std(ddof=1))
    w, pw = stats.shapiro(resid)
    tk = stats.t.ppf(0.975, n - 1)
    ip = pd.DataFrame({"bulan": [f"Bulan +{i}" for i in range(1, h + 1)], "ramalan": fc.round(0),
                       "batas_bawah": np.maximum(fc - tk * s, 0).round(0), "batas_atas": (fc + tk * s).round(0)})
    lr = stats.linregress(np.arange(len(y)), y)
    z = float(stats.norm.ppf(layanan / 100))
    ss = z * s * np.sqrt(L)
    pl = plan(fc, par, ss)
    mat = pd.DataFrame({"bahan": bom["bahan"], "satuan": bom["satuan"]})
    for _, r in pl.iterrows():
        mat[r["bulan"]] = (r["butir_dimulai"] * bom["per_butir"]).round(2)
    mat["total"] = mat[list(pl["bulan"])].sum(axis=1).round(2)
    mat["stok_awal"] = bom["stok_awal"]
    mat["perlu_dibeli"] = (mat["total"] - mat["stok_awal"]).clip(lower=0).round(2)
    vol = max(1, int(round(fc.mean())))
    b = hitung(par, bom, vol)
    kom = pd.DataFrame({"Komponen": ["Bahan per butir dimulai", "Tenaga kerja per butir", "Overhead variabel per butir",
                                     "Overhead tetap per bulan", "Total biaya produksi per bulan"],
                        "Nilai": [rp(b["bahan"]), rp(b["tk"]), rp(par["oh_var"]), rp(par["oh_tetap"]), rp(b["total"])]})
    skenario = {"Harga bahan +10%": lambda: (par, bom.assign(harga=bom["harga"] * 1.1), vol),
                "Waktu baku +10%": lambda: ({**par, "waktu": par["waktu"] * 1.1}, bom, vol),
                "Yield −10%": lambda: ({**par, "yield_": par["yield_"] * 0.9}, bom, vol),
                "Volume −10%": lambda: (par, bom, vol * 0.9)}
    rows = [{"Skenario": "Kondisi dasar", "HPP baru": rp(b["hpp"]), "Perubahan HPP (%)": 0.0, "BEP (butir)": round(b["bep"])}]
    for nama, fn in skenario.items():
        p2, bm2, v2 = fn()
        r2 = hitung(p2, bm2, v2, harga=b["harga"])
        rows.append({"Skenario": nama, "HPP baru": rp(r2["hpp"]),
                     "Perubahan HPP (%)": round((r2["hpp"] / b["hpp"] - 1) * 100, 2), "BEP (butir)": round(r2["bep"])})
    tab_metode = pd.DataFrame([{"Metode": k, "MAD (data uji)": round(v["mad"], 2), "MAPE data uji (%)": round(v["mape"], 2),
                                "Ramalan bulan +1": round(v["next1"], 1)} for k, v in out.items()])
    return dict(y=y, out=out, best=best, fc=fc, fitted=fitted, n=n, s=s, bias=float(resid.mean()), w=w, pw=pw, ip=ip,
                lr=lr, z=z, ss=ss, L=L, pl=pl, mat=mat, vol=vol, b=b, kom=kom, sens=pd.DataFrame(rows),
                tab_metode=tab_metode, n_test=n_test)


def ke_excel(R):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for nama, df in [("Peramalan", R["tab_metode"]), ("Interval Prediksi", R["ip"]), ("Rencana Produksi", R["pl"]),
                         ("Kebutuhan Bahan", R["mat"]), ("Biaya", R["kom"]), ("Sensitivitas", R["sens"])]:
            df.to_excel(w, sheet_name=nama, index=False)
    return buf.getvalue()


def templat_xlsx():
    """Templat data penjualan (.xlsx) dibuat di memori; kolom langsung terpisah rapi di Excel."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        SALES0.to_excel(w, sheet_name="Data Penjualan", index=False)
        ws = w.sheets["Data Penjualan"]
        ws.column_dimensions["A"].width = 12
        ws.column_dimensions["B"].width = 14
    return buf.getvalue()


# ---------- Pengelolaan state ----------
def reset_hasil():
    """Hapus seluruh hasil proses sehingga dashboard kembali ke tampilan awal."""
    st.session_state.R = None
    st.session_state.kosong = 0
    st.session_state.sudah_run = False


for k, v in {"R": None, "kosong": 0, "sudah_run": False, "file_sig": None}.items():
    st.session_state.setdefault(k, v)

# ---------- Panel kiri ----------
sb = st.sidebar
sb.header("Pengaturan")
up = sb.file_uploader("Unggah data penjualan (.csv / .xlsx)", type=["csv", "xlsx"])

# Deteksi file baru / file dihapus lewat identitas file (nama, ukuran, id unggahan)
sig = None if up is None else f"{up.name}|{up.size}|{getattr(up, 'file_id', '')}"
if sig != st.session_state.file_sig:
    reset_hasil()
    st.session_state.file_sig = sig

if up is not None:
    d = pd.read_excel(up) if up.name.lower().endswith("xlsx") else pd.read_csv(up)
    data = d.iloc[:, :2].copy()
    data.columns = ["bulan", "permintaan"]
else:
    data = SALES0
    sb.caption("Belum ada file. Memakai data contoh (simulasi 12 bulan).")
st.session_state.data_aktif = data

sb.subheader("Peramalan")
n_test = sb.slider("Data uji (bulan terakhir)", 2, 6, 3)
h = sb.number_input("Jumlah periode ke depan (bulan)", 1, 6, 3)
with sb.expander("Parameter metode"):
    n_ma = st.slider("Periode rata-rata bergerak", 2, 6, 3)
    a2 = st.slider("Alpha (Holt)", 0.05, 0.95, 0.50, 0.05)
    b2 = st.slider("Beta (Holt)", 0.05, 0.95, 0.20, 0.05)
sb.subheader("Stok pengaman")
layanan = sb.selectbox("Tingkat layanan (%)", [90, 95, 99], index=1)
L = sb.number_input("Waktu tunggu bahan (bulan)", 0.25, 6.0, 1.0, 0.25)
with sb.expander("Parameter produksi dan biaya"):
    par = dict(
        waktu=st.number_input("Waktu baku (menit/butir)", 0.1, value=0.6, step=0.1),
        tarif=st.number_input("Tarif tenaga kerja (Rp/jam)", 0, value=25000),
        yield_=st.number_input("Yield (% produk lolos)", 1, 100, 95),
        oh_tetap=st.number_input("Overhead tetap (Rp/bulan)", 0, value=500000),
        oh_var=st.number_input("Overhead variabel (Rp/butir)", 0, value=100),
        markup=st.number_input("Markup harga jual (%)", 0, value=40),
        jam=st.number_input("Jam kerja tersedia (jam/bulan)", 1, value=80),
        stok_produk=st.number_input("Stok awal produk jadi (butir)", 0, value=300))
with sb.expander("Daftar bahan per butir sempol (BOM)"):
    # Tabel BOM harus tetap bisa diedit, jadi memakai data_editor dengan kolom rata tengah
    # (parameter alignment tersedia di Streamlit versi baru; versi lama otomatis memakai tampilan bawaan).
    try:
        kol_tengah = {c: st.column_config.Column(alignment="center") for c in BOM0.columns}
        bom = st.data_editor(BOM0, num_rows="dynamic", key="bom", column_config=kol_tengah).fillna(0)
    except TypeError:
        bom = st.data_editor(BOM0, num_rows="dynamic", key="bom").fillna(0)

if sb.button("Run Process", type="primary"):
    s = pd.to_numeric(data["permintaan"], errors="coerce")
    kosong = int(s.isna().sum() + (s < 0).sum())
    y = s.where(s >= 0).interpolate(limit_direction="both").dropna().values.astype(float)
    if len(y) < n_test + 6:
        reset_hasil()
        sb.error(f"Data terlalu sedikit. Butuh minimal {n_test + 6} bulan untuk {n_test} bulan data uji.")
    else:
        st.session_state.kosong = kosong
        st.session_state.R = hitung_semua(y, (n_ma, a2, b2), n_test, int(h), par, bom, layanan, L)
        st.session_state.sudah_run = True

sb.button("Kembali ke Tampilan Awal", on_click=reset_hasil,
          disabled=st.session_state.R is None, key="reset_sidebar")

# ---------- Halaman utama ----------
st.markdown(
    '<div class="hero">'
    '<span class="hero-tag">CAPSTONE DESIGN PROJECT · TEKNIK INDUSTRI</span>'
    '<h1>Dashboard Perencanaan Produksi dan Biaya UMKM</h1>'
    '<p>Sistem pendukung keputusan: data penjualan → peramalan → uji statistik → rencana produksi → biaya dan BEP.</p>'
    '</div>', unsafe_allow_html=True)
R = st.session_state.get("R")

if R is None:
    st.info("Petunjuk: unggah data di panel kiri (atau pakai data contoh), atur parameter, lalu tekan Run Process.")
    st.caption("Satuan produk: 1 butir sempol. Pastikan permintaan, bahan (BOM), waktu baku, dan harga memakai satuan butir. Nilai bawaan hanya contoh simulasi.")
    c = st.columns(4)
    langkah = [("1", "Unggah data", "File CSV atau Excel berisi kolom bulan dan permintaan."),
               ("2", "Atur parameter", "Data uji, parameter metode, stok pengaman, produksi, dan biaya."),
               ("3", "Run Process", "Sistem meramal, menguji, merencanakan produksi, dan menghitung biaya."),
               ("4", "Unduh hasil", "Seluruh hasil dalam satu file Excel.")]
    for col, (no, jd, tx) in zip(c, langkah):
        col.markdown(f'<div class="step"><div class="step-no">{no}</div>'
                     f'<div class="step-title">{jd}</div><div class="step-text">{tx}</div></div>',
                     unsafe_allow_html=True)
    st.write("")
    st.download_button("Unduh templat data (XLSX)", templat_xlsx(), "templat_data.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.caption("Data aktif yang akan diproses:" + (f" {up.name}" if up is not None else " data contoh (simulasi)"))
    tabel(st.session_state.data_aktif, tinggi=320)
else:
    top = st.columns([1, 1, 4])
    top[0].download_button("Unduh hasil (Excel)", ke_excel(R), "hasil_perencanaan.xlsx")
    top[1].button("Kembali ke Tampilan Awal", on_click=reset_hasil, key="reset_main")
    if st.session_state.get("kosong"):
        st.warning(f"{st.session_state.kosong} nilai kosong atau negatif diisi dengan interpolasi linear.")
    t1, t2, t3, t4 = st.tabs(["Peramalan", "Analisis Statistik", "Perencanaan Produksi", "Biaya"])

    with t1:
        tabel(R["tab_metode"])
        st.success(f"Metode terpilih: {R['best']} (MAPE data uji terkecil pada {R['n_test']} bulan terakhir). "
                   "Ramalan: " + ", ".join(f"{x:.0f}" for x in R["fc"]) + " butir.")
        fig = go.Figure()
        fig.add_scatter(y=R["y"], mode="lines+markers", name="Aktual",
                        line=dict(color=NAVY, width=2.5), marker=dict(size=6))
        for k, v in R["out"].items():
            fig.add_scatter(y=v["fitted"], mode="lines", name=k,
                            line=dict(color=WARNA_METODE.get(k, NAVY_MUDA), width=2))
        fig.add_scatter(x=list(range(len(R["y"]), len(R["y"]) + len(R["fc"]))), y=R["fc"],
                        mode="lines+markers", name="Ramalan",
                        line=dict(color="#8C6D3F", width=2.5, dash="dash"), marker=dict(size=8, symbol="diamond"))
        fig.update_layout(xaxis_title="Periode", yaxis_title="Butir")
        st.plotly_chart(gaya_grafik(fig), use_container_width=True)

    with t2:
        st.caption(f"Galat peramalan satu langkah metode {R['best']}: n = {R['n']}, simpangan baku s = {R['s']:.2f}, "
                   f"rata-rata galat (bias) = {R['bias']:.2f}. Taraf signifikansi α = 0,05. Sampel kecil, hasil bersifat indikatif.")
        st.subheader("1. Uji kenormalan galat (Shapiro-Wilk)")
        st.write(f"W = {R['w']:.3f}, p-value = {fp(R['pw'])}. "
                 + ("Normalitas tidak ditolak." if R["pw"] > 0.05 else "Normalitas ditolak, interpretasi interval dan stok pengaman perlu hati-hati."))
        st.subheader("2. Interval prediksi 95 persen")
        tabel(R["ip"])
        st.caption("Ramalan ± t(0,975; n−1) × s, memakai galat satu langkah.")
        st.subheader("3. Uji tren permintaan")
        lr = R["lr"]
        st.write(f"Kemiringan = {lr.slope:.2f} butir/bulan, R² = {lr.rvalue ** 2:.3f}, p-value = {fp(lr.pvalue)}. "
                 + ("Tren signifikan, metode yang menangkap tren seperti Holt beralasan dipakai." if lr.pvalue < 0.05 else "Tren tidak signifikan."))
        st.subheader("4. Stok pengaman")
        c = st.columns(4)
        c[0].metric("z (tingkat layanan)", f"{R['z']:.3f}")
        c[1].metric("s (simpangan galat)", f"{R['s']:.2f}")
        c[2].metric("Waktu tunggu (bulan)", f"{R['L']:.2f}")
        c[3].metric("Stok pengaman", f"{R['ss']:.0f} butir")
        st.caption("SS = z × s × √L. Nilai ini dipakai pada rencana produksi.")

    with t3:
        pl = R["pl"]
        st.caption("Produksi = ramalan + stok pengaman − stok awal; butir dimulai = produksi ÷ yield; "
                   "kapasitas = jam tersedia × 60 ÷ waktu baku.")
        tabel(pl)
        fig = go.Figure()
        fig.add_bar(x=pl["bulan"], y=pl["butir_dimulai"], name="Butir dimulai",
                    marker=dict(color=NAVY, line=dict(color=NAVY_TUA, width=1)))
        fig.add_scatter(x=pl["bulan"], y=pl["kapasitas"], name="Kapasitas", mode="lines+markers",
                        line=dict(color=EMAS, width=3), marker=dict(size=9))
        st.plotly_chart(gaya_grafik(fig), use_container_width=True)
        if (pl["utilisasi_persen"] > 100).any():
            st.error("Utilisasi di atas 100 persen pada sebagian bulan. Tambah jam kerja atau tenaga, atau geser produksi.")
        elif (pl["utilisasi_persen"] >= 90).any():
            st.warning("Utilisasi mendekati batas kapasitas (90 persen atau lebih) pada sebagian bulan.")
        st.subheader("Kebutuhan bahan (MRP sederhana)")
        tabel(R["mat"])

    with t4:
        b = R["b"]
        st.caption(f"Volume produksi baik = rata-rata ramalan ({R['vol']} butir per bulan). Metode full costing.")
        c = st.columns(4)
        c[0].metric("HPP per butir", rp(b["hpp"]))
        c[1].metric("Harga jual", rp(b["harga"]))
        c[2].metric("BEP", f"{b['bep']:.0f} butir" if np.isfinite(b["bep"]) else "tidak tercapai")
        c[3].metric("Laba bulanan*", rp(b["laba"]))
        st.caption("*Dengan asumsi seluruh produk terjual.")
        tabel(R["kom"])
        st.subheader("Analisis sensitivitas (harga jual dianggap tetap)")
        tabel(R["sens"])

st.divider()
st.markdown('<div class="footer">Dikembangkan untuk Capstone Design Project, Teknik Industri, '
            'Universitas Gunadarma. Data contoh adalah simulasi.</div>', unsafe_allow_html=True)
