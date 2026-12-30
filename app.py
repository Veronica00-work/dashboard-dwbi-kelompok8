from pathlib import Path
import pandas as pd, plotly.express as px, streamlit as st

st.set_page_config(page_title='Dashboard Loyalitas Pelanggan', page_icon='🛍️', layout='wide')
D = Path(__file__).parent
PINK, UNGU = '#e75480', '#7b61ff'

@st.cache_data
def muat():
    return (pd.read_csv(D/'invoice.csv.gz', parse_dates=['tanggal']),
            pd.read_csv(D/'prediksi_churn.csv'))
inv, pred = muat()

st.title('🛍️ Dashboard Loyalitas & Nilai Pelanggan')
st.caption('Kelompok 08 · Online Retail II · Perspektif Pelanggan (BSC)')
negara = st.sidebar.selectbox('🌍 Negara', ['Semua'] + sorted(inv['negara'].unique()))
if negara != 'Semua':
    inv = inv[inv['negara'] == negara]
    pred = pred[pred['country'] == negara]
st.sidebar.info('KPI C01–C04: Des 2010–Nov 2011 dibanding Des 2009–Nov 2010. C05: observasi 90 hari.')

def periode(a, b):
    return inv[(inv['tanggal'] >= a) & (inv['tanggal'] < b)]
lalu = periode('2009-12-01', '2010-12-01')
kini = periode('2010-12-01', '2011-12-01')

def bagi(a, b): return a / b * 100 if b else None
def tumbuh(a, b): return (a - b) / b * 100 if b and pd.notna(a) else None
def repeat(d):
    f = d.groupby('pelanggan')['invoice'].nunique()
    return bagi((f >= 2).sum(), len(f))
def aov(d): return d['nilai'].sum() / d['invoice'].nunique() if len(d) else None
def churn(obs):
    obs = pd.Timestamp(obs)
    a = set(periode(obs - pd.DateOffset(months=12), obs)['pelanggan'])
    b = set(periode(obs, obs + pd.Timedelta(days=90))['pelanggan'])
    return bagi(len(a - b), len(a))

A, B = set(lalu['pelanggan']), set(kini['pelanggan'])
# kode: (nama, aktual, target, lebih_tinggi_lebih_baik, rekomendasi)
KPI = {
 'C01': ('Repeat Purchase Rate', repeat(kini), 40, True, 'Dorong pembelian kedua pada segmen New.'),
 'C02': ('AOV Growth', tumbuh(aov(kini), aov(lalu)), 5, True, 'Uji bundling, cross-sell, dan ambang gratis ongkir.'),
 'C03': ('Retention Rate', bagi(len(A & B), len(A)), 60, True, 'Perkuat program loyalitas.'),
 'C04': ('Revenue Growth', tumbuh(kini['nilai'].sum(), lalu['nilai'].sum()), 10, True, 'Telusuri bulan yang turun; kampanye sebelum puncak Sep–Nov.'),
 'C05': ('Churn Rate', churn('2011-09-09'), 20, False, 'Jalankan win-back dan prioritaskan pelanggan bernilai besar.'),
}
def status(v, t, naik):
    if v is None: return '⚪ Tidak ada data'
    return '✅ Tercapai' if (v >= t if naik else v <= t) else '❌ Tidak Tercapai'
def teks(v): return '–' if v is None else f'{v:.2f}%'

for kol, (k, (nama, v, t, naik, _)) in zip(st.columns(5), KPI.items()):
    with kol.container(border=True):
        st.metric(f'{k} · {nama}', teks(v))
        st.write(status(v, t, naik))
        st.caption(f"Target {'≥' if naik else '≤'} {t}%")

def grafik(fig):
    st.plotly_chart(fig)
def batang(nilai, judul):
    grafik(px.bar(x=['2009–2010', '2010–2011'], y=nilai, title=judul, text_auto='.2f',
                  labels={'x': 'Periode', 'y': ''}, color_discrete_sequence=[PINK]))
def bulanan(kolom, judul):
    m = inv[inv['tanggal'] < '2011-12-01'].groupby(inv['tanggal'].dt.to_period('M').astype(str)).agg(
        penjualan=('nilai', 'sum'), order=('invoice', 'nunique'))
    m['aov'] = m['penjualan'] / m['order']
    grafik(px.line(m, y=kolom, title=judul, markers=True, color_discrete_sequence=[UNGU]))

st.subheader('📌 Detail KPI (klik tab)')
tab = st.tabs([f'{k} {x[0]}' for k, x in KPI.items()] + ['🤖 Prediksi Churn (ML)'])
for t, (k, (nama, v, target, naik, saran)) in zip(tab, KPI.items()):
    with t:
        st.markdown(f'**{status(v, target, naik)}** · aktual {teks(v)}')
        st.info('💡 Rekomendasi: ' + saran)
        if k == 'C01': batang([repeat(lalu), repeat(kini)], 'Repeat purchase rate (%)')
        if k == 'C02': bulanan('aov', 'AOV bulanan (£)')
        if k == 'C03': grafik(px.pie(names=['Kembali', 'Tidak kembali'], values=[len(A & B), len(A - B)], hole=.55,
                                     color_discrete_sequence=[UNGU, PINK]))
        if k == 'C04': bulanan('penjualan', 'Penjualan bulanan (£)')
        if k == 'C05':
            tgl = ['2010-12-09', '2011-03-09', '2011-06-09', '2011-09-09']
            grafik(px.line(x=tgl, y=[churn(x) for x in tgl], markers=True, title='Churn per triwulan (%)',
                           labels={'x': 'Tanggal observasi', 'y': ''}, color_discrete_sequence=[PINK]))

with tab[5]:
    st.write('Logistic Regression memprediksi pelanggan yang tidak belanja 90 hari setelah 10 Des 2011 (mendukung C05).')
    for kol, (n, v) in zip(st.columns(4), [('Precision', .616), ('Recall', .927), ('F1', .740), ('ROC-AUC', .769)]):
        kol.metric(n + ' (data uji)', f'{v:.3f}')
    if pred.empty:
        st.warning('Tidak ada pelanggan untuk negara ini.')
    else:
        rate = pred['prediksi_churn'].mean() * 100
        st.metric('Prediksi churn', f'{rate:.2f}%')
        st.write(status(rate, 20, False) + ' (peringatan dini)')
        grafik(px.histogram(pred, x='prob_churn', color='risiko', nbins=30, title='Sebaran probabilitas churn'))
        pilih = st.multiselect('Tingkat risiko', ['Tinggi', 'Sedang', 'Rendah'], default=['Tinggi'])
        minimal = st.slider('Minimal belanja 12 bulan (£)', 0, 10000, 500, 100)
        t = pred[pred['risiko'].isin(pilih) & (pred['monetary_12m'] >= minimal)].sort_values('monetary_12m', ascending=False)
        st.write(f'{len(t):,} pelanggan prioritas')
        st.dataframe(t[['Customer ID', 'country', 'recency_days', 'frequency_12m', 'monetary_12m', 'prob_churn', 'risiko']],
                     hide_index=True)
        st.download_button('⬇️ Unduh daftar', t.to_csv(index=False), 'pelanggan_prioritas.csv')
