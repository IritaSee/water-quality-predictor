"""Dashboard: streamlit run dashboard.py"""
import pandas as pd
import streamlit as st

from model import FITUR, ROOT

LOG = ROOT / "data" / "log_server.csv"
NAMA = {0: "Normal", 1: "Waspada", 2: "Tidak wajar"}

st.title("Kondisi air per perahu")


@st.fragment(run_every=10)
def tampil():
    if not LOG.exists():
        st.info("Belum ada data. Jalankan putar_ulang.py, atau server.py dengan data dari node.")
        return
    d = pd.read_csv(LOG, parse_dates=["waktu"])
    for perahu, g in d.groupby("perahu"):
        akhir = g.iloc[-1]
        st.subheader(f"{perahu}: {NAMA[akhir.level]}")
        st.caption(f"{akhir.lokasi}, {akhir.waktu:%d-%m %H:%M:%S}. {akhir.kualitas}")
        for kol, f in zip(st.columns(len(FITUR)), FITUR):
            kol.metric(f, f"{akhir[f]:g}")
        st.line_chart(g.tail(200), x="waktu", y="skor")


tampil()
