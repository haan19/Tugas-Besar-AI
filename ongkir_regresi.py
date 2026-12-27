"""Prediksi Perkiraan Ongkos Kirim: komparasi SPX (Shopee Express) vs JNE.

Alur: impor (pandas) -> pembersihan -> bagi data latih/uji -> pipeline
(StandardScaler + LinearRegression) -> baseline (DummyRegressor) -> evaluasi.

Jalankan:  python AI2.py
"""
from pathlib import Path  # mengatur lokasi file dan folder

import matplotlib  # pustaka untuk grafik
matplotlib.use("Agg")  # simpan grafik ke file tanpa membuka jendela
import matplotlib.pyplot as plt  # alat menggambar plot
import numpy as np  # hitungan array dan matriks
import pandas as pd  # membaca dan mengolah tabel
from sklearn.compose import ColumnTransformer  # preprocessing per kolom
from sklearn.dummy import DummyRegressor  # model baseline
from sklearn.linear_model import LinearRegression  # model regresi linear (OLS)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # fungsi metrik evaluasi
from sklearn.model_selection import KFold, cross_validate, train_test_split  # bagi data dan cross-validation
from sklearn.pipeline import Pipeline  # merangkai preprocessing + model
from sklearn.preprocessing import StandardScaler  # normalisasi skor-z

FOLDER = Path(__file__).resolve().parent  # folder tempat skrip ini berada
DATA = FOLDER / "all_months_shopee_jne_150_excel.csv"  # lokasi file dataset
HASIL = FOLDER / "hasil"  # folder untuk menyimpan hasil
SEED = 42  # angka acak tetap agar hasil selalu sama
TARGET = "Perkiraan Ongkos Kirim"  # kolom yang diprediksi (y)
FITUR_3 = ["harga_satuan", "total_weight_gr", "total_qty"]  # fitur tanpa jarak
FITUR = FITUR_3 + ["jarak_km"]  # fitur model utama (4 fitur)
# ASUMSI: origin = Jakarta. Perkiraan kasar jarak tempuh (km) ke tiap zona.
JARAK_KM = {"JKT": 10, "TGR": 25, "BKS": 25, "DPK": 30, "BGR": 55, "BDG": 150}  # asumsi jarak (km) per zona
PLATFORM = ["SPX", "JNE"]  # jasa kirim yang dibandingkan


def kode_zona(kota):  # ubah nama kota menjadi kode zona
    k = str(kota).upper()  # jadikan huruf besar
    for kata, kode in [("BANDUNG", "BDG"), ("CIMAHI", "BDG"), ("JAKARTA", "JKT"), ("DEPOK", "DPK"),  # cek kata kunci satu per satu
                       ("BOGOR", "BGR"), ("TANGERANG", "TGR"), ("BEKASI", "BKS")]:
        if kata in k:  # apakah nama kota memuat kata itu
            return kode  # kembalikan kode zona
    return None  # kota di luar 6 zona


# 1. Impor dan pembersihan data -------------------------------------------
def muat_data():  # baca dan bersihkan data
    df = pd.read_csv(DATA, encoding="utf-8-sig")  # baca CSV
    df = df[df["Status Pesanan"].str.strip().str.lower() != "batal"]  # buang pesanan Batal
    df = df.dropna(subset=["Opsi Pengiriman", "total_qty", "total_weight_gr",  # buang baris yang kolom pentingnya kosong
                           "Total Pembayaran", TARGET])
    df = df.drop_duplicates(subset="order_id").copy()  # buang pesanan ganda
    # rekayasa fitur (per baris, tidak memakai statistik data)
    df["harga_satuan"] = df["Total Pembayaran"] / df["total_qty"].replace(0, 1)  # fitur baru, hindari bagi nol
    df["jarak_km"] = df["Kota/Kabupaten"].map(kode_zona).map(JARAK_KM)  # kota -> kode zona -> km
    df = df.dropna(subset=["jarak_km"])  # buang kota tanpa jarak
    df["platform"] = df["Opsi Pengiriman"].str.upper().str.extract(r"(SPX|JNE)")[0]  # ambil tulisan SPX atau JNE
    df = df.dropna(subset=["platform"])  # buang selain SPX/JNE
    return df.reset_index(drop=True)  # rapikan nomor baris


# 2. Pipeline dan baseline ------------------------------------------------
def buat_pipeline(fitur=FITUR):  # alur: normalisasi lalu regresi
    praproses = ColumnTransformer([("skor_z", StandardScaler(), fitur)])  # skor-z pada fitur terpilih
    return Pipeline([("praproses", praproses), ("regresi", LinearRegression())])  # gabungkan menjadi satu model


def buat_baseline():  # model pembanding
    return DummyRegressor(strategy="mean")  # selalu menebak rata-rata data latih


def prediksi(model, X):  # hitung prediksi ongkir
    return np.maximum(0, model.predict(X))   # ongkir tidak boleh negatif


def metrik(y, yh):  # hitung nilai evaluasi
    mse = mean_squared_error(y, yh)  # rata-rata error kuadrat
    return {"MAE": mean_absolute_error(y, yh), "MSE": mse,  # kumpulkan MAE, MSE
            "RMSE": np.sqrt(mse), "R2": r2_score(y, yh)}  # RMSE dan R2


def bagi(d, seed=SEED):  # bagi data latih dan uji
    return train_test_split(d, test_size=0.2, random_state=seed)  # 80% latih, 20% uji


def koefisien_asli(model):  # koefisien skor-z ke satuan asli
    skala = model.named_steps["praproses"].named_transformers_["skor_z"]  # ambil rata-rata dan simpangan baku
    reg = model.named_steps["regresi"]  # ambil model regresinya
    b = reg.coef_ / skala.scale_  # koefisien satuan asli
    return reg.intercept_ - np.sum(b * skala.mean_), b  # intersep (b0) dan b1..b4


# 3. Latih, evaluasi, komparasi ------------------------------------------
def main():  # program utama
    HASIL.mkdir(exist_ok=True)  # buat folder hasil
    df = muat_data()  # muat data bersih
    ringkas, seeds, uji, info, jarak_cmp = [], [], [], [], []  # penampung hasil
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))  # dua grafik berdampingan

    for ax, nama in zip(axes, PLATFORM):  # ulangi untuk SPX lalu JNE
        d = df[df["platform"] == nama]  # ambil data satu platform
        train, test = bagi(d)                       # dibagi SEBELUM scaling
        model = buat_pipeline().fit(train[FITUR], train[TARGET])  # latih model
        base = buat_baseline().fit(train[FITUR], train[TARGET])  # latih baseline
        yh, yb = prediksi(model, test[FITUR]), base.predict(test[FITUR])  # prediksi data uji
        m, mb = metrik(test[TARGET], yh), metrik(test[TARGET], yb)  # nilai model dan baseline
        ringkas += [{"platform": nama, "model": "Baseline", **mb},  # simpan metrik
                    {"platform": nama, "model": "OLS", **m}]

        cv = cross_validate(buat_pipeline(), train[FITUR], train[TARGET],  # uji 5-fold pada data latih
                            cv=KFold(5, shuffle=True, random_state=SEED),
                            scoring="neg_mean_absolute_error")
        b0, b = koefisien_asli(model)  # koefisien untuk rumus

        # pembanding independen: least squares NumPy tanpa scikit-learn
        A = np.column_stack([np.ones(len(train)), train[FITUR]])  # matriks X + kolom 1 (intersep)
        beta = np.linalg.lstsq(A, train[TARGET], rcond=None)[0]  # least squares dengan NumPy
        acuan = np.maximum(0, np.column_stack([np.ones(len(test)), test[FITUR]]) @ beta)  # prediksi pembanding

        t = test[["order_id", "platform", "Total Pembayaran", *FITUR, TARGET]].copy()  # salin data uji
        t["prediksi"], t["acuan_numpy"], t["baseline"] = yh, acuan, yb  # tambahkan hasil prediksi
        uji.append(t)  # simpan tabel data uji

        info.append({"platform": nama, "n": len(d), "n_latih": len(train), "n_uji": len(test),  # simpan jumlah data dan koefisien
                     "rata_ongkir": d[TARGET].mean(), "std_ongkir": d[TARGET].std(),
                     "b0": b0, "b1": b[0], "b2": b[1], "b3": b[2], "b4": b[3],
                     "cv_mae": -cv["test_score"].mean(), "cv_std": cv["test_score"].std()})

        # komparasi 3 fitur vs 4 fitur (dengan jarak)
        for label, f in [("tanpa_jarak", FITUR_3), ("dengan_jarak", FITUR)]:  # bandingkan tanpa vs dengan jarak
            c = cross_validate(buat_pipeline(f), train[f], train[TARGET],  # 5-fold untuk set fitur ini
                               cv=KFold(5, shuffle=True, random_state=SEED),
                               scoring="neg_mean_absolute_error")
            p = buat_pipeline(f).fit(train[f], train[TARGET])  # latih dengan set fitur ini
            mae10 = []  # penampung MAE 10 seed
            for s in range(10):
                tr, te = bagi(d, s)  # pembagian data ke-s
                q = buat_pipeline(f).fit(tr[f], tr[TARGET])  # latih ulang
                mae10.append(mean_absolute_error(te[TARGET], prediksi(q, te[f])))  # simpan MAE
            jarak_cmp.append({"platform": nama, "model": label, "cv_mae": -c["test_score"].mean(),  # simpan hasil perbandingan
                              **metrik(test[TARGET], prediksi(p, test[f])),
                              "mae_10seed": np.mean(mae10)})

        for s in range(10):
            tr, te = bagi(d, s)  # pembagian data ke-s
            p = buat_pipeline().fit(tr[FITUR], tr[TARGET])  # latih model
            q = buat_baseline().fit(tr[FITUR], tr[TARGET])  # latih baseline
            x = metrik(te[TARGET], prediksi(p, te[FITUR]))  # nilai model
            z = metrik(te[TARGET], q.predict(te[FITUR]))  # nilai baseline
            seeds.append({"platform": nama, "seed": s, **x,  # simpan hasil seed ini
                          "MAE_baseline": z["MAE"], "RMSE_baseline": z["RMSE"]})

        ax.scatter(yh, test[TARGET] - yh, s=18)  # titik residual (aktual - prediksi)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)  # garis nol
        ax.set(title=nama, xlabel="Prediksi (Rp)", ylabel="Residual (Rp)")  # judul dan label sumbu

    fig.tight_layout()  # rapikan jarak grafik
    fig.savefig(HASIL / "plot_residual.png", dpi=220)  # simpan gambar plot
    ringkas, seeds = pd.DataFrame(ringkas), pd.DataFrame(seeds)  # ubah menjadi tabel
    uji, info = pd.concat(uji), pd.DataFrame(info)  # gabungkan tabel
    for nama_file, tabel in [("metrik", ringkas), ("multi_seed", seeds),  # simpan semua tabel
                             ("prediksi_uji", uji), ("info_model", info),
                             ("komparasi_jarak", pd.DataFrame(jarak_cmp))]:
        tabel.to_csv(HASIL / f"{nama_file}.csv", index=False)  # tulis ke CSV
    tampilkan(info.set_index("platform"), ringkas, seeds, pd.DataFrame(jarak_cmp))  # cetak hasil ke terminal


def rp(x):  # format ribuan pakai titik
    return f"{x:,.0f}".replace(",", ".")  # contoh: 4055 -> 4.055


def tampilkan(info, ringkas, seeds, jarak):  # cetak tabel ringkas
    print(f"HASIL DATA UJI (seed {SEED})")  # judul tabel
    print(f"  {'':<14}{'MAE (Rp)':>10}{'RMSE (Rp)':>11}{'R2':>8}")
    for r in ringkas.itertuples():  # cetak tiap baris hasil
        print(f"  {r.platform + ' ' + r.model:<14}{rp(r.MAE):>10}{rp(r.RMSE):>11}{r.R2:>8.2f}")


if __name__ == "__main__":  # jalankan jika file dieksekusi
    main()  # mulai program