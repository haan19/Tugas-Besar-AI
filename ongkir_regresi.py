from pathlib import Path  

import matplotlib  
matplotlib.use("Agg")  
import matplotlib.pyplot as plt  
import numpy as np 
import pandas as pd  
from sklearn.compose import ColumnTransformer  
from sklearn.dummy import DummyRegressor  
from sklearn.linear_model import LinearRegression  
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  
from sklearn.model_selection import KFold, cross_validate, train_test_split  
from sklearn.pipeline import Pipeline  
from sklearn.preprocessing import StandardScaler  

FOLDER = Path(__file__).resolve().parent  
DATA = FOLDER / "all_months_shopee_jne_150_excel.csv"  
HASIL = FOLDER / "hasil"  
SEED = 42  
TARGET = "Perkiraan Ongkos Kirim" 
FITUR_3 = ["harga_satuan", "total_weight_gr", "total_qty"] 
FITUR = FITUR_3 + ["jarak_km"]  

JARAK_KM = {"JKT": 10, "TGR": 25, "BKS": 25, "DPK": 30, "BGR": 55, "BDG": 150} 
PLATFORM = ["SPX", "JNE"]  


def kode_zona(kota): 
    k = str(kota).upper()  
    for kata, kode in [("BANDUNG", "BDG"), ("CIMAHI", "BDG"), ("JAKARTA", "JKT"), ("DEPOK", "DPK"),  
                       ("BOGOR", "BGR"), ("TANGERANG", "TGR"), ("BEKASI", "BKS")]:
        if kata in k:  
            return kode  
    return None  



def muat_data():  
    df = pd.read_csv(DATA, encoding="utf-8-sig")  
    df = df[df["Status Pesanan"].str.strip().str.lower() != "batal"]  
    df = df.dropna(subset=["Opsi Pengiriman", "total_qty", "total_weight_gr",  
                           "Total Pembayaran", TARGET])
    df = df.drop_duplicates(subset="order_id").copy()  
    df["harga_satuan"] = df["Total Pembayaran"] / df["total_qty"].replace(0, 1)  
    df["jarak_km"] = df["Kota/Kabupaten"].map(kode_zona).map(JARAK_KM)  
    df = df.dropna(subset=["jarak_km"])  
    df["platform"] = df["Opsi Pengiriman"].str.upper().str.extract(r"(SPX|JNE)")[0]  
    df = df.dropna(subset=["platform"])  
    return df.reset_index(drop=True)  



def buat_pipeline(fitur=FITUR):  
    praproses = ColumnTransformer([("skor_z", StandardScaler(), fitur)])  
    return Pipeline([("praproses", praproses), ("regresi", LinearRegression())])  


def buat_baseline():  
    return DummyRegressor(strategy="mean") 

def prediksi(model, X):  
    return np.maximum(0, model.predict(X))   

def metrik(y, yh):  
    mse = mean_squared_error(y, yh) 
    return {"MAE": mean_absolute_error(y, yh), "MSE": mse,  
            "RMSE": np.sqrt(mse), "R2": r2_score(y, yh)}  


def bagi(d, seed=SEED):  
    return train_test_split(d, test_size=0.2, random_state=seed)  


def koefisien_asli(model):  
    skala = model.named_steps["praproses"].named_transformers_["skor_z"]  
    reg = model.named_steps["regresi"]  
    b = reg.coef_ / skala.scale_  
    return reg.intercept_ - np.sum(b * skala.mean_), b  



def main():  # program utama
    HASIL.mkdir(exist_ok=True)  
    df = muat_data()  
    ringkas, seeds, uji, info, jarak_cmp = [], [], [], [], []  
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))  

    for ax, nama in zip(axes, PLATFORM):  
        d = df[df["platform"] == nama]  
        train, test = bagi(d)                       
        model = buat_pipeline().fit(train[FITUR], train[TARGET])  
        base = buat_baseline().fit(train[FITUR], train[TARGET])  
        yh, yb = prediksi(model, test[FITUR]), base.predict(test[FITUR])  
        m, mb = metrik(test[TARGET], yh), metrik(test[TARGET], yb)  
        ringkas += [{"platform": nama, "model": "Baseline", **mb},  
                    {"platform": nama, "model": "OLS", **m}]

        cv = cross_validate(buat_pipeline(), train[FITUR], train[TARGET],  
                            cv=KFold(5, shuffle=True, random_state=SEED),
                            scoring="neg_mean_absolute_error")
        b0, b = koefisien_asli(model)  

        
        A = np.column_stack([np.ones(len(train)), train[FITUR]])  
        beta = np.linalg.lstsq(A, train[TARGET], rcond=None)[0]  
        acuan = np.maximum(0, np.column_stack([np.ones(len(test)), test[FITUR]]) @ beta)  

        t = test[["order_id", "platform", "Total Pembayaran", *FITUR, TARGET]].copy() 
        t["prediksi"], t["acuan_numpy"], t["baseline"] = yh, acuan, yb  
        uji.append(t) 

        info.append({"platform": nama, "n": len(d), "n_latih": len(train), "n_uji": len(test),
                     "rata_ongkir": d[TARGET].mean(), "std_ongkir": d[TARGET].std(),
                     "b0": b0, "b1": b[0], "b2": b[1], "b3": b[2], "b4": b[3],
                     "cv_mae": -cv["test_score"].mean(), "cv_std": cv["test_score"].std()})

        
        for label, f in [("tanpa_jarak", FITUR_3), ("dengan_jarak", FITUR)]: 
            c = cross_validate(buat_pipeline(f), train[f], train[TARGET],  
                               cv=KFold(5, shuffle=True, random_state=SEED),
                               scoring="neg_mean_absolute_error")
            p = buat_pipeline(f).fit(train[f], train[TARGET]) 
            mae10 = [] 
            for s in range(10):
                tr, te = bagi(d, s) 
                q = buat_pipeline(f).fit(tr[f], tr[TARGET])
                mae10.append(mean_absolute_error(te[TARGET], prediksi(q, te[f])))  
            jarak_cmp.append({"platform": nama, "model": label, "cv_mae": -c["test_score"].mean(),  
                              **metrik(test[TARGET], prediksi(p, test[f])),
                              "mae_10seed": np.mean(mae10)})

        for s in range(10):
            tr, te = bagi(d, s)  # pembagian data ke-s
            p = buat_pipeline().fit(tr[FITUR], tr[TARGET]) 
            q = buat_baseline().fit(tr[FITUR], tr[TARGET])
            x = metrik(te[TARGET], prediksi(p, te[FITUR])) 
            z = metrik(te[TARGET], q.predict(te[FITUR]))  
            seeds.append({"platform": nama, "seed": s, **x,  
                          "MAE_baseline": z["MAE"], "RMSE_baseline": z["RMSE"]})

        ax.scatter(yh, test[TARGET] - yh, s=18)  
        ax.axhline(0, color="black", linestyle="--", linewidth=1) 
        ax.set(title=nama, xlabel="Prediksi (Rp)", ylabel="Residual (Rp)") 

    fig.tight_layout() 
    fig.savefig(HASIL / "plot_residual.png", dpi=220)  
    ringkas, seeds = pd.DataFrame(ringkas), pd.DataFrame(seeds)  
    uji, info = pd.concat(uji), pd.DataFrame(info)  
    for nama_file, tabel in [("metrik", ringkas), ("multi_seed", seeds),  
                             ("prediksi_uji", uji), ("info_model", info),
                             ("komparasi_jarak", pd.DataFrame(jarak_cmp))]:
        tabel.to_csv(HASIL / f"{nama_file}.csv", index=False)  
    tampilkan(info.set_index("platform"), ringkas, seeds, pd.DataFrame(jarak_cmp)) 


def rp(x): 
    return f"{x:,.0f}".replace(",", ".") 


def tampilkan(info, ringkas, seeds, jarak): 
    print(f"HASIL DATA UJI (seed {SEED})") 
    print(f"  {'':<14}{'MAE (Rp)':>10}{'RMSE (Rp)':>11}{'R2':>8}")
    for r in ringkas.itertuples():  
        print(f"  {r.platform + ' ' + r.model:<14}{rp(r.MAE):>10}{rp(r.RMSE):>11}{r.R2:>8.2f}")


if __name__ == "__main__":  
    main() 
