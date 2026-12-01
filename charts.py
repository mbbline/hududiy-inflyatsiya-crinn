"""Maqoladagi 1–3-rasmlarni out_cpi.json natijalaridan chizadi (fig/ papkasiga, 300 dpi).
Ishga tushirish:  python charts.py   (avval: python experiment.py cpi)"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10})
os.makedirs("fig", exist_ok=True)
D = json.load(open("out_cpi.json"))
DARK, LIGHT, RED = "#1f3b63", "#9bb7d4", "#c0392b"


def clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


# 1-rasm: hududiy diapazon, 2010–2026
df = pd.DataFrame(D["data_rows"])
df["date"] = pd.to_datetime(df["date"])
fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=300)
ax.fill_between(df.date, df.L, df.U, color=LIGHT, alpha=.85, step="mid", label="Hududiy diapazon [min, maks]")
ax.plot(df.date, df.national, color=DARK, lw=.9, label="Hududlar boʻyicha oʻrtacha")
first_real = df.loc[df.tier == "real", "date"].min()
ax.axvspan(first_real, df.date.max(), color="#f2c14e", alpha=.25, label="Rasmiy maʼlumotlar (2024–2026)")
ax.axhline(0, color="grey", lw=.5)
ax.set_ylabel("Oylik oʻzgarish, %")
ax.legend(loc="upper right", fontsize=8.5, frameon=False)
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
clean(ax); fig.tight_layout(); fig.savefig("fig/fig1.png"); plt.close()

# 2-rasm: test davri, CR-INN + ACP prognoz intervali
MON = ["yan", "fev", "mar", "apr", "may", "iyun", "iyul", "avg", "sen", "okt", "noy", "dek"]
T = D["test_rows"]
fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
for i, r in enumerate(T):
    ax.plot([i, i], [r["CR-INN + ACP|L"], r["CR-INN + ACP|U"]], color=LIGHT, lw=9, solid_capstyle="butt",
            label="CR-INN + ACP 90 % prognoz intervali" if i == 0 else None)
    ax.plot([i, i], [r["L"], r["U"]], color=DARK, lw=3, label="Haqiqiy hududiy diapazon" if i == 0 else None)
    ax.plot(i, r["y"], "o", color=RED, ms=4, label="Milliy inflyatsiya" if i == 0 else None)
ax.set_xticks(range(len(T)))
ax.set_xticklabels([MON[int(r["date"][5:7]) - 1] + "\n" + r["date"][2:4] for r in T], fontsize=8)
ax.axhline(0, color="grey", lw=.5); ax.set_ylabel("Oylik oʻzgarish, %")
ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2); ax.set_ylim(-1.6, 2.9)
clean(ax); fig.tight_layout(); fig.savefig("fig/fig2.png"); plt.close()

# 3-rasm: Winkler bahosi va qoplash
NAMES = {"Random walk": "Tasodifiy sayr", "Random walk + ACP": "Tasodifiy sayr + ACP"}
M = [(k, v) for k, v in D["metrics"].items() if not k.startswith("CR-INN-C")]
M.sort(key=lambda kv: kv[1]["Winkler"], reverse=True)
fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=300)
ax.barh([NAMES.get(k, k) for k, _ in M], [v["Winkler"] for _, v in M],
        color=[DARK if "ACP" in k else LIGHT for k, _ in M])
for i, (k, v) in enumerate(M):
    txt = f"{v['Winkler']:.3f}   (qoplash {100 * v['PICP']:.1f} %)".replace(".", ",")
    ax.text(v["Winkler"] + .08, i, txt, va="center", fontsize=8.5)
ax.set_xlabel("Winkler bahosi (kichik qiymat yaxshiroq), foiz punkt"); ax.set_xlim(0, 10.5)
clean(ax); fig.tight_layout(); fig.savefig("fig/fig3.png"); plt.close()
print("fig/fig1.png, fig/fig2.png, fig/fig3.png tayyor")
