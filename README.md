# Hududiy inflyatsiyani interval neyron tarmoqlar yordamida prognozlash

Maqola: Moʻminov B.B., Begmatova N.H. «Hududiy inflyatsiyani interval neyron tarmoqlar yordamida prognozlash» // Iqtisodiyot va innovatsion texnologiyalar.

Repozitoriyda maqoladagi 4–5-jadval va 1–3-rasmlarni qayta hosil qiluvchi dasturiy kod va maʼlumotlar joylashgan.

## Tarkibi

| Fayl | Mazmuni |
|---|---|
| `data/cpi_regions_2024_2026.csv` | 14 hudud boʻyicha oylik isteʼmol narxlari indeksi (oldingi oyga nisbatan), 2024-01 – 2026-10. Manba: Oʻzbekiston Respublikasi Milliy statistika qoʻmitasi, siat.stat.uz, 4690-maʼlumotlar toʻplami (CC BY 4.0) |
| `data/anchors.json` | Rasmiy yillik koʻrsatkichlar (dekabrdan dekabrgacha inflyatsiya, 2010–2025) va boshqa tayanch qiymatlar |
| `data/cpi_monthly.csv` | Tajribada ishlatilgan oylik interval qator (L, U, milliy, `tier`): `real` — rasmiy maʼlumot, `anchored` — rasmiy yillik koʻrsatkichlarga bogʻlangan rekonstruksiya (2010–2023) |
| `build_data.py` | `cpi_monthly.csv` faylini qayta tuzadi (rekonstruksiya tartibi maqolaning metodologiya boʻlimida) |
| `crinn.py` | CR-INN tarmogʻi, taqqoslash modellari (tasodifiy sayr, CRM-AR, Holt-I, iMLP), adaptiv konformal kalibrlash, baholash mezonlari, Dibold–Mariano testi |
| `experiment.py` | Siljuvchi boshlangʻich nuqta sxemasidagi tajriba; natija `out_cpi.json` va ekranga chiqadi |
| `charts.py` | Maqoladagi 1–3-rasmlarni `fig/` papkasiga chizadi |
| `out_cpi.json`, `log_cpi.txt` | Mualliflar olgan natijalar (tekshirish uchun) |

## Ishga tushirish

```bash
pip install -r requirements.txt
python build_data.py        # data/cpi_monthly.csv (ixtiyoriy, fayl tayyor holda berilgan)
python experiment.py cpi    # 4–5-jadval natijalari, ~1 daqiqa
python charts.py            # 1–3-rasmlar
```

Barcha tasodifiy jarayonlar qatʼiy seed qiymatlari bilan boshqariladi (rekonstruksiya: 11; neyron tarmoqlar: 0–4), shuning uchun natijalar `log_cpi.txt` dagi qiymatlar bilan bir xil chiqadi (Python 3.13, NumPy 2.5, pandas 3.0, scikit-learn 1.9 da tekshirilgan).

`data/` papkasidagi faylni xuddi shu tuzilishdagi yangi rasmiy maʼlumotlar bilan almashtirib, kodni oʻzgartirmasdan hisob-kitobni takrorlash mumkin.

## Litsenziya

Kod — MIT litsenziyasi. Rasmiy statistika maʼlumotlari — CC BY 4.0 (manba koʻrsatilishi shart).

---

**English.** Code and data for the article "Forecasting regional inflation using interval neural networks" (B.B. Mo'minov, N.H. Begmatova). Run `python experiment.py cpi` to reproduce Tables 4–5 and `python charts.py` for Figures 1–3.
