## Untouched Post-June-2025 Holdout (Agmarknet 2.0)
Frozen models trained strictly on `2023-06-06` -> `2025-06-11` and scored **once** on unseen APMC Hubballi (Puna) prices (`2025-07-01` -> `2025-09-10`, `n=31` valid 7-day target rows from 5 exported monthly reports, including `Arrivals (Metric Tonnes)`):

| Model | Holdout MAE (Rs/q) | Holdout RMSE (Rs/q) |
| :--- | :---: | :---: |
| **7-day obs mean** | **Rs 186.83** | Rs 238.37 |
| Naive (`last price`) | Rs 193.55 | **Rs 235.55** |
| Frozen XGBoost (5 price features) | Rs 197.90 | Rs 244.99 |
| Frozen XGBoost + Bengaluru Arbitrage* | Rs 301.99 | Rs 355.97 |

- **Arrivals check:** Raw correlation between `Arrivals (Metric Tonnes)` and 7-day future price change across 51 observed days was `-0.025` (minimal linear signal).
- **Conclusion:** For rupee price prediction, the honest production baseline to ship is the **7-day observed rolling mean** (served as the primary forecast in `src/app.py`, with the `days_since_last_obs > 3` staleness flag).

### Holdout Classifier Result (Post-June-2025, `n=31`, +/-5% Band)
| Model | Holdout Acc | Holdout Macro F1 |
| :--- | :---: | :---: |
| Majority class | 0.387 | 0.186 |
| 7d trend continues | 0.258 | 0.245 |
| 7d obs-mean dir | 0.387 | 0.338 |
| **Frozen XGBoost (5 price features)** | **0.581** | **0.419** |

Per-class report (Frozen XGBoost): `Down (>5%)` precision **0.88**, recall `0.47` (`n=15`) | `Up (>5%)` recall **0.92**, precision `0.50` (`n=12`) | `Flat (+/-5%)` F1 **0.00** (`n=4`). Encouraging directional signal on strong swings, though `n=31` overlapping rows is still small.

### *Bengaluru Arbitrage Holdout — Inconclusive (Data Audit Catch)
Running `src/sanity_check_blr.py` showed the holdout Bengaluru series could **not** validly test generalization:
- **Kaggle (train):** `Bangalore` — 4 varieties (`Onion`, `Local`, `Bangalore-Samall`, `Puna`; 296 rows each), `Modal_Price` median **Rs 2,000/q** (range Rs 500–Rs 6,500).
- **Agmarknet 2.0 (holdout):** `Bengaluru APMC` — `Bangalore-Samall` **only** (114 rows), `Modal_Price` median **Rs 500/q** (range Rs 300–Rs 800).

Because of this variety and 4x price-scale mismatch, the `XGB + BLR` holdout error (`Rs 301.99` MAE) is logged as **inconclusive**, not a falsification of cross-market arbitrage.

## Data Setup (Raw Files Excluded from Git)
1. **Training data (`2023-06-06` -> `2025-06-11`):** Place `Agriculture_price_dataset.csv` into `data/raw/` and run preprocessing + Open-Meteo weather ingestion to generate `hubli_weather_daily.csv` and `data/processed/hubli_onion_puna_daily.csv`.
2. **Holdout data (`2025-07-01` -> `2025-09-10`):** From `https://agmarknet.gov.in` -> *Reports -> Date Wise Prices For Specified Commodity*, export **Karnataka -> Onion** month-by-month into `data/raw/` keeping the default `Date_wise_Prices_for_Specified_Commodity_*.csv` filename pattern.
# Mandi Price Forecast — Hubli Amaragol APMC (Onion - Puna)

Full-stack agricultural commodity price forecasting web app built with **FastAPI**, **SQLite**, **Python**, and **React (Vite + Recharts)**.

- **Live Dashboard:** https://mandi-forecast.vercel.app
- **Backend API & Docs:** https://mandi-forecast.onrender.com/docs
- **GitHub Repo:** https://github.com/VaishhnaviVS/mandi-forecast

> *Note: The backend runs on Render's free tier, so the very first chart load may take ~30–60 seconds to wake up from sleep. Subsequent requests are fast.*

## Why a 7-Day Rolling Mean Baseline?
This project originally evaluated XGBoost alongside cross-market features, but on untouched holdout data, the **7-day observed rolling mean baseline** generalized more reliably and handled missing market-day gaps cleanly without distorting trends.