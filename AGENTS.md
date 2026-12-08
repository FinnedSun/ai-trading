# AGENTS.md — Aturan & Konteks Proyek AI Trading XAU/USD (Finex MT5)

Dokumen ini wajib dibaca oleh setiap AI/agent di awal sesi baru agar langsung memahami konteks, arsitektur, batasan broker, dan aturan keamanan proyek ini tanpa perlu dijelaskan ulang oleh pengguna.

---

## 1. Profil Pengguna & Gaya Komunikasi
- **Bahasa:** Selalu gunakan **Bahasa Indonesia** yang jelas, ringkas, dan minim jargon teknis yang membingungkan.
- **Tujuan Pengguna:** Sistem **AI trading otonom penuh** pada **XAU/USD** di **Finex MetaTrader 5 (MT5)** — AI membaca data pasar, menghitung fitur, memutuskan sinyal, dan mengeksekusi order + SL/TP tanpa intervensi analisis manual pengguna.
- **Jam Operasional Laptop:** Pengguna biasanya menyalakan laptop Mac sekitar **3 jam per hari** (mode sesi 3 jam). Jangan berasumsi laptop menyala 24/7 kecuali pengguna menggunakan VPS Windows.

---

## 2. Lingkungan Teknis & Kredensial (Wajib Dipatuhi)
- **Python Environment:** Selalu gunakan `.venv/bin/python` dan `.venv/bin/pytest` (**Python 3.12**). Jangan memakai `python3` global (3.15).
- **Koneksi MetaTrader 5 (macOS):**
  - Terhubung langsung ke **MT5 Built-in Terminal MCP Server** (`http://localhost:22346/mcp`) — **tidak perlu ekspor CSV manual** dan **tidak perlu menulis/memasang EA MQL5 manual** untuk fase Demo saat ini.
  - Gunakan `http://localhost:22346/mcp` (bukan `127.0.0.1`, karena MT5 MCP menolak akses IP langsung dengan HTTP 400) dan selalu lewat `ProxyHandler({})` seperti di `src/xauusd_lab/mt5_mcp.py`.
  - Token MCP disimpan di `.env` (`MT5_MCP_URL`, `MT5_MCP_TOKEN`). **DILARANG keras** meng-commit `.env`, mencetak token ke log/chat, atau menaruh secret di kode.
- **Kunci Akun Demo:** `src/xauusd_lab/demo_runner.py` wajib menolak berjalan jika `account_type != "demo"`. Jangan pernah menghapus pengaman ini tanpa persetujuan eksplisit pengguna setelah lulus *forward testing*.

---

## 3. Realitas Broker Finex (`FinexBisnisSolusi-Demo`)
- **Akun:** Reguler (**tidak ada Akun Cent**), `contract_size = 100.0` oz/lot, `min_lot = 0.01`, `max_leverage = 500`, `typical_spread_usd ≈ $0.18`.
- **Implikasi Margin:** `0.01` lot `XAUUSD` membutuhkan margin `~$7.56` (pada harga emas `~$3.780`), dan gerak `$1` mengubah saldo `$1`.
- **Field Khusus MT5 MCP Finex:** Objek posisi terbuka memakai `position_id` dan `create_time` (waktu server `UTC+2`), bukan `ticket`/`time`. Gunakan helper `_position_ticket()` di `demo_runner.py`.

---

## 4. Hasil Riset & Model yang Tersedia
1. **`H1` Conservative GO Winner (Teruji Lulus 4/4 Gate):**
   - Backtest OOS 6 bulan (dari 2 tahun data asli Finex, 11.484 bar): **Profit Factor `1.62`**, **Return `+35.88%`**, **Max DD `11.11%`**, **63 trade**, **60% Positive Fold**.
   - Artefak: `artifacts/phase1_v3/h1_live_demo_lgbm.pkl` (dilatih pada 11.487 bar `H1+H4+D1` penuh), `tp_mult=2.0`, `sl_mult=1.0`, `max_holding_bars=36`, `prob_threshold=0.485`.
2. **`M15` Active 3-Hour Demo Preset (Untuk Sesi Laptop 3 Jam):**
   - Data 1 tahun Finex `M15`: `lightgbm` (`SL 1.5 × ATR`) mencapai PF `1.38`, Return `+28.15%`, Max DD `8.51%` (NO-GO hanya di *Pos Fold Ratio* `40%`).
   - Artefak: `artifacts/phase1_v3/m15_live_demo_lgbm.pkl` (dilatih pada 23.394 bar `M15+H1+H4` penuh), `tp_mult=2.5`, `sl_mult=1.5`, `max_holding_bars=12`, `prob_threshold=0.41`.
3. **`M1` (1 Menit) Dilarang untuk Produksi:** Terbukti gagal di backtest 42.697 bar (`PF <= 1.03`) dan kalah 4/4 di uji *live* karena *spread* `$0.18` + *slippage* `~$0.10` memakan 15–28% dari `ATR` 1 menit (`~$1.45`).

---

## 5. Aturan Rekayasa Anti-Leakage & Risk Gate (Tidak Boleh Dilanggar)
- **Anti-Lookahead & Stasioneritas:**
  - Fitur timeframe lebih tinggi (`H1`/`H4`/`D1`) wajib di-`shift(1)` lewat `align_higher_timeframe()`.
  - Kolom `atr_14` (nominal USD) **wajib dibuang** dari input fitur ML via `_feature_frame(X)` dan hanya dipakai untuk ukuran SL/TP/lot.
  - Saat *live*, buang bar yang masih terbentuk (`bar_ts >= floor(now)`).
  - Validasi wajib memakai `TimeSeriesSplit(gap=max_holding_bars)` dengan `StandardScaler` di dalam `Pipeline`, dan *tie-break* TP/SL di bar yang sama selalu dihitung **kena SL dulu**.
- **Deterministic Risk Gate:**
  - **Daily Profit Cap (`+15%` realized):** Batas berhenti profit harian (bukan target paksaan); reset saat berganti `server_date`.
  - **Daily Loss Limit (`-5%` standar / `-15%` mode agresif demo):** Tutup posisi aktif dan kunci entry hingga hari server berikutnya.
  - **Batas Lain:** Maks `1` posisi terbuka, wajib *server-side SL/TP*, blokir jam *rollover* (`21:00–22:00 UTC`) dan ±30 menit berita CPI/NFP/FOMC (`data/usd_high_impact_calendar.json`).

---

## 6. Database Post-Mortem & Perintah Utama
- **SQLite Journal:** Semua siklus per bar, *snapshot* 8 fitur utama, probabilitas `p_long`/`p_short`, dan hasil transaksi tersinkronisasi ke `artifacts/trading_journal.db` (`src/xauusd_lab/journal.py`). Saat pengguna meminta analisis kesalahan/perbaikan, **selalu periksa database ini dan riwayat MT5 terlebih dahulu** sebelum mengubah model.
- **Menjalankan seluruh tes:**
  ```bash
  .venv/bin/pytest -v
  ```
- **Melihat ringkasan & diagnosis transaksi rugi:**
  ```bash
  .venv/bin/python scripts/report_journal.py
  ```
- **Menjalankan Bot Demo `M15` Agresif (Sesi 3 Jam):**
  ```bash
  .venv/bin/python -u scripts/run_demo_bot.py --model artifacts/phase1_v3/m15_live_demo_lgbm.pkl --timeframe M15 --tp-mult 2.5 --sl-mult 1.5 --max-holding-bars 12 --risk-per-trade 0.03 --daily-loss-limit -0.15 --max-session-hours 3.0 --loop --execute
  ```
- **Menjalankan Bot Demo `H1` Konservatif (Pemenang GO):**
  ```bash
  .venv/bin/python -u scripts/run_demo_bot.py --model artifacts/phase1_v3/h1_live_demo_lgbm.pkl --timeframe H1 --tp-mult 2.0 --sl-mult 1.0 --max-holding-bars 36 --risk-per-trade 0.005 --daily-loss-limit -0.05 --loop --execute
  ```
