# AI Trading XAU/USD (Finex MT5)

Sistem trading otonom XAU/USD menggunakan model Machine Learning (`LightGBM`) yang terhubung langsung ke **MetaTrader 5 Built-in MCP Server** pada broker **Finex (`FinexBisnisSolusi-Demo`)**.

> **Keamanan:** Bot ini dikunci hanya untuk akun **Demo** (`account_type == "demo"`). Jangan pernah meng-commit file `.env` atau token MT5 MCP ke repository.

---

## Prasyarat di Windows EC2 (24/7)

1. **Git for Windows** — download dari [git-scm.com/download/win](https://git-scm.com/download/win) (gunakan pengaturan default).
2. **Python 3.12 (64-bit)** — download dari [python.org/downloads](https://www.python.org/downloads/) (**wajib centang `Add python.exe to PATH`** saat instalasi).
3. **MetaTrader 5 (Finex)** — login ke akun **Demo** (`FinexBisnisSolusi-Demo`) dan aktifkan **MT5 Built-in MCP Server** pada port `22346`.

---

## Cara Setup Setelah `git clone` di Windows

Buka **PowerShell** di Windows, lalu jalankan langkah berikut:

### 1. Clone Repository
```powershell
cd C:\
git clone https://github.com/FinnedSun/ai-trading.git
cd C:\ai-trading
```

### 2. Siapkan Virtual Environment & Install Dependensi
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 3. Buat File `.env` dari Template `.env.local`
```powershell
Copy-Item .env.local .env
notepad .env
```
Isi `MT5_MCP_TOKEN` dengan token dari MT5 MCP Server Anda, lalu simpan (`Ctrl + S`).

### 4. Salin Model Terlatih (`.pkl`)
Folder `artifacts/` tidak ikut ter-upload ke GitHub (ada di `.gitignore`). Salin minimal satu file model berikut dari MacBook ke folder `C:\ai-trading\artifacts\phase1_v3\` (bisa lewat **File Transfer** di RustDesk, ukurannya hanya ~340 KB):
- `h1_live_demo_lgbm.pkl` — **Rekomendasi 24/7** (`H1` Conservative GO Winner)
- `m15_live_demo_lgbm.pkl` — Preset aktif `M15`

### 5. Verifikasi Tes
```powershell
.venv\Scripts\pytest -v
```

---

## Menjalankan Bot (Mode Demo)

### Preset 24/7: `H1` Konservatif (Rekomendasi VPS)
```powershell
.venv\Scripts\python -u scripts\run_demo_bot.py --model artifacts\phase1_v3\h1_live_demo_lgbm.pkl --timeframe H1 --tp-mult 2.0 --sl-mult 1.0 --max-holding-bars 36 --risk-per-trade 0.005 --daily-loss-limit -0.05 --loop --execute
```

### Preset Aktif: `M15`
```powershell
.venv\Scripts\python -u scripts\run_demo_bot.py --model artifacts\phase1_v3\m15_live_demo_lgbm.pkl --timeframe M15 --tp-mult 2.5 --sl-mult 1.5 --max-holding-bars 12 --risk-per-trade 0.03 --daily-loss-limit -0.15 --loop --execute
```

### Melihat Laporan & Diagnosis Transaksi
```powershell
.venv\Scripts\python scripts\report_journal.py
```
