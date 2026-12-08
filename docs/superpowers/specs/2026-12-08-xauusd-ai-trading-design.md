# Desain Sistem AI Trading Otonom XAU/USD (Finex MT5)

**Tanggal:** 2026-12-08  
**Status:** Approved (2026-12-08)  
**Instrumen Utama:** XAU/USD (Emas vs Dolar AS)  
**Broker & Platform Target:** PT Finex Bisnis Solusi Futures (Finex) — MetaTrader 5 (MT5)

---

## 1. Tujuan & Latar Belakang (*Intent & Why*)

Pengguna ingin memiliki sistem **AI trading otomatis penuh** untuk instrumen **XAU/USD** yang terhubung ke akun **MetaTrader 5 (MT5) Finex**, sehingga AI menangani seluruh proses teknis—membaca pergerakan harga (*chart*), menghitung indikator, menilai kondisi pasar, hingga membuka dan menutup transaksi—tanpa pengguna harus memahami analisis teknikal atau melakukan intervensi manual.

Pengguna menginginkan pendekatan bertahap yang disiplin dan **tidak agresif**:
1. **Tahap 1 — Lab Eksplorasi & Validasi Algoritma (Terlebih Dahulu):** Sebelum menghubungkan apa pun ke pasar nyata atau bahkan mengandalkan satu strategi di akun demo, sistem harus menguji berbagai kombinasi indikator, fitur, dan model AI secara objektif di data historis hingga ditemukan algoritma terbaik yang benar-benar layak dipercaya (*confident*).
2. **Tahap 2 — Otomasi Akun Demo Finex MT5:** Setelah ada algoritma yang lulus kriteria kelayakan pada Tahap 1, sistem dihubungkan ke **Akun Demo Finex MT5** untuk uji jalan *real-time* (termasuk simulasi skenario modal **\$12** serta pembanding saldo demo sehat), lengkap dengan aturan berhenti harian otomatis (**+15% Daily Profit Cap**) sebelum pernah mempertimbangkan uang sungguhan.

---

## 2. Goals, Non-Goals, dan Anti-Goals

### Goals (Target yang Harus Tercapai)
- **Lab Eksplorasi & Validasi Algoritma XAU/USD (Python):** Membangun pipeline riset yang menguji beragam keluarga indikator & model (*rule-based baseline*, LightGBM, XGBoost, dan Meta-Labeling) dengan validasi anti-kebocoran (*Walk-Forward Validation* + *25% Locked Out-of-Sample Vault*) serta simulasi biaya realistis Finex (*spread*, *slippage*, dan komisi/swap).
- **Simulasi Dual-Balance (\$12 vs Saldo Benchmark):** Menyajikan hasil uji khusus untuk realitas modal **\$12 pada 0.01 lot Finex XAU/USD** berdampingan dengan saldo benchmark yang proporsional (mis. \$500–\$1.000), agar kualitas sinyal AI tidak tercampur dengan risiko kekurangan margin (*under-capitalization*).
- **Jembatan Otomasi Penuh ke Akun Demo Finex MT5:** Setelah Tahap 1 lulus, menyediakan layanan Python AI + EA MQL5 tipis yang menjalankan trading otomatis penuh di MT5 Demo Finex dengan **Deterministic Risk Gate** tersandi keras (*hard-coded*).

### Non-Goals (Di Luar Cakupan Versi Ini)
- **Trading dengan uang sungguhan (*live real-money*)** pada milestone ini—sistem wajib lulus *backtest* dan uji *forward testing* di Akun Demo Finex terlebih dahulu.
- **Pemakaian API LLM / Vision berbayar** di versi 1 (biaya operasional harus **\$0** agar proporsional dengan target modal \$12).
- ***High-frequency tick scalping*** di bawah timeframe 1 menit.
- **Membangun aplikasi *charting* atau antarmuka trading manual** untuk pengguna.

### Anti-Goals (Kegagalan yang Wajib Dicegah)
- ***Backtest Overfitting / Multiple-Testing Bias*:** Memilih satu indikator "juara" hanya karena kebetulan terlihat bagus pada satu rentang data historis.
- ***Look-Ahead Bias* & Kebocoran Data:** Menggunakan harga *close* candle yang belum selesai terbentuk, melakukan `StandardScaler` secara global sebelum pembagian *train/test*, atau memakai *random split* pada data *time-series*.
- **Gaya Agresif / *Gambling*:** Memaksa bot masuk pasar demi mengejar target +15%/hari, memakai *martingale*, *averaging down* tanpa batas, atau membuka posisi tanpa *Stop-Loss*.
- **Kegagalan Senyap (*Silent Disconnect*) & Posisi Tanpa Pelindung:** Koneksi MT5–Python terputus tanpa log/alert atau posisi terbuka tanpa *server-side Stop-Loss* di server Finex.

---

## 3. Batasan Teknis & Realitas Finex MT5 (*Constraints*)

### A. Spesifikasi Broker Finex (PT Finex Bisnis Solusi Futures)
- **Regulasi & Platform:** Teregulasi BAPPEBTI, mendukung penuh **MetaTrader 5 (MT5)** dan mengizinkan penggunaan **Expert Advisor (EA)**.
- **Tipe Akun & Lot Minimum:** Finex hanya menyediakan **Akun Reguler** (**tidak ada Akun Cent**). Volume transaksi minimum untuk XAU/USD adalah **0.01 lot** (*contract size* = 100 troy oz per 1 lot, sehingga 0.01 lot = 1 troy oz).
- **Leverage:** Maksimal **1:500**.
- **Kalibrasi Spesifikasi & Biaya Finex *(Keputusan Kami)*:**
  - Pada **Tahap 1 (Backtest)**, parameter biaya Finex (spread normal & rollover, komisi jika ada, swap long/short, serta `stop-out level`) dibuat terkonfigurasi dalam satu file profil broker (`finex_xauusd_profile`), yang dikalibrasi dari akun demo Finex MT5 pengguna sebelum uji kelayakan final.
  - Pada **Tahap 2 (Live Demo EA)**, `FinexBridgeEA.mq5` membaca otomatis nilai aktual dari server MT5 Finex (`SYMBOL_TRADE_STOPS_LEVEL`, *spread* real-time, `TRADE_CONTRACT_SIZE`, dan *server time*) di setiap siklus agar order tidak pernah ditolak karena aturan jarak SL/TP atau jam server.
- **Implikasi Matematis untuk Modal \$11–\$12 pada XAU/USD:**
  - Margin untuk 0.01 lot XAU/USD sekitar **\$5–\$6** (mengikuti harga emas saat itu dengan leverage 1:500).
  - Setiap pergerakan harga emas sebesar **\$1** mengubah saldo akun sebesar **\$1**.
  - Artinya, pada modal \$12, ruang gerak sebelum terkena *margin call / stop out* hanya sekitar \$5–\$6, padahal volatilitas harian XAU/USD sering mencapai \$20–\$60+.
  - **Keputusan Desain:** Sistem harus secara transparan melaporkan dua sisi pada laporan evaluasi: (1) performa murni algoritma pada saldo benchmark proporsional, dan (2) hasil simulasi bertahan hidup (*survival rate*) pada modal \$12 dengan 0.01 lot. Jika hasil simulasi menunjukkan modal \$12 terlalu sempit untuk 0.01 lot XAU/USD, laporan juga mencatat opsi pembanding instrumen bermargin jauh lebih kecil (misalnya **AUD/USD**) agar pengguna punya data objektif sebelum menyetor dana asli.

### B. Lingkungan Eksekusi Pengguna (macOS)
- Pengguna bekerja di **macOS** (Python dan `git` tersedia) dan telah mengunduh **MetaTrader 5 (MT5) Desktop untuk macOS**.
- Karena library Python resmi `MetaTrader5` hanya berjalan *native* di Windows, komunikasi antara otak AI Python dan MT5 Finex Desktop di Mac dirancang lewat **HTTP REST lokal (`127.0.0.1`)** menggunakan fungsi bawaan MQL5 `WebRequest()` (dengan URL lokal ditambahkan ke daftar *whitelist* di pengaturan MT5 Desktop).
- Dengan MT5 Desktop terpasang di Mac, data historis XAU/USD (`M15`, `H1`, `H4`) untuk Tahap 1 dapat diekspor langsung dari terminal Finex MT5, dan EA Tahap 2 (`FinexBridgeEA.mq5`) dapat dijalankan langsung di Mac yang sama.

### C. Aturan *Deterministic Risk Gate* (Tersandi Keras di Kode)
AI hanya menghasilkan **probabilitas arah & usulan sinyal**. Eksekusi tetap dikendalikan oleh gerbang risiko deterministik:
1. **Daily Profit Cap (+15%):** Dihitung dari *equity/balance* awal hari trading (mengikuti zona waktu server MT5). Begitu **profit terealisasi (*realized PnL*)** hari itu mencapai **+15%**, sistem berhenti membuka posisi baru sampai hari trading berikutnya *(Keputusan Kami: posisi yang sudah terlanjur terbuka dibiarkan berjalan sampai menyentuh server-side SL/TP agar konsisten dengan logika Triple-Barrier di Tahap 1)*. Ini adalah **batas atas berhenti**, bukan target paksaan—jika kondisi pasar buruk atau probabilitas AI rendah, bot sah menghasilkan 0% pada hari itu.
2. **Daily Loss Limit (-5%) *(Keputusan Kami)*:** Dihitung berdasarkan **realized PnL + floating PnL (ekuitas berjalan)**. Jika kerugian harian menyentuh **-5%** dari saldo awal hari, sistem langsung mengaktifkan *Kill Switch* (menutup posisi aktif jika perlu dan mengunci transaksi baru hingga hari berikutnya). *(Catatan khusus simulasi \$12: karena 0.01 lot XAU/USD dengan Stop-Loss ATR \$2–\$3 bernilai \$2–\$3 atau ~17%–25% dari \$12, sistem wajib mencatat **minimum-lot risk override** pada mode \$12 dan tetap memblokir entry apabila free margin di bawah batas aman).*
3. **Risiko per Transaksi & Server-Side SL/TP:** Target risiko **0,5%–1,0%** ekuitas berbasis *ATR Stop-Loss*. Setiap order **wajib** menyertakan *Stop-Loss* dan *Take-Profit* langsung di server Finex (*server-side SL/TP*), bukan disimpan di memori lokal bot.
4. **Max Open Positions:** Maksimal **1 posisi aktif** sekaligus pada XAU/USD (anti-*martingale*, anti-*averaging down*).
5. **Filter Waktu & Berita Makro AS *(Keputusan Kami)*:**
   - Hanya aktif pada sesi likuid (**London** & **New York**).
   - Blokir **pembukaan posisi baru** pada jam *rollover* harian dan jendela **±15–30 menit** di sekitar jadwal rilis berita berdampak tinggi USD (**CPI, NFP, dan FOMC**). Posisi yang *sudah terbuka* sebelum jendela berita/rollover tidak ditutup paksa, melainkan tetap dilindungi oleh *server-side SL/TP*.
   - Agar **nol penyimpangan (*zero logic drift*)** antara Tahap 1 dan Tahap 2 dengan biaya **\$0**, jadwal rilis historis dan mendatang untuk CPI/NFP/FOMC disimpan sebagai kalender statis/JSON lokal yang diterapkan baik saat *backtest* (Tahap 1) maupun *live demo* (Tahap 2).
   - Tolak order jika *spread* aktual MT5 melebihi ambang maksimum yang ditetapkan.
6. **Kill Switch Otomatis:** Menghentikan pembukaan posisi baru jika *Daily Loss Limit* tersentuh, terjadi kegagalan koneksi beruntun ke MT5/Python, atau data *candle* terbaru mengalami keterlambatan (*stale feed*).

---

## 4. Pendekatan yang Dipertimbangkan & Keputusan Arsitektur

| Pendekatan | Cara Kerja | Kelebihan | Trade-Off / Alasan Keputusan |
| :--- | :--- | :--- | :--- |
| **1. Hybrid Python AI Engine + Thin MQL5 EA Bridge *(Dipilih — Keputusan Kami)*** | Python menangani data, indikator, model ML, *backtest*, dan *Risk Gate*; EA MQL5 tipis di MT5 hanya mengirim *candle* tertutup & mengeksekusi order via HTTP REST. | Biaya operasional **\$0**; berjalan native di **macOS**; satu basis kode Python untuk riset & demo (*zero logic drift*). | Memerlukan 2 proses berjalan bersamaan saat Tahap 2 (Python service + MT5). |
| **2. Hybrid ML + Vision LLM Chart Reader** *(Ditolak untuk v1)* | Menambah panggilan API Vision LLM (Gemini/GPT) untuk membaca gambar *chart* dan berita sebelum entry. | Mendekati cara analisis visual manusia. | Biaya API bulanan dapat melampaui modal \$12; latensi lebih lambat; rawan *pretraining leakage* saat *backtest*. Dapat ditambah di v2. |
| **3. Pure MQL5 EA + Embedded ONNX** *(Ditolak untuk v1)* | Model dilatih di Python, diekspor ke `.onnx`, lalu seluruh indikator & *risk gate* ditulis ulang di MQL5. | Cukup menjalankan MT5 saja saat *live*. | Duplikasi logika indikator Python vs MQL5 rawan perbedaan hasil; sulit menarik kalender berita eksternal & *retraining* otomatis. |

**Alasan Pilihan:** Pengguna menyerahkan detail arsitektur kepada kami dan menginginkan eksplorasi indikator yang luas dengan biaya efisien sebelum demo. **Pendekatan 1** memberikan laboratorium riset tercepat, bebas biaya token, dan menjamin logika yang lolos uji di Tahap 1 adalah logika yang sama persis yang berjalan di Finex MT5 pada Tahap 2.

---

## 5. Rancangan Rinci 2 Tahap

### Tahap 1: Lab Eksplorasi & Validasi Algoritma XAU/USD (Prioritas Utama)

1. **Akuisisi & Sinkronisasi Data Historis**
   - **Sumber Utama (Akurasi Broker):** Ekspor data historis OHLCV XAU/USD langsung dari terminal **Finex MT5 Demo** (`M15`, `H1`, `H4`) agar harga, zona waktu server, dan perilaku *spread* identik dengan eksekusi Finex.
   - **Sumber Awal / Fallback Pipeline:** `yfinance` (`GC=F` / `XAUUSD=X`) hanya untuk memvalidasi mekanika pipeline awal jika ekspor CSV MT5 belum tersedia, namun keputusan kelayakan final tetap memakai data historis Finex MT5.
   - **Anti-Lookahead Multi-Timeframe:** Fitur dari timeframe lebih besar (`H1`, `H4`) wajib di-*shift* 1 bar (`shift(1)`) sebelum digabung ke timeframe eksekusi (`M15`) sehingga bot hanya membaca *candle* yang sudah resmi tutup.

2. **Ruang Eksplorasi Fitur & Indikator**
   Semua fitur dibuat stasioner (rasio, persentase perubahan, atau z-score bergulir—bukan nominal harga absolut):
   - **Tren:** Rasio harga terhadap EMA/SMA multi-periode, kemiringan (*slope*) EMA, ADX (+DI/-DI), posisi dalam saluran Donchian.
   - **Momentum:** RSI multi-periode, MACD histogram ternormalisasi ATR, Rate of Change (ROC), Stochastic.
   - **Volatilitas & Struktur Candle:** ATR%, lebar & posisi *Bollinger Bands*, rasio *body* dan *wick* atas/bawah *candle*, serta *return* lag beberapa periode.
   - **Konteks Waktu & Sesi:** Encoding siklikal jam UTC/WIB (`sin/cos`), penanda sesi London, sesi New York, dan *overlap* London–NY.

3. **Pelabelan Target (*Triple-Barrier Method*)**
   Setiap *candle* tidak dilabeli dengan arah harga tetap saja, melainkan berdasarkan penghalang mana yang tersentuh lebih dulu:
   - **Upper Barrier (Profit):** `+k_tp × ATR`
   - **Lower Barrier (Stop-Loss):** `-k_sl × ATR`
   - **Vertical Barrier (Timeout):** Batas maksimum `N` *candle* ke depan.
   *(Pendekatan ini mencerminkan realitas SL/TP di MT5).*

4. **Kandidat Algoritma yang Diadu Secara Adil**
   Seluruh kandidat diuji dengan biaya transaksi realistis (spread + slippage + komisi):
   - **Baseline 1 (Rule-Based Trend):** Crossover EMA + filter ADX.
   - **Baseline 2 (Rule-Based Mean Reversion):** Bollinger Bands + RSI.
   - **Model ML 1 (LightGBM):** Klasifikasi probabilitas arah *Triple-Barrier* dengan regularisasi & *early stopping*.
   - **Model ML 2 (XGBoost):** Pembanding GBDT dengan parameter regulasi L1/L2.
   - **Model ML 3 (Meta-Labeling):** Sinyal primer dari aturan teknikal/ML disaring oleh model ML sekunder untuk memprediksi apakah sinyal tersebut layak dieksekusi (meningkatkan presisi dan mengurangi *false signal*).

5. **Protokol Validasi Anti-Kebocoran & Kriteria "Pede" (Go/No-Go)**
   - **Pembagian Data:** **75%** pertama untuk *Walk-Forward Development* (`TimeSeriesSplit` dengan `gap >= label_horizon`, serta semua `Scaler`/selektor fitur dibungkus di dalam `sklearn.pipeline.Pipeline`), dan **25% terakhir dikunci sebagai *Out-of-Sample Vault*** yang hanya dibuka **satu kali** di akhir evaluasi.
   - **Kriteria Lulus Tahap 1 (Go/No-Go Gate ke Demo MT5):**
     - *Out-of-Sample Profit Factor* **≥ 1.25** setelah memperhitungkan *spread* dan *slippage*.
     - Ekspektasi bersih positif pada **≥ 60%** *fold* *walk-forward*.
     - *Max Drawdown* **≤ 15%** pada simulasi saldo *benchmark*.
     - Minimal **50 transaksi** pada data *out-of-sample* (cukup signifikan secara statistik).
   - **Jika belum ada kandidat yang lolos:** Sistem menghasilkan laporan kegagalan yang jujur (fitur mana yang lemah, dampak biaya spread, dan hasil uji ketahanan \$12) agar kita mengiterasi fitur/timeframe terlebih dahulu—**tidak memaksakan bot turun ke demo dengan strategi yang kalah**.

### Tahap 2: Bridge Otomasi Demo Finex MT5 (Setelah Tahap 1 Lulus)

```mermaid
flowchart LR
    MT5["Finex MT5 Demo<br/>(FinexBridgeEA.mq5)"] -->|"HTTP POST /signal<br/>(OHLCV closed bars, spread, balance)"| PY["Python AI Service<br/>(FastAPI + Model Pemenang)"]
    PY -->|"Risk Gate + Daily Cap +15%<br/>+ News/Rollover Filter"| DEC["Keputusan: BUY / SELL / HOLD<br/>+ Lot + Server-Side SL/TP"]
    DEC -->|"JSON Response"| MT5
    PY --> LOG["Trade & Prediction Log<br/>(+ Opsional Alert Telegram)"]
```

- **Python AI Service:** Memuat artefak model pemenang Tahap 1, menghitung fitur identik, memeriksa *Deterministic Risk Gate* (+15% cap, -5% loss limit, filter berita/rollover/spread), dan mencatat setiap prediksi beserta fitur dan harga eksekusi.
- **Thin EA MQL5 (`FinexBridgeEA.mq5`):** Berjalan di grafik XAU/USD Finex MT5 Demo; hanya memicu permintaan setiap *candle* baru resmi tutup (`OnBar`), mengirim *snapshot* OHLCV + info akun, lalu mengeksekusi order dengan *Magic Number* khusus dan *Stop-Loss/Take-Profit* di sisi server.
- **Topologi Dual-Balance di Demo *(Keputusan Kami)*:** Cukup menjalankan **satu** terminal Finex MT5 Demo (single-tenant) dengan saldo benchmark sehat (mis. \$1.000) agar EA berjalan lancar, sementara skenario modal **\$12** dijalankan sebagai *shadow ledger* paralel di Python (menerima sinyal dan biaya *spread* aktual yang sama) sehingga tidak perlu membuka dua terminal MT5 sekaligus di macOS.
- **Evaluasi Demo (Forward Testing):** Dijalankan minimal **2–4 minggu** (atau 30–50 transaksi) di Akun Demo Finex dengan rekonsiliasi mingguan antara hasil Demo MT5 vs ekspektasi *backtest*.

---

## 6. Bagian yang Diserahkan ke Builder (*Left to the Builder*)

Untuk menjaga desain tetap fokus pada keputusan arsitektur dan aturan bisnis, detail teknis implementasi berikut diserahkan kepada *builder* saat menyusun rencana kerja:
- Pemilihan versi Python untuk virtual environment (mis. Python 3.12/3.13 jika wheel `lightgbm`/`xgboost` belum tersedia untuk Python 3.15) serta struktur direktori repositori (`src/`, `data/`, `experiments/`, `mt5_ea/`).
- Format penyimpanan data historis lokal (Parquet/CSV) dan format pelaporan *scorecard* perbandingan algoritma (Markdown/JSON).
- Skema persis payload JSON untuk komunikasi HTTP antara `FinexBridgeEA.mq5` dan Python AI Service.
