# Panduan Riset & Setup AI Trading: Arsitektur, Cara Kerja, dan Implementasi Praktis

Dokumen ini merangkum hasil riset mendalam mengenai **AI Trading** modern beserta panduan setup teknis yang diverifikasi langsung dari dokumentasi resmi pustaka *open-source* populer (**Freqtrade/FreqAI**, **FinRL**, dan **CCXT**) menggunakan **Context7 MCP**.

> [!IMPORTANT]
> **Prinsip Utama AI Trading di Dunia Nyata:** AI bukanlah "mesin pencetak uang otomatis" yang bebas risiko. Di industri kuantitatif (*quant*), AI berfungsi sebagai **mesin pencari probabilitas (*alpha/signal generator*)** dan **pengatur alokasi adaptif**, sementara kelangsungan hidup modal tetap dikendalikan secara kaku oleh **aturan manajemen risiko deterministik (*hard-coded risk gates*)**.

---

## 1. Evolusi: Apa Bedanya Algo Trading Biasa dengan AI Trading?

Banyak sistem di pasaran melabeli dirinya "AI Trading", padahal hanya menggunakan skrip `IF-ELSE` statis. Secara teknis, sistem trading otomatis terbagi menjadi empat generasi:

| Generasi | Pendekatan | Cara Kerja Utama | Kelebihan | Kelemahan Utama |
| :--- | :--- | :--- | :--- | :--- |
| **1. Rule-Based Algo** | Aturan Statis | `Jika RSI < 30 dan harga > EMA 200 -> Beli` | Cepat, transparan, mudah diuji | Gagal total saat rezim pasar berubah (*sideways* ke *trending* atau sebaliknya) |
| **2. Adaptive Tabular ML** | *Supervised Learning* (LightGBM, XGBoost, CatBoost, MLP) | Melatih ulang model secara berkala (*rolling window*) untuk memprediksi arah/return $N$ candle ke depan | Sangat efektif pada data tabular pasar; adaptif terhadap pergeseran volatilitas | Rentan *overfitting* jika fitur terlalu banyak atau validasi bocor |
| **3. Deep Reinforcement Learning (DRL)** | Agen RL (PPO, SAC, DDPG) | Agen belajar langsung menentukan aksi (*beli/jual/tahan & ukuran posisi*) demi memaksimalkan *reward* (mis. *Sharpe Ratio*) | Mengoptimalkan eksekusi & alokasi portofolio secara langsung, termasuk memperhitungkan biaya transaksi | Butuh data besar, sensitif terhadap desain fungsi *reward*, sulit di-*debug* |
| **4. Agentic LLM + Quant Hybrid** | Multi-Agen LLM + ML/DRL | Agen LLM menganalisis berita, makro, laporan keuangan, & berdebat (*Bull vs Bear*), sementara model ML/DRL & aturan risiko mengeksekusi angka | Mampu memproses data tak terstruktur (berita *real-time*, sentimen, regulasi) | Latensi tinggi (tidak cocok untuk HFT/scalping milidetik) & biaya token API |

---

## 2. Bagaimana Cara AI Trading Bekerja? (Arsitektur End-to-End)

Sistem AI trading modern bekerja sebagai **siklus tertutup (*closed-loop pipeline*)** yang memisahkan lapisan **prediksi/penalaran AI** dari lapisan **keamanan eksekusi**.

```mermaid
flowchart TD
    subgraph L1["1. Perception & Data Ingestion Layer"]
        D1["Data Pasar Numerik (OHLCV, Tick, Order Book L2)"]
        D2["Data Kualitatif (Berita, Makro, Laporan Keuangan)"]
        D3["Data Alternatif (On-Chain, Funding Rate, Sentimen)"]
    end

    subgraph L2["2. Feature Engineering & Memory Layer"]
        F1["Rolling Normalization & Indikator Multi-Timeframe"]
        F2["Vector DB / RAG & State Window"]
    end

    subgraph L3["3. AI Decision & Signal Engine"]
        M1["Adaptive ML (LightGBM / CatBoost / PyTorch)"]
        M2["Deep RL Policy (PPO / SAC)"]
        M3["Multi-Agent LLM Committee (Analis + Debat Risiko)"]
    end

    subgraph L4["4. Deterministic Risk & Safety Gate"]
        R1["Position Sizing (Fixed Fractional / ATR Volatility)"]
        R2["Validasi Spread, Likuiditas & Max Exposure"]
        R3["Circuit Breaker / Kill Switch (Max Daily Drawdown)"]
    end

    subgraph L5["5. Execution & Feedback Loop"]
        E1["Broker / Exchange API (CCXT, Alpaca, IBKR)"]
        E2["Monitoring, Logging & Rolling Retraining"]
    end

    D1 --> F1
    D2 --> F2
    D3 --> F1
    F1 --> M1
    F1 --> M2
    F2 --> M3
    M1 --> R1
    M2 --> R1
    M3 --> R1
    R1 --> R2 --> R3 --> E1 --> E2
    E2 -. "Update State & Jadwal Retrain" .-> F1
```

### Bedah Detail Tiap Lapisan

#### A. Perception Layer (Pengumpulan & Sinkronisasi Data)
AI hanya sebaik kualitas data yang masuk (*garbage in, garbage out*).
- **Data Numerik:** Harga historis & *real-time* (`Open, High, Low, Close, Volume`), kedalaman *Order Book* (*bid-ask imbalance*), *open interest*, dan *funding rate* (di pasar derivatif kripto).
- **Data Teks & Konteks:** Pengumuman suku bunga bank sentral, rilis laporan keuangan emiten, atau berita mendadak yang diolah menjadi skor sentimen maupun *embedding* vektor.
- **Sinkronisasi Waktu (*Point-in-Time*):** Semua data wajib diberi stempel waktu (*timestamp* UTC) saat data tersebut **benar-benar tersedia bagi publik**, bukan waktu periodenya, agar AI tidak "mengintip masa depan".

#### B. Feature Engineering (Mengubah Data Mentah Menjadi Sinyal Statistik)
Harga mentah (misalnya BTC di \$60,000 vs \$95,000) bersifat **non-stasioner**, sehingga model AI akan bingung jika dilatih pada nominal harga absolut. Oleh karena itu, data diubah menjadi fitur stasioner:
- **Log Returns & Persentase Perubahan:** Perubahan relatif antar periode.
- **Ekspansi Multi-Timeframe & Korelasi Aset:** Misalnya menggabungkan momentum RSI, ADX, dan volatilitas ATR pada timeframe `5m`, `15m`, dan `4h`, ditambah pergerakan aset acuan (seperti BTC atau indeks S&P 500).
- **Deteksi Outlier & Regime:** Menggunakan teknik seperti *Dissimilarity Index* atau SVM/Inliers metric untuk menolak prediksi ketika kondisi pasar saat ini terlalu asing dibanding data latihan.

#### C. Mesin Keputusan AI (*The Brain*)
1. **Pendekatan Supervised / Adaptive ML (Contoh: FreqAI):**
   Model dilatih memetakan matriks fitur $X_t$ ke target $y_{t+k}$ (misalnya perubahan harga 24 candle ke depan atau probabilitas *breakout*). Keunggulan utamanya adalah **Continual / Rolling Retraining**: setiap beberapa jam atau hari, model lama dibuang dan dilatih ulang memakai data terbaru (mis. 30 hari terakhir) agar selalu selaras dengan rezim pasar terkini.
2. **Pendekatan Deep Reinforcement Learning (Contoh: FinRL):**
   Pasar dimodelkan sebagai lingkungan interaktif (*Markov Decision Process*):
   - **State ($s_t$):** Saldo kas, jumlah aset yang dipegang, harga saat ini, indikator teknikal, dan indeks turbulensi pasar.
   - **Action ($a_t$):** Vektor keputusan kontinu (berapa banyak unit dibeli/dijual/ditahan).
   - **Reward ($r_t$):** Perubahan nilai portofolio bersih dikurangi biaya transaksi dan penalti risiko/volatilitas:
     $$R_t = (V_{t+1} - V_t) - C_{\text{transaksi}} - \lambda \cdot \text{DrawdownPenalty}_t$$
3. **Pendekatan Multi-Agent LLM (Contoh: TradingAgents):**
   Memecah peran ke beberapa agen LLM menggunakan *graph workflow* (seperti LangGraph): Agen Fundamental, Agen Sentimen Berita, dan Agen Teknikal menyusun laporan, lalu Agen *Bull* dan Agen *Bear* berdebat sebelum Agen *Risk Manager* menyetujui atau menolak proposal transaksi.

#### D. Deterministic Risk Gate (Lapisan Pengaman Wajib)
Output AI **tidak boleh** langsung menembak API bursa tanpa melewati kode deterministik biasa:
- Jika AI menyarankan *Buy*, *Risk Gate* menghitung ukuran posisi maksimal (misalnya risiko per transaksi dibatasi maksimal `1%` dari total ekuitas).
- Jika *spread* bid-ask sedang melebar ekstrem atau kuota kerugian harian (*daily max drawdown*, misal `3%`) sudah tersentuh, **Kill Switch** otomatis memblokir order tersebut.

---

## 3. Memilih Ekosistem & Framework Open-Source Terbaik

Sebelum melakukan setup, pilih jalur teknologi sesuai target pasar, bahasa pemrograman, dan gaya strategi Anda:

| Framework | Bahasa | Target Pasar Terbaik | Pendekatan AI | Tingkat Kesulitan | Kapan Harus Dipilih? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Freqtrade + FreqAI** | Python | Crypto (Spot & Futures via puluhan bursa) | Rolling Supervised ML (LightGBM, XGBoost, CatBoost, PyTorch) & RL (PPO) | Menengah | **Pilihan terbaik & paling siap pakai** untuk mulai AI trading kripto lengkap dengan backtest, dry-run, WebUI, & Telegram |
| **FinRL** | Python | Saham (US/Global), Portofolio Multi-Aset, Crypto | Deep Reinforcement Learning (Stable-Baselines3, ElegantRL, Ray RLlib) | Menengah–Tinggi | Riset alokasi portofolio saham otomatis dan eksperimen algoritma DRL (PPO, SAC, A2C, DDPG) |
| **NautilusTrader** | **Rust (Core)** + Python | Crypto, Forex, Saham, Futures (Institusional) | Event-Driven Engine deterministik (mudah dihubungkan ke model ONNX/PyTorch/Rust) | Tinggi | Ketika Anda menginginkan **performa tingkat institusi berbasis Rust**, eksekusi latensi rendah, & kode backtest yang 100% identik dengan kode *live* |
| **TradingAgents** | Python (LangGraph) | Saham & Crypto (*Swing / Position Trading*) | Multi-Agent LLM Reasoning & Debate | Menengah | Ketika strategi Anda berbasis analisis fundamental, berita, makro, dan penalaran layaknya tim analis riset |
| **Custom Stack (CCXT + LightGBM/PyTorch)** | Python / TS / Go | Crypto (100+ Bursa) | Bebas / Kustom Penuh | Menengah | Ketika Anda ingin kontrol 100% atas arsitektur bot sendiri yang ringan tanpa terikat konvensi framework besar |

---

## 4. Panduan Setup AI Trading Step-by-Step

### Tahapan Standar Menuju Live (Jangan Melompati Urutan Ini!)

```mermaid
flowchart LR
    S1["Tahap 1: Data & Feature Pipeline"] --> S2["Tahap 2: Walk-Forward Backtest"]
    S2 --> S3["Tahap 3: Paper Trading / Testnet (Min. 2-4 Minggu)"]
    S3 --> S4["Tahap 4: Live Micro-Capital + Hard Kill Switch"]
```

Berikut adalah panduan setup teknis dari **4 jalur implementasi utama** (dengan konfigurasi & potongan kode yang diverifikasi dari dokumentasi resmi melalui Context7 MCP):

````carousel
### Jalur 1: Setup Freqtrade + FreqAI (Rekomendasi Utama untuk Crypto)

**1. Pull Docker Image Khusus FreqAI (Sudah termasuk LightGBM, CatBoost, PyTorch, & Stable-Baselines3):**
```bash
mkdir ft_userdata && cd ft_userdata
docker pull freqtradeorg/freqtrade:stable_freqai

# Buat struktur direktori user_data
docker run --rm -v "$(pwd)/user_data:/freqtrade/user_data" \
  freqtradeorg/freqtrade:stable_freqai create-userdir --userdir user_data
```

**2. Konfigurasi `user_data/config.json` (Mode Dry-Run Aman + Blok FreqAI):**
Berdasarkan dokumentasi resmi Freqtrade (`/websites/freqtrade_io_en_stable`), aktifkan blok `freqai` dengan `train_period_days` (jendela belajar historis) dan `backtest_period_days` (periode jalan sebelum model melatih ulang dirinya sendiri):
```json
{
  "max_open_trades": 3,
  "stake_currency": "USDT",
  "dry_run": true,
  "dry_run_wallet": 1000,
  "trading_mode": "futures",
  "margin_mode": "isolated",
  "exchange": {
    "name": "binance",
    "pair_whitelist": ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
  },
  "freqai": {
    "enabled": true,
    "purge_old_models": 2,
    "train_period_days": 30,
    "backtest_period_days": 7,
    "identifier": "freqai-lgbm-v1",
    "feature_parameters": {
      "include_timeframes": ["5m", "15m", "4h"],
      "include_corr_pairlist": ["BTC/USDT:USDT", "ETH/USDT:USDT"],
      "label_period_candles": 24,
      "include_shifted_candles": 2,
      "indicator_periods_candles": [10, 20]
    },
    "data_split_parameters": {
      "test_size": 0.25,
      "shuffle": false
    },
    "model_training_parameters": {
      "n_estimators": 800,
      "learning_rate": 0.02
    }
  }
}
```

**3. Struktur Strategi FreqAI (`feature_engineering_*` & `set_freqai_targets`):**
Di FreqAI, semua kolom fitur wajib diawali `%` dan kolom target prediksi diawali `&`:
```python
def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
    # Memicu pipeline pelatihan/inferensi adaptif FreqAI
    dataframe = self.freqai.start(dataframe, metadata, self)
    return dataframe

def feature_engineering_expand_all(self, dataframe: DataFrame, period: int, **kwargs) -> DataFrame:
    # Otomatis diekspansi lintas timeframe, periode, shifted candles, & correlated pairs
    dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
    dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)
    dataframe["%-ema-period"] = ta.EMA(dataframe, timeperiod=period)
    return dataframe

def set_freqai_targets(self, dataframe: DataFrame, **kwargs) -> DataFrame:
    # Target prediksi: rata-rata perubahan harga N candle ke depan
    label_period = self.freqai_info["feature_parameters"]["label_period_candles"]
    dataframe["&-s_close"] = (
        dataframe["close"].shift(-label_period).rolling(label_period).mean()
        / dataframe["close"] - 1
    )
    return dataframe
```

**4. Unduh Data Historis, Jalankan Walk-Forward Backtest, lalu Dry-Run:**
```bash
# Unduh data 60 hari untuk seluruh timeframe yang dipakai FreqAI
docker run --rm -v "$(pwd)/user_data:/freqtrade/user_data" \
  freqtradeorg/freqtrade:stable_freqai download-data \
  --config /freqtrade/user_data/config.json --days 60 -t 5m 15m 4h

# Jalankan backtesting adaptif dengan model LightGBMRegressor
docker run --rm -v "$(pwd)/user_data:/freqtrade/user_data" \
  freqtradeorg/freqtrade:stable_freqai backtesting \
  --config /freqtrade/user_data/config.json \
  --strategy FreqaiExampleStrategy \
  --freqaimodel LightGBMRegressor \
  --timerange 20261015-20261201
```
<!-- slide -->
### Jalur 2: Setup FinRL (Deep Reinforcement Learning untuk Saham & Portofolio)

**1. Buat Environment Python Terisolasi & Instal FinRL:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install git+https://github.com/AI4Finance-Foundation/FinRL.git
pip install stable-baselines3 yfinance
```

**2. Unduh Data & Inisialisasi `StockTradingEnv` + Pelatihan Agen PPO:**
Berdasarkan dokumentasi FinRL (`/ai4finance-foundation/finrl`), masukkan biaya beli/jual (`buy_cost_pct` / `sell_cost_pct`) ke dalam *environment* agar agen RL tidak melakukan *overtrading*:
```python
from finrl.meta.preprocessor.yahoodownloader import YahooDownloader
from finrl.meta.preprocessor.preprocessors import FeatureEngineer, data_split
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from finrl.agents.stablebaselines3.models import DRLAgent
from finrl.config import INDICATORS
from finrl.config_tickers import DOW_30_TICKER

# 1. Ambil data saham historis
df = YahooDownloader(
    start_date="2018-01-01",
    end_date="2026-01-01",
    ticker_list=DOW_30_TICKER,
).fetch_data()

# 2. Tambahkan indikator teknikal & indeks turbulensi (pendeteksi crash pasar)
fe = FeatureEngineer(
    use_technical_indicator=True,
    tech_indicator_list=INDICATORS,
    use_turbulence=True,
)
processed = fe.preprocess_data(df)
train = data_split(processed, "2018-01-01", "2024-06-01")
trade = data_split(processed, "2024-06-01", "2026-01-01")

# 3. Bangun Gym Environment dengan biaya transaksi realistis (0.1%)
stock_dim = len(train.tic.unique())
state_space = 1 + 2 * stock_dim + len(INDICATORS) * stock_dim

env_kwargs = {
    "hmax": 100,
    "initial_amount": 100_000,
    "num_stock_shares": [0] * stock_dim,
    "buy_cost_pct": [0.001] * stock_dim,
    "sell_cost_pct": [0.001] * stock_dim,
    "state_space": state_space,
    "stock_dim": stock_dim,
    "tech_indicator_list": INDICATORS,
    "action_space": stock_dim,
    "reward_scaling": 1e-4,
}

env_train, _ = StockTradingEnv(df=train, **env_kwargs).get_sb_env()

# 4. Latih Agen PPO (Proximal Policy Optimization)
agent = DRLAgent(env=env_train)
ppo_params = {
    "n_steps": 2048,
    "ent_coef": 0.01,
    "learning_rate": 0.00025,
    "batch_size": 128,
}
model_ppo = agent.get_model("ppo", model_kwargs=ppo_params)
trained_ppo = agent.train_model(
    model=model_ppo,
    tb_log_name="ppo_dow30",
    total_timesteps=200_000,
)
```
<!-- slide -->
### Jalur 3: Membangun Custom AI Bot Ringan dengan CCXT (Testnet Mode)

Jika Anda ingin merancang arsitektur sendiri dari nol, gunakan **CCXT** (`/websites/ccxt`) dalam **Sandbox/Testnet Mode** agar terhubung ke bursa asli menggunakan uang virtual.

**1. Instalasi:**
```bash
pip install ccxt lightgbm pandas numpy
```

**2. Kerangka Eksekusi Async dengan `set_sandbox_mode(True)` & Deterministic Risk Gate:**
> Catatan dokumentasi CCXT: Panggil `exchange.set_sandbox_mode(True)` **tepat setelah** inisialisasi objek bursa dan sebelum `load_markets()`, serta gunakan API key khusus Testnet (bukan API key akun produksi).

```python
import asyncio
import os
import ccxt.async_support as ccxt

MAX_RISK_PER_TRADE = 0.01  # Maksimal risiko 1% ekuitas per transaksi
STOP_LOSS_PCT = 0.02       # Hard stop-loss 2%

def calculate_safe_size(equity_usdt: float, entry_price: float, stop_pct: float) -> float:
    risk_budget = equity_usdt * MAX_RISK_PER_TRADE
    loss_per_unit = entry_price * stop_pct
    return round(risk_budget / loss_per_unit, 4)

async def run_trading_cycle(ai_signal_prob: float):
    exchange = ccxt.binance({
        "apiKey": os.environ["BINANCE_TESTNET_KEY"],
        "secret": os.environ["BINANCE_TESTNET_SECRET"],
        "enableRateLimit": True,
    })
    # Wajib dipanggil sebelum request jaringan apa pun
    exchange.set_sandbox_mode(True)

    try:
        await exchange.load_markets()
        symbol = "ETH/USDT"

        # 1. Ambil data candle OHLCV terbaru untuk fitur model AI
        ohlcv = await exchange.fetch_ohlcv(symbol, timeframe="15m", limit=200)
        last_close = ohlcv[-1][4]

        # 2. Deterministic Risk Gate memeriksa sinyal AI & ukuran posisi
        if ai_signal_prob >= 0.65:
            balance = await exchange.fetch_balance()
            free_usdt = float(balance["USDT"]["free"])
            amount = calculate_safe_size(free_usdt, last_close, STOP_LOSS_PCT)

            if amount * last_close > 15.0:  # Validasi minimum notional bursa
                order = await exchange.create_order(
                    symbol=symbol,
                    type="limit",
                    side="buy",
                    amount=amount,
                    price=last_close,
                )
                print("Testnet order placed:", order["id"])
    finally:
        await exchange.close()

# asyncio.run(run_trading_cycle(ai_signal_prob=0.72))
```
<!-- slide -->
### Jalur 4: Setup High-Performance Rust + Python dengan NautilusTrader

Bagi developer yang bekerja dengan **Rust**, **NautilusTrader** menawarkan *core engine* yang ditulis dalam Rust untuk kecepatan eksekusi mikrodetik dan keamanan memori, sambil tetap bisa memanggil model AI (mis. via **ONNX Runtime** atau Python binding).

**1. Instalasi:**
```bash
pip install nautilus_trader onnxruntime
```

**2. Pola Integrasi Model AI (ONNX) yang Konsisten Antara Backtest & Live:**
Keunggulan arsitektur *event-driven* seperti NautilusTrader adalah **nol perbedaan kode (*zero parity gap*)** antara simulasi backtest dan trading *live*:
1. Latih model ML/DL Anda di Python (PyTorch / LightGBM), lalu ekspor ke format `.onnx`.
2. Di dalam kelas `Strategy` NautilusTrader (atau *actor* Rust), muat model `.onnx` saat `on_start()`.
3. Setiap kali *event* `on_bar(bar)` masuk, hitung fitur *rolling* secara inkremental (tanpa melihat bar masa depan), jalankan inferensi ONNX dalam hitungan sub-milidetik, lalu kirim order lewat `OrderFactory` lengkap dengan *bracket order* (`Stop-Loss` + `Take-Profit`).
````

---

## 5. Validasi Ilmiah & Pencegahan 4 Jebakan Mematikan AI Trading

Sekitar 90%+ prototipe AI trading terlihat menghasilkan keuntungan ribuan persen saat *backtest*, tetapi langsung merugi saat dijalankan *live*. Penyebab hampir selalu berasal dari empat kesalahan rekayasa berikut:

> [!WARNING]
> **Jangan pernah menggunakan `train_test_split(shuffle=True)` atau *random K-Fold Cross-Validation* pada data time-series keuangan!** Mengacak urutan waktu membuat model melihat pola dari masa depan untuk menebak masa lalu (*data leakage*).

### 1. Gunakan Walk-Forward Validation (Standar Emas Quant)
Alih-alih melatih model sekali untuk 5 tahun, simulasikan persis bagaimana bot akan hidup di dunia nyata menggunakan jendela bergeser (*rolling window*):

```mermaid
flowchart LR
    subgraph W1["Siklus 1"]
        T1["Train: Bulan 1-3"] --> O1["Uji Out-of-Sample: Bulan 4"]
    end
    subgraph W2["Siklus 2"]
        T2["Train: Bulan 2-4"] --> O2["Uji Out-of-Sample: Bulan 5"]
    end
    subgraph W3["Siklus 3"]
        T3["Train: Bulan 3-5"] --> O3["Uji Out-of-Sample: Bulan 6"]
    end
    W1 --> W2 --> W3
```
Gabungkan hanya hasil dari blok **Uji Out-of-Sample** (Bulan 4 + Bulan 5 + Bulan 6 + ...) untuk menilai performa strategi yang sesungguhnya.

### 2. Empat Jebakan Teknis yang Wajib Diaudit
1. **Lookahead Bias:** Menggunakan harga `Close` candle jam `14:00` sebelum jam `14:00` benar-benar berakhir, atau memakai indikator dari timeframe lebih besar (`4h`) yang belum selesai terbentuk saat mengambil keputusan di timeframe `5m`.
2. **Global Normalization Leakage:** Menghitung `StandardScaler` (`mean` dan `std`) pada keseluruhan dataset sebelum membagi `train` dan `test`. Normalisasi wajib di-*fit* **hanya** pada jendela *training* berjalan.
3. **Mengabaikan Biaya Transaksi, Funding Rate, & Slippage:** Jika model AI memprediksi profit rata-rata `0.12%` per transaksi, sementara biaya *taker fee* bursa adalah `0.05% x 2 = 0.10%` ditambah *slippage* `0.04%`, maka ekspektasi bersihnya adalah **rugi `-0.02%` per transaksi**.
4. **Survivorship Bias (Khusus Saham & Altcoin):** Melatih AI hanya pada daftar 30 saham/koin yang *masih hidup dan besar hari ini*, tanpa menyertakan saham yang bangkrut atau koin yang terkena *delisting* tiga tahun lalu.

---

## 6. Checklist Infrastruktur, Keamanan, & Manajemen Risiko Produksi

Sebelum menyalakan AI trading dengan modal nyata (*live deployment*), pastikan daftar periksa ini terpenuhi 100%:

> [!CAUTION]
> **Keamanan Kredensial API Bursa:** Saat membuat API Key di bursa/broker mana pun, **MATIKAN izin Withdrawal (Penarikan Dana)** dan aktifkan **IP Whitelisting** hanya ke alamat IP statis server/VPS Anda. Simpan kredensial di variabel environment atau *secret manager*, jangan pernah di-*commit* ke Git.

- [ ] **Position Sizing Matematis:** Batasi risiko per transaksi maksimal `0.5% – 1.0%` dari total ekuitas akun:
  $$\text{Ukuran Posisi (Unit)} = \frac{\text{Total Ekuitas} \times \text{Persentase Risiko Maksimal}}{|\text{Harga Entry} - \text{Harga Stop Loss}|}$$
- [ ] **Server-Side Stop-Loss:** Pasang order *Stop-Loss* langsung di buku order bursa (*exchange-side stop order*), jangan hanya disimpan di memori lokal bot (antisipasi jika VPS mati lampu atau koneksi terputus).
- [ ] **Independent Kill Switch (Circuit Breaker):** Buat pengecekan independen yang langsung menghentikan pembukaan posisi baru dan mengirim peringatan (Telegram/Webhook) apabila:
  - Kerugian harian (*daily drawdown*) melewati batas (misalnya `-3%`).
  - Kerugian kumulatif (*max drawdown*) melewati batas (misalnya `-10%`).
  - Terjadi error API beruntun atau keterlambatan data (*stale market feed*) lebih dari beberapa detik.
- [ ] **Infrastruktur & Observabilitas:**
  - Jalankan di VPS Linux yang stabil dan dekat secara geografis dengan server bursa (misalnya Tokyo/Singapura untuk bursa kripto utama, atau US-East untuk broker saham AS) menggunakan Docker + `restart: unless-stopped` (kecuali saat *Kill Switch* aktif).
  - Simpan log setiap prediksi AI (fitur input, skor probabilitas model, harga sinyal vs harga tereksekusi) agar Anda bisa mendeteksi *model drift* dan menghitung *slippage* aktual.
