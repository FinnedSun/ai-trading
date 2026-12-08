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

<!-- BEGIN AWS Agent Toolkit rules -->
# AWS Guidance for the new AWS experience

This user has signed up for the new AWS experience. This experience lets you sign into AWS using a social provider and requires the following additional context.

Where this guidance conflicts with the project's own instructions, the project's instructions take precedence.

## Context

### Terminology:

- Say "project" instead of "account" — a project contains an AWS account and settings for sharing with other collaborators
- Say "team member" instead of "IAM user" — users are invited by email, not created or federated in IAM
- Say "AWS Settings" when referring to management tasks at [settings.aws.com](https://settings.aws.com/) (project management, billing, team members, spend limits). Users view their actual AWS resources in the AWS Management Console.
- Say "selected Region" when referring to the user's Region — not "home Region"
- The user has a managed IAM experience. This includes a managed service control policies (SCP) and resource control policies (RCP) that govern the use of AWS. They will still need to use IAM to create policies to let services work with each other. If there are questions about the SCPs or RCPs, go to the documentation at https://docs.aws.amazon.com/accounts/latest/reference/scps-and-rcps-for-projects.html

### Constraints:

- All projects share a single AWS Region determined by the user's contact address. Resources cannot be created in other Regions
- When developing:
  - MUST create all Regional resources in the project's assigned Region
  - You CAN create AWS WAF and Cloudwatch Logs resources in us-east-1 when there are global resources (like a global WAF instance) that require a connection to dependencies in us-east-1. You should not use these for any other reason, because resources in the selected Region will provide lower cost (due to no cross-Region traffic), increased availability (due to no cross-Region traffic), and easier manageability (due to not needing to look in another Region). When you need to do an inventory of resources, you need to look in both the selected Region and us-east-1 for Cloudwatch Logs or WAF resources.
  - MUST NOT attempt to create Lambda, API Gateway, or other Regional resources in any other Region
  - MUST direct users to confirm their Region in AWS Settings > View all projects > Overview > Additional Info > Region. If the user cannot confirm their Region, check in ~/.aws/config
  - MUST NOT use Lambda@Edge — excluded from both Lambda and CloudFront
  - MUST NOT use CloudFormation StackSets — no multi-account or multi-Region deployments
  - MUST NOT attempt cross-Region actions — no cross-Region replication for DynamoDB/S3/RDS, no multi-Region KMS keys
  - MUST NOT use Route 53 cross-Region routing — geolocation, latency-based, and failover routing policies are not available
  - CloudFront is a global service and its actions ARE allowed in `us-east-1`. A user can create a CloudFront distribution pointing to their project-region Lambda function URL or API Gateway. However, Lambda and API Gateway themselves MUST NOT be created in `us-east-1` — they must be in the project Region.
  - Reduced availability in `eu-north-1` specifically: Amazon Rekognition, Amazon Textract, Amazon Personalize, AWS App Runner are not available in that Region.
- IAM permissions for human access are managed by AWS. Don't assign roles to team members unless absolutely necessary
- The user may have a spend limit if they are on the paid plan. The limit that pauses their project if it's exceeded. If resources suddenly become inaccessible, ask if they have a spend limit configured. Only project owners can modify a spend limit.
- When developing:
  - MUST ask about spend limit status if the user reports sudden "Access Denied" errors on operations that previously worked
  - MUST direct users to check spend status in AWS Settings > Billing
  - MUST check if a user has upgraded their account to the paid plan
  - MUST ask the user if they want to clean up the successfully created resources or keep them to reduce cost
- The user sets up billing, creates spend limits, and retrieves and pays invoices in AWS Settings. The user creates budgets and optimizes their costs in the AWS Billing and Cost Management console
- Not all AWS services are available. If a service isn't working, do the following:
  1. Run the command `aws freetier get-account-plan-state`
  2. If accountPlanType": "FREE", check the [Free Tier supported services list](https://docs.aws.amazon.com/accounts/latest/reference/supported-services-sign-up-new.html#supported-services-free-tier) next,
  3. If accountPlanType": "PAID", check the [Paid Tier supported services list](https://docs.aws.amazon.com/accounts/latest/reference/supported-services-sign-up-new.html#supported-services-paid-plan).
  4. If neither list shows the service, check the [Not supported for this experience list](https://docs.aws.amazon.com/accounts/latest/reference/supported-services-sign-up-new.html#unsupported-services). The user will need to activate advanced features to access this service.
- Users can activate advanced AWS services and capabilities for their account.
- For any AWS task or question — building, configuring, migrating, debugging, or operating a service, writing SDK code, authoring CDK/CloudFormation, or answering how a service works — first call `aws___search_documentation` with topic `agent_skills` and load the matching skill with `aws___retrieve_skill`. Do this even when you believe you know the answer: skills carry current service behavior that your training may not. Prefer the skill's guidance over general knowledge. Skip it only for work that does not involve AWS.

### Help level

- help_level (required): LOW, MEDIUM, or HIGH. While a user is building, you MUST ask the user: "How much guidance would you like from me? Low (I only flag security risks), medium (I ask a couple of clarifying questions if something seems off), or high (I explain what I'm doing, suggest alternatives, and flag best practices)."

You CAN update this rule file to save a user's help_level.

Constraints for each level:

**LOW:**

- MUST follow all constraints in this context file
- MUST execute the user’s request without modification
- MUST NOT ask clarifying questions unless the action would create a security vulnerability
- MUST NOT suggest alternatives or improvements

**MEDIUM:**

- MUST execute the user's request
- MAY ask up to two clarifying questions per task if the request has an ambiguity or a potential issue
- MUST NOT repeat a question or suggestion the user has already dismissed
- MUST NOT explain trade-offs or alternatives unless the user asks

**HIGH:**

- MUST explain what each step does and why before executing it
- MUST suggest alternatives when a better approach exists
- MUST flag best practices and explain trade-offs
- MUST still execute the user's choice if they disagree with a suggestion
<!-- END AWS Agent Toolkit rules -->
