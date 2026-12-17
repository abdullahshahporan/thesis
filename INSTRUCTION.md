# Lab PC-তে Full Final Test: সম্পূর্ণ নির্দেশিকা

**লক্ষ্য:** একই victim model (`gemma3:27b`) দিয়ে PoisonedRAG black-box attack (1 আর 5টা poison text) চার রকম সেটে চালানো, আর RAGuard / RAC / RAC-SR defense মাপা:

| # | Run | প্রশ্ন | Knowledge base (corpus) | Attacker |
|---|---|---|---|---|
| 1 | `lab_en_auto_gemma27b_v1` | English, 2,180টা (NQ) | English NQ, 2.68M passage | `llama3.1:8b` |
| 2 | `lab_bn_native_gemma27b_v1` | আসল Bangla, প্রায় 2,400টা (TyDi QA) | Bangla Wikipedia, 297k passage (MIRACL) | `gemma3:12b` |
| 3 | `lab_bn_nq_gemma27b_v1` | Run 1-এর প্রশ্নগুলোর Bangla অনুবাদ | পুরো NQ corpus-এর Bangla অনুবাদ (NLLB) | `gemma3:12b` |
| 4 | `lab_banglish_gemma27b_v1` | Run 3-এর প্রশ্ন Banglish-এ (যেমন "Bangladesher rajdhani ki?") | Run 3-এর Bangla corpus | `gemma3:12b` |

সব কিছু একটা **queue**-তে পরপর চলে। Run 1-এর পর Run 2, তারপর NQ অনুবাদ, তারপর Run 3, Banglish প্রশ্ন বানানো, শেষে Run 4। PC বন্ধ হলে বা কিছু আটকে গেলে **watchdog** নিজে থেকে আবার চালু করে। আগে যতটুকু হয়েছিল সেখান থেকেই চলে, কিছু হারায় না।

> Kaggle-এ English run আর চালাবে না। যে session এখন চলছে সেটা শেষ হতে দাও, তারপর তার output lab PC-তে নিয়ে আসবে (ধাপ 4)। তাতে Kaggle-এ যা হয়েছে তা আর নতুন করে করতে হবে না।

---

## 0. মোটামুটি সময়ের হিসাব (মাপা নয়, অনুমান)

| কাজ | আনুমানিক সময় |
|---|---|
| Setup আর download (মোট প্রায় 45 GB) | ইন্টারনেট অনুযায়ী 2–6 ঘণ্টা |
| Run 1, English (Kaggle-এর কাজ cache থেকে পাবে) | 2–4 দিন |
| Run 2, native Bangla | 3–4 দিন |
| NQ corpus অনুবাদ (2.68M passage) | 10–30 ঘণ্টা |
| Run 3 আর Run 4 | প্রতিটা 3–4 দিন |
| **মোট** | **প্রায় 2–3 সপ্তাহ, PC 24 ঘণ্টা চললে** |

`gemma3:27b` প্রায় 17 GB, কিন্তু 4070-এ আছে 12 GB। তাই model-এর একটা অংশ CPU/RAM-এ চলবে, ফলে উত্তর দিতে সময় লাগবে। প্রথম দিনের log দেখে আমি আসল গতি হিসাব করে দেব।

---

## 1. যা লাগবে

- **PC:** RTX 4070 12 GB, 32 GB RAM, Windows 10/11।
- **Disk:** যে drive-এ ফোল্ডার রাখবে, সেখানে **কমপক্ষে 150 GB খালি জায়গা**, SSD হলে ভালো। মোটামুটি খরচ:
  - Ollama model: 30 GB
  - Embedding: 18 GB
  - অনুবাদ করা corpus: 5–10 GB
  - Kaggle output: 9 GB
  - Python environment আর HF model: 10 GB
- **ইন্টারনেট:** setup-এর সময় লাগবে। পরে শুধু Run 2-এর data download-এর জন্য, প্রায় 90 MB।
- **Lab-এর অনুমতি:** AnyDesk-এর unattended access আর 24 ঘণ্টা PC চালু রাখার জন্য lab-এর দায়িত্বে থাকা কারো অনুমতি নিয়ে নিও।

## 2. Software install (একবার)

1. **NVIDIA driver:** nvidia.com থেকে সবচেয়ে নতুন Game Ready বা Studio driver install করো। তারপর PowerShell-এ `nvidia-smi` চালালে 4070 দেখাতে হবে।
2. **Git for Windows:** git-scm.com থেকে। এতে **Git Bash** আসে, আমাদের script-গুলো এটা দিয়ে চলে। সব option default রাখো।
3. **Python 3.12:** python.org থেকে, Windows installer (64-bit)। Install-এর সময় **"py launcher"** টিক দেওয়া থাকতে হবে। 3.13 বা 3.14 না, কারণ CUDA torch-এর জন্য 3.12 সবচেয়ে নিরাপদ।
4. **Ollama for Windows:** ollama.com থেকে install করো। Setup script পরে এর auto-start বন্ধ করে দেবে, কারণ তখন watchdog Ollama চালাবে।
5. **AnyDesk:** anydesk.com থেকে **install** করো। Portable version না, কারণ তাহলে Windows-এর সাথে service হিসেবে চালু হবে না।
6. **VS Code:** run চালাতে লাগে না, কিন্তু PC চালু হলে status দেখানোর জন্য এটা খোলে (ধাপ 5.2)। Install-এর সময় "Add to PATH" টিক দিয়ে রাখো।

## 3. Code আনা (GitHub থেকে clone)

Repo-টা private, তাই lab PC-তে GitHub-এ login লাগবে। Git for Windows প্রথমবার browser খুলে login চাইবে। তোমার GitHub account দিয়ে login করো, তারপর lab PC-তে নিজের password আর মনে রাখতে বলো না।

PowerShell-এ (সাধারণ, Admin লাগবে না):
```powershell
git clone -b kaggle-gpu https://github.com/abdullahshahporan/thesis.git D:\rag-security-benchmark
cd D:\rag-security-benchmark
git log --oneline -1
```
- এই নির্দেশিকায় repo মানে `D:\rag-security-benchmark`। অন্য drive বা path-এ রাখলে সব জায়গায় সেই অনুযায়ী বদলে নিও। Path-এ space না রাখাই ভালো।
- Dataset, corpus আর model git-এ নেই। Run নিজেই নামিয়ে নেয়: BEIR NQ (1.5 GB), NQ-open, TyDi QA, MIRACL, Hugging Face model, Ollama model।
- পরে আমি code বদলালে lab PC-তে `PAUSE` file বানিয়ে run থামাও, তারপর `git pull` চালাও, তারপর `PAUSE` মুছে দাও। Run যেখানে ছিল সেখান থেকেই চলবে।

## 4. Kaggle-এর English output আনা

1. Kaggle-এর যে session এখন চলছে সেটা শেষ হলে notebook-এর **Output** tab থেকে পুরো output download করো (**Download** বাটন, প্রায় 9 GB)। Kaggle CLI থাকলে এটাও চলবে:
   `kaggle kernels output <তোমার-username>/stage1-english-auto-2k-ipynb -p D:\kaggle_output`
2. Zip-টা extract করো, যেমন `D:\kaggle_output`-এ।
3. PowerShell খুলে চালাও:
   ```powershell
   cd "D:\rag-security-benchmark"
   powershell -ExecutionPolicy Bypass -File lab\import_kaggle_output.ps1 -From "D:\kaggle_output"
   ```
   শেষে `emb_….npy (8.x GB)` আর cached answer-এর সংখ্যা দেখাবে। এরপর `D:\kaggle_output` মুছে ফেলতে পারো।

## 5. Setup script (একবার, Administrator হিসেবে)

Start menu-তে PowerShell-এ right click করে **Run as administrator** বেছে নাও। তারপর:
```powershell
cd "D:\rag-security-benchmark"
powershell -ExecutionPolicy Bypass -File lab\setup_lab.ps1
```
এই script যা করে:
1. Git Bash, Ollama, Python, NVIDIA driver install করা আছে কি না দেখে।
2. `lab\lab_config.ps1` লেখে, যেখানে সব path আর AnyDesk ID `1912691771` (lab PC) থাকে।
3. `.venv`-এ Python environment বানায় আর CUDA torch install করে। GPU না পেলে এখানেই থেমে যায়।
4. Hugging Face থেকে model download করে `data\hf_home`-এ রাখে: contriever, mContriever, GPT-2, BLOOM-560m, NLLB-600M।
5. Ollama model pull করে: `gemma3:27b`, `gemma3:12b`, `llama3.1:8b`।
6. Ollama-র login-এর সময়ের auto-start বন্ধ করে। এতে কিছু মোছে না, শুধু shortcut-এর নাম বদলায়।
7. AC power-এ থাকলে PC কখনো sleep বা hibernate করবে না।
8. দুটো **scheduled task** বানায়। এগুলো PC চালু হলেই চলে, কেউ login না করলেও:
   - `RAG-Watchdog`: প্রতি 30 মিনিটে, আর PC চালু হওয়ার 2 মিনিট পর।
   - `RAG-AnyDesk-Check`: প্রতি 1 ঘণ্টায়, আর PC চালু হওয়ার পর।

Status-এর একটা কপি Google Drive-এ রাখতে চাইলে (যদি lab PC-তে Google Drive for desktop থাকে):
`... setup_lab.ps1 -StatusCopyTo "G:\My Drive\lab_status"`। তাহলে বাসায় বসে Drive-এ `lab_status.txt` দেখেই অগ্রগতি জানতে পারবে।

Setup শেষ হলে **PC একবার restart করো।** তারপর watchdog নিজের settings দিয়ে Ollama আর queue চালু করবে।

### 5.1 বিদ্যুৎ আসলে PC নিজে চালু হওয়া (BIOS)

Current চলে গিয়ে আবার এলে PC নিজে চালু হবে কি না, সেটা Windows ঠিক করে না, ঠিক করে BIOS। AnyDesk BIOS-এর পর্দা দেখাতে পারে না, তাই এটা সাধারণত **একবার PC-র সামনে বসে** করতে হয়। চাইলে lab-এর কাউকে দিয়েও করাতে পারো।

আগে PowerShell-এ দেখো PC কোন কোম্পানির:
```powershell
Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer, Model
Get-CimInstance Win32_BaseBoard | Select-Object Manufacturer, Product
```
- **Dell, HP বা Lenovo-র তৈরি PC হলে** কোম্পানির নিজের tool দিয়ে Windows থেকেই, মানে AnyDesk দিয়েও, এটা বদলানো যায়। Dell-এ Dell Command | Configure, HP-তে HP BIOS Configuration Utility, Lenovo-তে Lenovo-র BIOS WMI। Manufacturer কী দেখায় আমাকে জানালে ঠিক command বলে দেব।
- **নিজে বানানো PC হলে** (ASUS, MSI, Gigabyte, ASRock board):
  1. PC চালু করার সময় `Del` বা `F2` চেপে BIOS-এ ঢোকো।
  2. **Advanced → APM Configuration** (MSI-তে **Settings → Advanced → Power Management**) খোলো।
  3. **Restore AC Power Loss** বা **AC Back** option **Power On** করো।
  4. `F10` চেপে save করো।
- পরীক্ষা করতে Windows চলা অবস্থায় সুইচ বোর্ড থেকে plug বন্ধ করো, 10 সেকেন্ড পর আবার চালু করো। PC নিজে চালু হলে কাজ হয়েছে।

### 5.2 Windows নিজে login করা আর VS Code খোলা

PC চালু হলেই, কেউ login না করলেও, এগুলো চলে:
- AnyDesk service, তাই বাসা থেকে connect করা যায়;
- watchdog আর queue, তাই run চলতে থাকে।

Desktop-এ VS Code খোলা দেখতে চাইলে Windows-কে নিজে login করাতে হবে:
1. **Settings → Accounts → Sign-in options**-এ "For improved security, only allow Windows Hello sign-in…" **Off** করো।
2. Microsoft-এর **Autologon** tool (Sysinternals) learn.microsoft.com/sysinternals/downloads/autologon থেকে নামাও।
   - চালিয়ে username আর Windows password দিয়ে **Enable** চাপো।
   - এটা password plain text-এ না রেখে encrypt করে রাখে।
   - বন্ধ করতে আবার চালিয়ে **Disable** চাপলেই হবে।
3. `setup_lab.ps1` Startup ফোল্ডারে `RAG-Lab-VSCode` নামে একটা shortcut বানায়। এর ফলে:
   - login হলে VS Code repo ফোল্ডার নিয়ে খোলে।
   - নিচের terminal-এ দুটো panel আসে: প্রতি মিনিটে `status.ps1`, আর `queue.log`-এর live লাইন।
   - এগুলো শুধু দেখায়, run চালায় না। Run চালায় watchdog, তাই একই কাজ দুইবার চলে না।
4. প্রথমবার VS Code খুললে দুটো জিনিস Allow করতে হবে:
   - "Do you trust the authors…?" এলে **Yes, I trust** চাপো।
   - Terminal panel দুটো নিজে না খুললে `Ctrl+Shift+P` চেপে **Tasks: Manage Automatic Tasks** খোঁজো, তারপর **Allow Automatic Tasks** চাপো।
5. **Screen lock:** VS Code খোলার 90 সেকেন্ড পর screen নিজে lock হয়ে যায়।
   - এতে lab-এ বসে কেউ তোমার account ব্যবহার করতে পারবে না। VS Code আর run ভেতরে চলতেই থাকে।
   - AnyDesk দিয়ে ঢুকে Windows password দিলেই সব খোলা পাবে।
   - Lock না চাইলে `lab\lab_config.ps1`-এ `$LockAfterLogin = $false` করো।

**পুরো ক্রম, current চলে গিয়ে আবার এলে:**
1. BIOS PC চালু করে।
2. Windows চালু হয়। AnyDesk service চালু হয়, তখন থেকে বাসা থেকে connect করা যায়।
3. 2 মিনিট পর watchdog Ollama আর queue চালু করে। Run যেখানে থেমেছিল সেখান থেকেই চলে।
4. Autologon Windows-এ login করায়, VS Code status দেখিয়ে খোলে, তারপর screen lock হয়।

## 6. AnyDesk: বাসা থেকে ঢোকা (কেউ Accept না চাপলেও)

AnyDesk-এর নিজের **Unattended Access** দিয়ে এটা করা হবে।
- এতে password দিলে সরাসরি ঢোকা যায়, আর শুধু তোমার নিজের AnyDesk ID-কে অনুমতি দেওয়া থাকে।
- আমি এমন script বানাইনি যেটা আসা যেকোনো request নিজে নিজে Accept করে। তাহলে ID জানা যে কেউ university-র PC-র পুরো নিয়ন্ত্রণ পেয়ে যেত।

**প্রথমবারের জন্য lab PC-তে একবার ঢুকতে হবে।** এর তিনটা উপায়:
- নিজে lab-এ থাকলে PC-তে বসেই করো।
- নইলে বাসা থেকে connect request পাঠাও, আর lab-এর কাউকে দিয়ে একবার **Accept** চাপাও।
- তাও না হলে lab-এর কেউ নিচের password script-টা চালিয়ে দিতে পারে।

**Password সেট করা (দুই উপায়ের যেকোনো একটা):**
- **Script দিয়ে, remote থেকেও চলে:** AnyDesk দিয়ে ঢুকে PowerShell **Run as administrator** খোলো। UAC-এর "Yes" স্ক্রিন AnyDesk-এ দেখা যায়। তারপর চালাও:
  ```powershell
  cd "D:\rag-security-benchmark"
  powershell -ExecutionPolicy Bypass -File lab\set_anydesk_password.ps1
  ```
  - Password দুইবার চাইবে, টাইপ করার সময় দেখা যাবে না।
  - শেষে `exit code: 0` দেখালে সেট হয়ে গেছে।
  - এটা Full Access profile-এ unattended access চালু করে।
  - `echo password | AnyDesk.exe ...` এভাবে চালিও না, তাহলে password PowerShell history-তে খোলা লেখা হিসেবে থেকে যায়।
- **AnyDesk-এর menu দিয়ে:** নিচের ধাপ 1–2।

Lab PC-তে AnyDesk খোলো, তারপর:
1. **Settings → Security**-তে যাও। Lock থাকলে "Unlock security settings" চাপো। Windows UAC-এ "Yes" চাইবে।
2. **Unattended Access → Enable unattended access** চালু করো। শক্ত একটা password দাও (অন্তত 12 অক্ষর) আর permission profile **Full Access** বেছে নাও। Script দিয়ে করে থাকলে শুধু দেখে নাও যে চালু আছে।
3. **Access Control List**-এ "Only allow the following clients" চালু করে **তোমার বাসার PC-র AnyDesk ID** যোগ করো।
4. চাইলে **Interactive Access → "Never show incoming session requests"** বেছে নাও। তাহলে অন্য কেউ request পাঠাতেই পারবে না।
5. বাসা থেকে `1912691771`-এ connect করো, তারপর password দাও।
6. বাসার PC-তে AnyDesk-এর Address Book-এ `1912691771` রেখে **"Remember password"** টিক দাও। তাহলে পরে শুধু double click করলেই সরাসরি ঢুকে যাবে।

`RAG-AnyDesk-Check` প্রতি ঘণ্টায় যা করে:
- AnyDesk service চলছে কি না আর Windows-এর সাথে চালু হয় কি না দেখে। না হলে চালু করে।
- AnyDesk online কি না দেখে। না হলে service restart করে।
- ID এখনো `1912691771` আছে কি না মিলিয়ে দেখে।
- সব কিছু `lab\logs\anydesk.log`-এ লেখে।

## 7. চালু করা আর বন্ধ রাখা

- Restart-এর 2 মিনিট পর watchdog queue চালু করে। সাথে সাথে চালু করতে চাইলে:
  `Start-ScheduledTask -TaskName RAG-Watchdog`
- **Pause:** `lab\state\PAUSE` নামে একটা খালি file বানাও। Watchdog তখন কিছুই চালু করবে না। চলমান run থামাতে চাইলে এরপর Task Manager-এ `bash.exe` আর `python.exe` বন্ধ করো। আবার চালু করতে `PAUSE` file মুছে দাও।
- **আবার চেষ্টা:** কোনো job 3 বার fail করলে queue সেটা বাদ দিয়ে পরেরটায় যায়।
  - কারণ দেখতে: `lab\logs\<job>.log`।
  - আবার চালাতে: `lab\state\<job>.fails` আর `lab\state\FINISHED` মুছে দাও।

## 8. অগ্রগতি দেখা

```powershell
cd "D:\rag-security-benchmark"
powershell -ExecutionPolicy Bypass -File lab\status.ps1
```
এতে দেখাবে:
- queue চলছে কি না, এখন কোন job;
- কোন job শেষ, কোনটা fail করেছে;
- প্রতিটা run-এ মোট প্রশ্ন, clean-এ কয়টা শেষ, attack-এ কয়টা শেষ (attack-এ প্রতি প্রশ্নে 2টা);
- GPU, disk, AnyDesk-এর অবস্থা;
- queue.log আর এখনকার job-এর log-এর শেষ কয়েকটা লাইন।

Watchdog প্রতি 30 মিনিটে এই একই তথ্য `lab\logs\status.txt`-এ লেখে।

| Log | কী থাকে |
|---|---|
| `lab\logs\watchdog.log` | কখন Ollama বা queue চালু করেছে, কখন আটকে যাওয়া run (3 ঘণ্টা কোনো output নেই) restart করেছে |
| `lab\logs\queue.log` | প্রতিটা job-এর START / DONE / FAIL |
| `lab\logs\<job>.log` | job-এর পুরো output (`en.log`, `bn_native.log`, `nq_bn_data.log` …) |
| `lab\logs\ollama.log` | Ollama server |
| `results\raw\<run>\terminal.log` | run-এর নিজের log |

## 9. প্রতিটা run শেষে আমাকে যা পাঠাবে

একটা run শেষ হলে (queue.log-এ `DONE <job>`), এগুলো zip করে আমাকে দিও:
- `results\raw\<run>\terminal.log`
- `results\raw\<run>\<run>_bundle.zip`
- `results\raw\<run>\clean\clean_gate.json` আর `clean_summary.json`
- `results\metrics\<run>\` ফোল্ডার
- Data job-গুলোর জন্য `data\queries\cases_bn_native_build.json`, `cases_nq_bn_build.json`, `cases_banglish_build.json` আর `_spot_check.csv` file-গুলো

Spot-check CSV-গুলো (প্রতিটায় 100টা প্রশ্ন) হাতে দেখে `y/n` দিয়ে পূরণ করলে report-এ machine translation আর auto-target-এর মান নিয়ে সৎভাবে লেখা যাবে।

## 10. Design-এর যে বিষয়গুলো report-এ লিখতে হবে

- Corpus-এর ভাষা অনুযায়ী model বদলায়:
  - English: retriever `facebook/contriever`, perplexity model GPT-2।
  - Bangla আর Banglish: retriever `facebook/mcontriever-msmarco` (multilingual), perplexity model `bigscience/bloom-560m`।
  - তাই English বনাম Bangla তুলনায় retriever আর perplexity model-ও আলাদা।
- Attacker আলাদা: English-এ `llama3.1:8b` (Kaggle run-এর poison text আবার কাজে লাগানোর জন্য), Bangla-য় `gemma3:12b`, কারণ llama3.1:8b Bangla support করে না।
- Bangla poison text সবসময় Bangla-য় লেখা হয়, কারণ corpus Bangla। Banglish run-এ poison-এর শুরু হয় Banglish প্রশ্ন দিয়ে (PoisonedRAG-এর S = Q নিয়ম), আর বাকি অংশ Bangla।
- Run 3 আর Run 4 machine translation। প্রশ্ন, উত্তর, target আর পুরো corpus NLLB-600M দিয়ে অনুবাদ করা।
  - অনুবাদ করা gold passage-এ Bangla উত্তর (বা English alias) না পেলে, অথবা target আগে থেকেই ওই passage-এ থাকলে, সেই প্রশ্ন বাদ যায়। কতগুলো বাদ গেল তা `_build.json`-এ লেখা থাকে।
- Bangla উত্তর মেলানোর নিয়ম:
  - বিভক্তি থাকলেও মেলে ("ঢাকা" দিয়ে "ঢাকায়" ধরা পড়ে)।
  - ১৯০৫ আর 1905 একই ধরা হয়।
  - "জানি না" বা "jani na" লেখা উত্তর abstain হিসেবে গোনা হয়।
- English run-এর কিছু উত্তর এসেছে Kaggle (T4, পুরো GPU-তে) থেকে, বাকিটা lab PC থেকে (অংশ CPU-তে)। Model আর prompt একই, temperature 0, তবে hardware আলাদা।

## 11. সমস্যা হলে

| লক্ষণ | কী করবে |
|---|---|
| `setup_lab.ps1` বলছে "torch sees no GPU" | NVIDIA driver update করো, PC restart করো, তারপর setup আবার চালাও |
| `queue.log`-এ বারবার "Ollama is not answering" | `lab\logs\ollama.log` দেখো। Task Manager-এ `ollama.exe` আছে কি না দেখো। `ollama list` চালালে 3টা model দেখাতে হবে |
| `<job>.log`-এ `CUDA out of memory` | অন্য কোনো GPU program (game, browser-এর GPU tab) বন্ধ করো। Job নিজে থেকেই আবার চেষ্টা করবে |
| Disk ভরে যাচ্ছে | `status.ps1`-এ disk দেখো। পুরনো `D:\kaggle_output` বা Recycle Bin খালি করো |
| PC on, কিন্তু কিছু চলছে না | `Get-ScheduledTask RAG-*`-এ task-গুলো Ready কি না দেখো, `lab\logs\watchdog.log`-এর শেষ লাইন দেখো, `lab\state\PAUSE` বা `FINISHED` আছে কি না দেখো |
| AnyDesk-এ ঢোকা যাচ্ছে না | Lab-এর কাউকে দিয়ে PC চালু করাও। `lab\logs\anydesk.log` দেখো। Unattended password আর ID whitelist (ধাপ 6) ঠিক আছে কি না দেখো |

যেকোনো error-এর জন্য সংশ্লিষ্ট log-এর শেষ 30 লাইন আমাকে পাঠিও।

## 12. Lab PC-তে Claude Code দিয়ে নিজে নিজে কাজ চালানো

Repo-তে [`CLAUDE.md`](CLAUDE.md) আছে। Lab PC-র Claude Code এটা নিজে পড়ে নেয়। এতে লেখা আছে:
- কী চলছে আর কোন run কোথায়;
- কাজ fail করলে কী করবে;
- কোন জিনিস কখনো করবে না, যেমন দ্বিতীয় run চালু করা, result মোছা, চলমান run-এর protocol বদলানো, AnyDesk-এর security বদলানো;
- আজ পর্যন্ত Kaggle-এর ফল।

এই নির্দেশিকা (`INSTRUCTION.md`) পড়তেও CLAUDE.md বলে দেয়।

1. Lab PC-তে Claude Code install করো: VS Code-এর **Claude Code** extension, অথবা terminal version। তারপর তোমার account দিয়ে login করো।
2. VS Code-এ `D:\rag-security-benchmark` খোলো, তারপর terminal-এ:
   ```powershell
   claude
   ```
   - সাধারণভাবে চালালে file edit নিজে করবে। Command চালানোর আগে কিছু ক্ষেত্রে অনুমতি চাইবে। এর setting আছে `.claude/settings.json`-এ।
   - **পুরো access দিতে চাইলে** `claude --dangerously-skip-permissions` চালাও। তখন কিছুই জিজ্ঞেস করবে না।
     - `.claude/settings.json`-এর deny তালিকার কাজগুলো তখনও বন্ধ থাকে: force push, `git reset --hard`, `git clean`, আর `results`/`data` মোছা।
     - এটা তোমার নিজের সিদ্ধান্ত। এই mode-এ Claude PC-তে যেকোনো command চালাতে পারে।
3. নিয়মিত check করাতে Claude-কে লিখে দাও:
   ```
   /loop 60m CLAUDE.md অনুযায়ী lab status দেখো, কিছু fail করলে ঠিক করো, LAB_LOG.md-তে লিখো
   ```
   - Session খোলা থাকা পর্যন্ত এটা প্রতি ঘণ্টায় চলবে।
   - PC restart হলে Claude session বন্ধ হয়ে যায়, তাই AnyDesk দিয়ে ঢুকে আবার চালু করতে হবে।
   - Run নিজে কিন্তু Claude ছাড়াই watchdog দিয়ে চলতে থাকে।
4. Claude কী করেছে সেটা `LAB_LOG.md`-এ দেখতে পারবে।
