# DL 期末：DA-Fusion RGB-D 未知物體實例分割（UOIS）

NYCU 深度學習期末專題（組隊）。論文是 **DA-Fusion**（teamROBI，ICRA 2025）：用 RGB + 深度圖，把桌上每個物體分割出來，包括訓練時沒看過的物體。

**期末簡報（公開版，不含 sealed 分數）**：<https://smalltsa.github.io/dl-final-dafusion-uois/>。用電腦看（手機請橫放，點右邊下一步、點左邊上一步）；`→` 下一步、`←` 上一步、`N` 看講稿、`G` 總覽。

## 我們做了什麼

- **換資料集**：論文用 UOAIS-Sim 訓練，我們改用 **TOD**（合成桌面資料）訓練，再到真實資料 **OCID**、**OSD** 上測試。
- **改架構和 loss**：主要想解決「兩個靠在一起的物體被當成同一個」（merge）。試過的東西：
  - boundary loss（B）、接觸縫加權 loss（C）
  - 把 deformable cross-attention 換成同位置融合（LOCAL）
  - 把 boundary head 接到深度分支上（DHEAD）
  - 以深度為主的融合（local_depth）
  - copy-paste、RGB dropout 等資料增強
- **自己訓練**：各設定有 1–4 個 seed（只有一個 seed 的結果只算初篩），一個 run 在 V100 上大約 5 小時 20 分。
- **記錄每次嘗試**：完整過程都寫在 `uois/results/DAF_LOG.md`。

## 目前進度（12/17）

- **最終模型：LDResCP12k**，也就是以深度為主的融合 + 深度分支的 boundary head + copy-paste，訓練 12k iterations。
  原本事先凍結規則選出的是同一個做法的 20k 版（LDResCP）；12/14 看過 dev 結果後改選 12k 版，過程寫在 `notes/r24_final_model_rule_1214.md`。
- OCID-dev，4 個 seed（s11 / s22 / s33 / s44）的平均：

| 模型 | 訓練 | Overlap F ↑ | Boundary F ↑ | merge ↓（相鄰物體被黏在一起的比例） |
|---|---|---|---|---|
| A（baseline） | 20k | 80.76 | 71.57 | 25.74% |
| A12k（baseline） | 12k | 81.61 | 71.97 | 22.74% |
| LDResCP | 20k | 89.19 | 85.03 | 14.60% |
| **LDResCP12k（最終）** | 12k | **89.56** | **85.08** | **11.51%** |

- **同樣訓練長度比才公平**：都 12k 時 merge 從 22.74% 降到 11.51%，4 個 seed 都變低。縮短訓練本身對 baseline 也少約 3 個百分點，跟我們的改動無關。
- 20k 版另外多跑了 4 個新 seed（s55、s66、s77、s88），merge 是 15.7%–16.6%，比前 4 個 seed 的平均（14.6%）高一點，但 8 個都比 baseline 的 6 個 seed 低。
- **換主幹、換訓練資料也成立**（各 2 個 seed）：主幹換成 Swin-S，merge 22.0% → 13.4%；改用論文的訓練資料 UOAIS-Sim，merge 7.9% → 6.1%，Overlap F 81.4 → 88.0。
- **還黏著的是什麼情況**：隨機抽 60 組失敗，Claude 和 GPT 各自看圖標註，只算兩邊都同意的：上下疊 24 組、深度看不出分界 17 組、太小或被擋住 9 組，另外 19 組圖上看得出分界，模型還是黏在一起（`DAF_LOG.md` 最後一段）。
- 沒有留下來的：boundary loss、接觸縫加權、練 3 倍久、HoleMix / PairSep / ValidGate，以及只看 RGB 或只看深度。每一格數字都在 `RESULTS.md`。
- 這些是 dev 的數字，方法也是看 dev 選的，所以會偏樂觀。sealed 測試已經跑完，分數不放在這個 repo。
- 正在跑：LDResCP12k 和 A12k 各 4 個新 seed（r30），12/18（五）早上有結果。判讀規則事先寫好，不管結果好壞都會報。
- 12/21（一）報告。

## 先看哪些檔案

| 檔案 | 內容 |
|---|---|
| `RESULTS.md` | 所有 run 的結果總表（自動產生）、各個變體的說明、同 seed 的比較、最終模型選擇的目前排名 |
| `STATUS.md` | 現在 GPU 上在跑什麼、什麼時候跑完、還剩哪些待辦 |
| `AGENTS.md` | 給 AI agent（Codex / Claude）和組員的完整交接：資料切分、訓練與評估流程、目前發現、**必須遵守的規則** |
| `uois/results/R15_RULE.md` | 事先凍結的最終模型選擇規則 |
| `DA-Fusion/` | 原作者程式碼（第 1 個 commit）+ 我們的修改（第 2 個 commit，可以直接看 diff） |

## 重要規則（細節見 AGENTS.md）

- **sealed 測試集（OCID-sealed、OSD、TOD-test-300）的結果不能拿來做任何決定**，也不能放進這個 repo。
- 選模型只看 OCID-dev，選 checkpoint 只看 TOD-val。
- GPU 上的排程只由 repo 擁有者那邊修改。有新想法請寫在 `notes/`，或開 issue / PR。

## 更新結果

```bash
python tools/compile_results.py   # 從 uois/results/ 重新產生 RESULTS.md 和 results_table.csv
```

上游程式碼採 MIT 授權（見 `DA-Fusion/LICENSE`）。資料集、checkpoint 都不在這個 repo 裡。
