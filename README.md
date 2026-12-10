# DL 期末：DA-Fusion RGB-D 未知物體實例分割（UOIS）

NYCU 深度學習期末專題（組隊）。論文是 **DA-Fusion**（teamROBI，ICRA 2025）：用 RGB + 深度圖，把桌上每個物體分割出來，包括訓練時沒看過的物體。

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

## 目前進度（12/10 11:30）

- **最終模型已經選好：LDResCP**，也就是以深度為主的融合 + 深度分支的 boundary head + copy-paste。規則是事先凍結的，不會再改。
- 跟 baseline（A）比，OCID-dev 上 4 個 seed 的平均：

| 模型 | Overlap F ↑ | Boundary F ↑ | merge ↓（相鄰物體被黏在一起的比例） |
|---|---|---|---|
| A（baseline） | 80.76 | 71.57 | 25.74% |
| **LDResCP** | **89.19** | **85.03** | **14.60%** |

- 最穩定有效的兩個改動：以深度為主的融合（8 組同 seed 比較全部變好）、copy-paste（目前 13 組全部變好）。
- boundary loss（B）和接觸縫加權（C）沒有穩定幫助，不同 seed 有好有壞。
- 這些是 dev 的數字，方法也是看 dev 選的，所以會偏樂觀。**sealed 測試預計 12/10 下午跑**，那才是公平的最後驗證。
- 還沒做：報告、投影片（約 12/21–22 報告），分工待討論。

## 先看哪些檔案

| 檔案 | 內容 |
|---|---|
| `RESULTS.md` | 所有 run 的結果總表（自動產生）、各個變體的說明、同 seed 的比較、最終模型選擇的目前排名 |
| `STATUS.md` | 現在 GPU 上在跑什麼、什麼時候跑完、還剩哪些待辦 |
| `AGENTS.md` | 給 AI agent（Codex / Claude）和組員的完整交接：資料切分、訓練與評估流程、目前發現、**必須遵守的規則** |
| `uois/results/R15_RULE.md` | 事先凍結的最終模型選擇規則 |
| `DA-Fusion/` | 原作者程式碼（第 1 個 commit）+ 我們的修改（第 2 個 commit，可以直接看 diff） |

## 重要規則（細節見 AGENTS.md）

- **sealed 測試集（OCID-sealed、OSD、TOD-test-300）的結果在最終模型選出來之前都不能打開**，也不能拿來做任何決定。
- 選模型只看 OCID-dev，選 checkpoint 只看 TOD-val。
- GPU 上的排程只由 repo 擁有者那邊修改。有新想法請寫在 `notes/`，或開 issue / PR。

## 更新結果

```bash
python tools/compile_results.py   # 從 uois/results/ 重新產生 RESULTS.md 和 results_table.csv
```

上游程式碼採 MIT 授權（見 `DA-Fusion/LICENSE`）。資料集、checkpoint 都不在這個 repo 裡。
