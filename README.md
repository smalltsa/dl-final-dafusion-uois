# DL 期末：DA-Fusion RGB-D 未知物體實例分割（UOIS）

NYCU 深度學習期末專題（組隊）。論文是 **DA-Fusion**（teamROBI，ICRA 2025）：用 RGB + 深度圖，把桌上每個物體分割出來，包括訓練時沒看過的物體。

**期末簡報（草稿）**：<https://smalltsa.github.io/dl-final-dafusion-uois/>。用電腦看（手機請橫放，點右邊下一步、點左邊上一步）；`→` 下一步、`←` 上一步、`N` 看講稿、`G` 總覽。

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

## 目前進度（12/10 23:45）

- **最終模型已經選好：LDResCP**，也就是以深度為主的融合 + 深度分支的 boundary head + copy-paste。規則是事先凍結的，不會再改。
- 跟 baseline（A）比，OCID-dev 上 4 個 seed 的平均：

| 模型 | Overlap F ↑ | Boundary F ↑ | merge ↓（相鄰物體被黏在一起的比例） |
|---|---|---|---|
| A（baseline） | 80.76 | 71.57 | 25.74% |
| **LDResCP** | **89.19** | **85.03** | **14.60%** |

- 最穩定有效的兩個改動：
  - **copy-paste**：16 組同 seed 比較全部變好（4 種模型 × 4 個 seed），merge 平均少 3.95 個百分點。但這只在新的融合方式上成立：加在原始架構上（ACP，4 個 seed），merge 平均少 2.69 個百分點，Overlap F / Boundary F 卻有 3 個 seed 變差。
  - **以深度為主的融合**：沒開 copy-paste 時 8 組全部變好，開了之後 8 組有 7 組變好（例外是 s22 的 LDResCP 對 LDCP）。
- 有了上面兩個改動後，再加深度分支的 boundary head 幫助不明顯（4 個 seed 有好有壞）。
- 訓練縮短 40%（12k iterations，LDRes 和 LDResCP 各 4 個 seed）：8 組 merge 全部變低，但 Overlap F / Boundary F 有升有降，TOD-val 都略差，所以不能說比較好。最終模型仍是 20k 的 LDResCP。
- boundary loss（B）和接觸縫加權（C）沒有穩定幫助，不同 seed 有好有壞。
- 這些是 dev 的數字，方法也是看 dev 選的，所以會偏樂觀。公平的最後驗證是 **sealed 測試，12/10 下午已經跑完**（15 格全部有效），分數還沒放進這個 repo，由 repo 擁有者決定何時公開。
- 最後兩批探索實驗（r17、r18）12/12（六）早上跑完了。現在 GPU 在跑 4 個長訓練（r19：A 和最終模型各練 3 倍久，2 個 seed），確認進步不是因為 baseline 沒練夠，預計 12/13（日）下午有結果。
- 還沒做：報告、投影片（12/21 週一報告），分工待討論。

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
