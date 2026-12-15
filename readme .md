# 基於深度學習之腦腫瘤 MRI 四分類研究

> **Deep Learning-Based Four-Class Brain Tumor Classification from MRI**  
> 國立屏東科技大學 資訊管理系｜115 學年度第 1 學期《數位醫學與影像導論》期末專題（第一組）

---

## 1. 專題資訊與團隊分工

- **授課教師**：林皇辰 助理教授
- **班級／組別**：四資管三A｜第一組
- **線上資源**：
  - GitHub 專案庫：[Digital-image-Group-One](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Flong-jer%2FDigital-image-Group-One)
  - Google Colab 筆記本：[開啟可重現程式](https://www.google.com/search?q=https%3A%2F%2Fcolab.research.google.com%2Fdrive%2F1Ic9h7a1xJguoO4Vt5ExQ-nvZ7tsyPyf2)
  - Gradio 系統展示：[線上雛型介面](https://www.google.com/search?q=https%3A%2F%2F9b58f49a5698469158.gradio.live%2F)
  - 3 分鐘展示影片：（待錄製完成後補上）

| 姓名 | 學號 | 主要負責工作 | 貢獻度 |
| --- | --- | --- | :---: |
| 歐丞儒 | B11356026 | 資料蒐集、MD5 去重與 EDA 分析、外部驗證協作 | 25% |
| 葉承杰 | B11356008 | Custom CNN 與 EfficientNetB0 兩階段微調模型訓練 | 25% |
| 施景維 | B11356001 | 實驗評估、混淆矩陣、Grad-CAM 與 Gradio 系統整合 | 25% |
| 陳佳榮、張芯語 | B11356059 / B11356007 | 期末報告整合、簡報製作、期中修正彙整與口試統整 | 25% |

---

## 2. 研究動機與問題定義

腦腫瘤具有高度異質性與致命風險，磁振造影（MRI）為臨床非侵入式診斷的核心工具。然而，人工判讀大量影像切片容易產生視覺疲勞，且在公開資料集中，正常無腫瘤影像（`no_tumor`）僅占 **15.3%**，加上部分研究未先排除跨資料夾重複影像即進行切分，容易高估模型表現。

本研究聚焦於三大研究問題：
1. **RQ1（模型比較）**：兩階段微調 `EfficientNetB0` 於腦部 MRI 四分類之敏感度、Macro-F1 與 ROC-AUC 是否顯著優於從零訓練的 `Custom CNN` 與 `Dummy` 基準模型？
2. **RQ2（消融與訓練策略）**：兩階段微調（解凍頂層 30 層）與訓練階段資料增強對各類別敏感度與整體 AUC 之影響為何？
3. **RQ3（泛化與可解釋性）**：模型於跨來源外部獨立資料集之泛化效能為何？`Grad-CAM` 熱區是否確實聚焦於腫瘤病灶？

---

## 3. 資料集與前處理流程

### 3.1 主要資料集（內部訓練／驗證／測試）
- **來源**：Kaggle [Brain Tumor Classification (MRI)](https://www.google.com/search?q=https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Fsartajbhuvaji%2Fbrain-tumor-classification-mri)（SARTAJ，MIT License）
- **原始規模**：共 **3,264** 張去識別化腦部 MRI 影像（Training `2,870` 張、Testing `394` 張）
  - `glioma_tumor`：926 張（28.4%）
  - `meningioma_tumor`：937 張（28.7%）
  - `pituitary_tumor`：901 張（27.6%）
  - `no_tumor`：500 張（15.3%）
- **防資料洩漏（MD5 去重）**：合併後透過 MD5 雜湊檢查並移除 **237** 張重複影像，保留 **3,027** 張唯一影像。
- **分層切分（`SEED=42`）**：採 `80 / 10 / 10` 分層抽樣：
  - 訓練集（Train）：**2,421 張**
  - 驗證集（Val）：**303 張**
  - 測試集（Test）：**303 張**
- **類別權重（Class Weights）**：`{0: 0.8395, 1: 0.8168, 2: 2.1463, 3: 0.8940}`，針對少數類別 `no_tumor` 給予約 `2.15` 倍權重。

### 3.2 外部獨立驗證資料集（4,564 張，零重疊）
- **Figshare（Cheng, 2017）**：3,064 張 T1 對比增強 MRI 切片（含 233 位病患：`glioma` 1,426、`meningioma` 708、`pituitary` 930）。
- **Br35H（Hamada, 2020）**：1,500 張正常腦部 `no_tumor` 影像。

---

## 4. 模型架構與訓練策略

所有影像統一轉為 RGB 並縮放至 `224×224×3`（`batch_size=32`），於 Google Colab NVIDIA T4 GPU 環境執行：

1. **Baseline 1 — `Dummy (Majority Class)`**：固定預測訓練集最多數類別，作為最低基準線。
2. **Baseline 2 — `Custom_CNN`**：3 層 `Conv2D(32/64/128) + BatchNormalization + MaxPool` 搭配 `GlobalAveragePooling2D` 與 `Dropout(0.3)` 從零訓練。
3. **提出方法 — `EfficientNetB0`（兩階段微調）**：
   - **Stage 1（特徵萃取）**：凍結 ImageNet 預訓練骨幹，以 `lr=1e-3` 訓練分類頭（最多 25 epochs）。
   - **Stage 2（細部微調）**：解凍最後 30 層並鎖定 `BatchNormalization` 層，以低學習率 `lr=3e-5` 微調（最多 25 epochs），搭配 `EarlyStopping` 與 `ReduceLROnPlateau`。
4. **對照組 — `EfficientNetB0_Aug`**：於相同兩階段微調架構下加入訓練階段即時幾何與對比度資料增強。

---

## 5. 實驗結果與分析

### 5.1 內部測試集效能比較（E1，$N = 303$）

| 模型 | Accuracy | Macro Precision | Macro Recall（敏感度） | Macro Spec. | Macro F1 | ROC-AUC (95% CI) | PR-AUC |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dummy (Majority)` | 0.3069 | 0.0767 | 0.250 | 0.750 | 0.117 | 0.500 [0.500, 0.500] | 0.2500 |
| `Custom_CNN` | 0.1815 | 0.2198 | 0.301 | 0.767 | 0.151 | 0.703 [0.658, 0.743] | 0.5021 |
| **`EfficientNetB0`（兩階段微調）** | **0.9406** | **0.9438** | **0.946** | **0.979** | **0.944** | **0.989 [0.980, 0.996]** | **0.9719** |
| `EfficientNetB0_Aug` | 0.8878 | 0.9018 | 0.890 | 0.961 | 0.891 | 0.983 [0.974, 0.991] | 0.9549 |

### 5.2 消融實驗（E2）

| 實驗設定 | Macro Recall / ROC-AUC | Accuracy | 與完整模型差異 |
| --- | :---: | :---: | :---: |
| **Stage 2 兩階段微調（完整模型）** | **0.946 / 0.989** | **0.9406** | — |
| Stage 2 + 溫和資料增強 | 0.890 / 0.983 | 0.8878 | -0.056 / -0.006 |
| 僅 Stage 1 凍結骨幹 | 0.887 / 0.975 | 0.8746 | -0.059 / -0.014 |
| 僅 Stage 1 + 強增強（0.15） | 0.787 / 0.952 | 0.7723 | -0.159 / -0.037 |

- **分析**：解凍頂層 30 層的 Stage 2 微調貢獻最大（Recall 提升 `+5.9%`）；過度旋轉（±54°）與對比擾動反而破壞 MRI 灰階結構特徵，導致效能下降。

### 5.3 外部獨立資料集驗證（E3，$N = 4,564$）

| 資料集／子群組 | 樣本數 | 敏感度（Recall） | 特異度 / Precision | F1 / AUC |
| --- | :---: | :---: | :---: | :---: |
| 內部測試集（SARTAJ 去重） | 303 | 0.946 | Spec. 0.979 | AUC 0.989 |
| **外部總驗證（Figshare + Br35H）** | **4,564** | **0.958** | **Spec. 0.985** | **Acc 0.955 / AUC 0.996** |
| 外部：`glioma_tumor`（Figshare） | 1,426 | 0.931 | — | F1 0.955 |
| 外部：`meningioma_tumor`（Figshare） | 708 | 0.976 | — | F1 0.904 |
| 外部：`pituitary_tumor`（Figshare） | 930 | 0.998 | — | F1 0.983 |
| 外部：`no_tumor`（Br35H） | 1,500 | 0.926 | **Precision 1.000** | F1 0.962 |

- **重點發現**：3,064 張外部腫瘤影像無任何一例被誤判為正常（`no_tumor` Precision = `1.000`）。

### 5.4 錯誤分析與 Grad-CAM 可解釋性（E4）
- 內部測試集 303 張中共有 18 例誤判，最主要混淆為 **10 例 `glioma_tumor` 被誤判為 `meningioma_tumor`**（主因兩者於部分 2D 切片均呈現腦實質周邊增強亮區與局部水腫）。
- `Grad-CAM` 熱力圖顯示正確案例（如 `pituitary_tumor` 100.0%）精準聚焦於腫瘤病灶；少數誤判案例則受到影像邊緣背景或顱骨亮區干擾。

---

## 6. 系統雛型、隱私法規與測試

- **Gradio 原型功能**：支援去識別化 JPG/PNG 上傳（自動轉 RGB 並縮放 `224×224`）、四類機率輸出、`top_conv` Grad-CAM 熱區疊加、單張推論計時與教學免責警語。
- **實測推論效能**：於 Google Colab T4 GPU 實測外部正常腦部 T1 MRI（輸出 `No Tumor 98.59%`），含前處理、推論與 Grad-CAM 總耗時 **1.695 秒／張**。
- **隱私與法規定位**：明確定位為「教學研究輔助原型」，非臨床診斷依據（非 TFDA 核准 SaMD 軟體醫材），介面強制標示嚴禁上傳含個人識別資訊（PHI）之影像，最終醫療判讀由專科醫師負責。
- **使用者易用性測試（SUS）**：（待 5 位試用者完成 SUS 問卷後補填平均分數與回饋）

---

## 7. 參考文獻（APA 第 7 版）

- Bhuvaji, S., Kadam, A., Bhumkar, P., Dedge, S., & Kanchan, S. (2020). *Brain Tumor Classification (MRI)* [Data set]. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/1183165
- Cheng, J. (2017). *Brain tumor dataset* (Version 5) [Data set]. Figshare. https://doi.org/10.6084/m9.figshare.1512427.v5
- Gaur, L., Bhandari, M., Razdan, T., Mallik, S., & Zhao, Z. (2022). Explanation-driven deep learning model for prediction of brain tumour status using MRI image data. *Frontiers in Genetics*, 13, Article 822666. https://doi.org/10.3389/fgene.2022.822666
- Hamada, A. (2020). *Br35H :: Brain Tumor Detection 2020* [Data set]. Kaggle. https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection
- Mahesh, T. R., Gupta, M., Anupama, T. A., Vinoth Kumar, V., Geman, O., & Dhilip Kumar, V. (2024). An XAI-enhanced EfficientNetB0 framework for precision brain tumor detection in MRI imaging. *Journal of Neuroscience Methods*, 410, Article 110227. https://doi.org/10.1016/j.jneumeth.2024.110227
- Rasa, S. M., Islam, M. M., Talukder, M. A., Uddin, M. A., Khalid, M., Kazi, M., & Kazi, M. Z. (2024). Brain tumor classification using fine-tuned transfer learning models on magnetic resonance imaging (MRI) images. *Digital Health*, 10, Article 20552076241286140. https://doi.org/10.1177/20552076241286140
- Reyes, D., & Sánchez, J. (2024). Performance of convolutional neural networks for the classification of brain tumors using magnetic resonance imaging. *Heliyon*, 10(3), Article e25468. https://doi.org/10.1016/j.heliyon.2024.e25468
- Sundaram, K. M., & Sasikumar, R. (2026). Trust: A unified attention-based and uncertainty-aware framework for brain tumor detection and grading. *Radio Science*, 61(8), 1–33. https://doi.org/10.1029/2026RS008697
- Taşcı, B. (2023). Attention deep feature extraction from brain MRIs in explainable mode: DGXAINet. *Diagnostics*, 13(5), Article 859. https://doi.org/10.3390/diagnostics13050859
