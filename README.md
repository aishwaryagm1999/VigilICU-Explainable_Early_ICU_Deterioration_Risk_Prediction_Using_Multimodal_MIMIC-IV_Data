# 🏥 EXPLAINABLE EARLY ICU DETERIORATION RISK PREDICTION USING MULTIMODAL MIMIC-IV DATA
### 48-Hour Risk Stratification with Vitals, Labs, Diagnoses, Procedures, and Explainability

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Pandas](https://img.shields.io/badge/Pandas-DataAnalysis-orange)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-yellow)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-red)
![CatBoost](https://img.shields.io/badge/CatBoost-GradientBoosting-purple)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-success)
![Status](https://img.shields.io/badge/Status-ResearchPrototype-success)

---

## 🧠 Project Overview

This project develops an **early ICU deterioration prediction framework** using **MIMIC-IV** data. It began as a short-horizon mortality prediction task from the **first 6 hours of ICU data**, and evolved into a more practical and clinically meaningful system for **48-hour deterioration risk stratification**.

Rather than building a narrow death-only classifier, this work now focuses on an **explainable risk-ranking system** that combines:

- vital-sign instability
- laboratory abnormalities
- diagnosis burden
- procedure burden
- demographic context

The final outcome is an **interpretable ICU deterioration risk model** that can:
- rank ICU stays by near-term risk
- surface the major reasons behind each prediction
- support clinician review and prioritization workflows

This is closer to a real-world triage support tool than a pure mortality-only research classifier.

---

# 🌍 Problem Statement

Predicting deterioration in the ICU is difficult because:

- ICU patients are heterogeneous
- deterioration is not driven by one variable alone
- mortality-only labels can be too rare and too late
- early data is noisy and incomplete
- many clinically meaningful adverse events happen before death

A first-6-hour ICU snapshot may contain important clues, but predicting **death only** in a very narrow future time window can make the problem too imbalanced to be clinically useful.

### 🎯 Objective

Develop an **explainable multimodal ICU deterioration model** that:

- uses **early ICU data**
- remains clinically interpretable
- compares alternative target definitions
- identifies useful deterioration signals
- produces actionable risk stratification rather than a black-box score

---

# 🧠 Final Project Direction

The project started with:

- **future death prediction** from early ICU data

and ended with a more useful final direction:

## ✅ Final Recommended Task
**Predict clinically meaningful ICU deterioration within the next 48 hours using early multimodal data**

## ✅ Final Recommended Model Family
**CatBoost with calibration and threshold tuning**

## ✅ Final Recommended Framing
**Explainable Early ICU Deterioration Risk Prediction for the Next 48 Hours**

---

# 📂 Datasets Used

## Primary Dataset
- **MIMIC-IV** ICU data

## Working Data Sources Extracted / Built
- ICU stay-level master index
- first-window ICU vital-sign feature tables
- enriched event tables:
  - `chartevents_icu_only_enriched.csv`
  - `labevents_icu_only_enriched.csv`
  - `inputevents_icu_only_enriched.csv`
  - `procedureevents_icu_only_enriched.csv`
- diagnosis table:
  - `diagnoses_icd_enriched.csv`
- procedure table:
  - `procedures_icd_enriched.csv`

## Main Intermediate / Final Files Produced
- `icu_6h_features_dataset.csv`
- `icu_6h_features_future_death_6to30h.csv`
- `icu_6h_features_multiple_future_death_labels.csv`
- `icu_diagnosis_features.csv`
- `icu_procedure_features.csv`
- `icu_master_features_no_labs.csv`
- `icu_master_features_with_labs.csv`
- `icu_composite_components_6to48h.csv`
- `icu_master_features_with_composite_6to48h.csv`
- `icu_master_features_with_composite_v2_6to48h.csv`
- `icu_risk_explanations.csv`
- `icu_top_100_high_risk_patients.csv`

---

# 🧪 Observation Window Selection

Three observation windows were compared early in the workflow:

- **3 hours**
- **6 hours**
- **12 hours**

### Final Choice
**6 hours**

### Why 6 hours?
It gave the best balance between:
- early warning usefulness
- enough available physiology
- enough feature completeness for vitals/labs/procedures

So all major downstream modeling was built around:
- **Input = first 6 ICU hours**

This is consistent with early static ICU risk modeling in the literature, although many published mortality papers use the first 24 hours instead. :contentReference[oaicite:0]{index=0}

---

# 🧪 Target Engineering and Label Design

One of the most important findings in the project was that **label design mattered as much as model choice**.

## 1. Future Death Windows Tested

From the same first-6-hour feature set, the following future-death windows were generated:

- `6to24h`
- `6to30h`
- `6to48h`
- `12to48h`

## Label Summary from Experiments

| Window   | Eligible N | Positive N | Positive Rate |
|----------|-----------:|-----------:|--------------:|
| 6to24h   | 48,857     | 57         | 0.1167%       |
| 6to30h   | 48,857     | 199        | 0.4073%       |
| 6to48h   | 39,416     | 843        | 2.1387%       |
| 12to48h  | 39,404     | 825        | 2.0937%       |

## Key Finding
The original `6to30h` death target was **too rare**.  
The best mortality window was:

### ✅ Best Mortality Label
`label_future_death_6to48h`

because it preserved the early-warning idea while giving enough positive examples to learn meaningful signal.

This is in line with the broader deterioration literature, where 24-hour and 48-hour horizons are common and often more learnable than extremely narrow event windows. :contentReference[oaicite:1]{index=1}

---

# 🧪 Composite Deterioration Endpoint

To move beyond narrow death-only prediction, a broader ICU deterioration endpoint was created.

## Composite Components Included
- death
- vasopressor need
- respiratory intervention / airway support
- severe shock physiology
- ICU escalation proxy

## Composite v1 Result
The first version of the composite became too broad.

### Component Counts
- `label_death_6to48h` = **843**
- `label_vasopressor_6to48h` = **13,764**
- `label_respiratory_intervention_6to48h` = **4,900**
- `label_severe_shock_6to48h` = **22,124**
- `label_icu_escalation_proxy_6to48h` = **7,131**
- `label_composite_deterioration_6to48h` = **24,685**

### Composite Positive Rate
**50.5250%**

### Interpretation
This made the problem much easier, but also showed that the first shock definition was too broad and dominated the target.

## Composite v2
A stricter composite deterioration target was then used for the most practically useful model version.

### Why this matters
Many clinically useful ICU early-warning systems predict **composite deterioration** rather than death alone, because deterioration events are more common and more actionable. This is consistent with current ICU monitoring research and dynamic deterioration modeling. :contentReference[oaicite:2]{index=2}

---

# ⚙️ Feature Engineering Workflow

The project used a staged multimodal feature-engineering approach.

---

## Phase 1 — First-6-Hour Vital-Sign Features

For each ICU stay, first-6-hour summary features were built for:
- heart rate
- respiratory rate
- systolic blood pressure
- diastolic blood pressure
- MAP
- SpO2
- temperature

### Aggregates Created
- count
- mean
- min
- max
- std
- first
- last
- delta

### Additional Coverage Features
- total_rows_in_window
- number of core vitals present
- missingness / completeness indicators

---

## Phase 2 — Clinically Engineered Physiological Flags

The project translated raw early physiology into rule-based severity indicators such as:

- `sbp_low_any_lt90`
- `sbp_low_any_lt80`
- `hr_high_any_gt130`
- `rr_high_any_gt24`
- `rr_low_any_lt10`
- `resp_distress_rr_gt24_spo2_lt92`
- `shock_like_hr_gt120_sbp_lt90`
- temperature abnormality flags

These features were important because they captured **clinically meaningful instability patterns**, not just raw numbers.

---

## Phase 3 — Laboratory Features

Laboratory features were engineered from the first 6 hours for markers such as:
- lactate
- pH
- base excess
- albumin
- AST
- ALT
- sodium
- creatinine
- hematocrit
- hemoglobin
- magnesium
- PT

### Lab Features Built
- first value
- last value
- min / max
- mean
- count
- abnormality flags
- missingness indicators

---

## Phase 4 — Diagnosis Feature Engineering

ICD diagnosis data was transformed into structured burden and category features.

### Examples
- `diag_sepsis_infection`
- `diag_shock_hypotension`
- `diag_respiratory`
- `diag_neuro`
- diagnosis counts
- multimorbidity burden indicators

---

## Phase 5 — Procedure Feature Engineering

ICD/procedure-event information was converted into structured intervention and burden features.

### Examples
- `proc_respiratory_airway`
- `proc_surgery_major`
- `proc_cardiac`
- `proc_neuro`
- `proc_imaging_interventional`
- `proc_seq_max`
- `n_proc_rows`
- `n_unique_procedures`
- `proc_has_5plus`

These turned out to be some of the strongest features in the entire project.

---

## Phase 6 — Master Dataset Assembly

The following master datasets were built:

### Without labs
- `icu_master_features_no_labs.csv`

### With labs
- `icu_master_features_with_labs.csv`

### With composite labels
- `icu_master_features_with_composite_6to48h.csv`
- later refined to composite v2

---

# 🤖 Models Evaluated

## 1. XGBoost
Used extensively for:
- baseline mortality prediction
- full master model
- curated feature models
- threshold tuning

## 2. CatBoost
Used later for:
- curated mortality modeling
- calibrated deterioration modeling
- disease-specific cohort experiments

CatBoost was a strong choice because it supports:
- class weighting
- robust tree-based learning on tabular clinical data
- categorical handling
- missing-value support

CatBoost’s documentation explicitly supports `class_weights`, `auto_class_weights`, and `scale_pos_weight` for imbalanced classification, though they should not be mixed together. :contentReference[oaicite:3]{index=3}

---

# 📏 Evaluation Metrics Used

The project used:
- ROC-AUC
- PR-AUC
- precision
- recall
- F1-score
- confusion matrix
- threshold search

For rare-event settings, PR-AUC / average precision is more informative than plain accuracy, and threshold choice should be tuned based on the clinical objective. This is exactly what scikit-learn recommends for imbalanced binary classification. :contentReference[oaicite:4]{index=4}

---

# 🧪 Experimentation Timeline

## Experiment 1 — Future Death 6to30h
This was the initial mortality target.

### Result
Performance was weak because:
- only **199 positives**
- too much class imbalance
- threshold-based precision/recall remained poor

### Conclusion
Too rare to be a practical main task.

---

## Experiment 2 — Master No-Labs Model
This combined:
- vitals
- diagnosis
- procedure
- age / sex

### Result
- ROC-AUC: **0.7916**
- PR-AUC: **0.0846**
- Precision: **0.3636**
- Recall: **0.0851**
- F1: **0.1379**

### Interpretation
Diagnosis and procedure context helped much more than expected.

---

## Experiment 3 — Master With Labs
This added the full lab feature set.

### Result
- ROC-AUC: **0.8074**
- PR-AUC: **0.0481**
- Precision: **0.1154**
- Recall: **0.1277**
- F1: **0.1212**

### Interpretation
Adding all labs improved ranking slightly but worsened practical precision/recall due to sparsity/noise.

---

## Experiment 4 — Curated Feature Model on 6to30h
A curated multimodal feature shortlist was tested.

### Result
- ROC-AUC: **0.8213**
- PR-AUC: **0.0620**
- Precision: **0.1346**
- Recall: **0.1489**
- F1: **0.1414**

### Interpretation
Feature selection improved performance, but the 6to30h mortality task was still too rare.

---

## Experiment 5 — Curated XGBoost on 6to48h
This became the strongest death-only XGBoost experiment.

### Result
- ROC-AUC: **0.8552**
- PR-AUC: **0.1831**
- Precision: **0.2365**
- Recall: **0.3115**
- F1: **0.2689**

### Interpretation
The move from `6to30h` to `6to48h` was one of the biggest improvements in the project.

---

## Experiment 6 — Curated CatBoost on 6to48h Death
CatBoost slightly outperformed XGBoost overall on the death task.

### Result
- ROC-AUC: **0.8637**
- PR-AUC: **0.2129**
- Precision: **0.1857**
- Recall: **0.4262**
- F1: **0.2587**

### Interpretation
CatBoost became the best **death-only** model overall, especially on ranking metrics and recall.

---

## Experiment 7 — Disease-Specific Composite Deterioration Models
CatBoost was tested on focused cohorts:

- respiratory failure
- sepsis
- shock/hypotension
- surgery-heavy

### Results

#### Respiratory failure
- ROC-AUC: **0.7895**
- PR-AUC: **0.8280**
- F1: **0.7521**

#### Sepsis
- ROC-AUC: **0.7840**
- PR-AUC: **0.8543**
- F1: **0.7858**

#### Shock/hypotension
- ROC-AUC: **0.7645**
- PR-AUC: **0.8642**
- F1: **0.8025**

#### Surgery-heavy
- ROC-AUC: **0.7741**
- PR-AUC: **0.8405**
- F1: **0.7777**

### Interpretation
The strongest disease-specific direction was:
- **shock/hypotension cohort + composite deterioration**

---

## Experiment 8 — Calibrated CatBoost on Composite v2
This is the most practical and useful final model direction.

### Result
- ROC-AUC: **0.8163**
- PR-AUC: **0.7281**
- Precision: **0.5827**
- Recall: **0.8085**
- F1: **0.6772**

### Interpretation
This is the first version that looks like a **usable deterioration-risk tool**, because:
- precision and recall are both meaningful
- the target is broader and more actionable
- the explanations are clinically coherent

---

# 🧠 Explainability

A major contribution of the project is that it does **not** stop at a risk score.

## Per-patient explanations
Generated file:
- `icu_risk_explanations.csv`

This contains:
- stay ID
- subject ID
- risk score
- top 3 contributing features per prediction

## Top 100 high-risk patients
Generated file:
- `icu_top_100_high_risk_patients.csv`

This acts as a prototype deliverable for:
- dashboard ranking
- clinician review list
- explainable triage support

---

## Global Explanation Frequency

A global summary was built from the top-3 explanation features across predictions.

### Most frequent explanation drivers
1. `diag_shock_hypotension` — **9459**
2. `proc_respiratory_airway` — **8713**
3. `sbp_low_any_lt90` — **7035**

Then much lower:
- `n_unique_procedures`
- `n_proc_rows`
- `lactate_lab_last`
- `proc_seq_max`
- `anchor_age`
- `temperature_last`
- `hematocrit_lab_count`

### Clinical meaning
The final model is strongly centered on:
- shock / hypotension
- respiratory intervention burden
- systolic hypotension
- procedure burden
- metabolic/perfusion stress

This is exactly the kind of interpretable logic that makes a deterioration model useful in practice.

---

# 📁 Important Outputs Produced

| File | Purpose |
|------|---------|
| `icu_master_features_with_composite_v2_6to48h.csv` | Final multimodal modeling table |
| `icu_risk_explanations.csv` | Per-patient explanation output |
| `icu_top_100_high_risk_patients.csv` | Highest-risk ICU stays for review |
| `disease_specific_catboost_summary.csv` | Focused cohort comparison |
| `final_model_comparison_table.csv` | Final model summary |
| `icu_explanation_feature_frequency.csv` | Global explanation frequency |

---

# ⚙️ Core Libraries Used

```python
pandas
numpy
scikit-learn
xgboost
catboost
shap
pathlib
datetime
matplotlib
```


# 🧠 Novelty of the Work

## What is *not* novel

This project is **not novel** simply because it uses:

- **MIMIC-IV**
- **CatBoost**
- **ICU risk modeling**

All of these already exist in prior work.

## What is meaningfully novel / valuable here

The value of this project lies in the **specific applied combination** and **evolution of the framework**:

- **First-6-hour multimodal ICU feature engineering**
- **Comparison of multiple future mortality windows**
- **Evidence that narrow death-only windows are too rare**
- **Transition from mortality-only to composite deterioration**
- Strong integration of:
  - **Vitals**
  - **Labs**
  - **Diagnosis burden**
  - **Procedure burden**
  - **Disease-specific cohort analysis**
  - **Explainable per-patient risk attribution**
- Final framing as a **risk-ranking and triage support tool**, not just a mortality benchmark

This is **not just “run a model on MIMIC.”**  
It is a **complete applied deterioration-risk pipeline**.

## Literature alignment

The literature supports several of the directions this work converged toward:

- **Dynamic deterioration prediction in ICU populations** is a recognized need
- Broad **24h/48h deterioration windows** are often more practical than narrow event windows
- Early **static models** are useful, but **dynamic longitudinal models** can improve performance later

---

# 🌍 Real-World Usefulness

The most useful form of this project is **not**:

- a perfect death detector

The most useful form is:

## ✅ Explainable ICU Deterioration Risk Stratification

This can support:

- **High-risk ICU patient prioritization**
- **Clinician review queues**
- **Silent dashboard monitoring**
- **Interpretable triage support**
- **Cohort-specific monitoring for shock / respiratory burden**

That is much more useful than a narrow **death-only** model with low precision and recall.

---

# ⚠️ Limitations

- Rare **short-horizon death labels** remained difficult
- The first **composite endpoint** was too broad
- **Dynamic landmark modeling** was proposed but not fully completed
- **External validation** was not performed
- Composite label definitions still need refinement for deployment
- Current outputs are **research-grade**, not **bedside deployment-grade**
- Some model comparisons use different **target prevalences** and should not be compared naively

---

# 🚀 What Can Be Improved Next

## 1. Dynamic landmark modeling

Instead of a single **first-6-hour snapshot**, build repeated landmarks:

- **6h**
- **12h**
- **24h**
- **36h**

Dynamic ICU deterioration modeling is a known direction for improving clinical prediction.

## 2. Refine composite v2

Tighten the deterioration endpoint so it better reflects:

- **Severe hemodynamic instability**
- **Meaningful respiratory deterioration**
- **High-acuity escalation**

## 3. Validation-based threshold tuning

Threshold should be tuned on validation data based on the **actual clinical objective**, which is exactly what **scikit-learn** recommends.

## 4. Calibrated deployment-style scoring

Keep **probability calibration** and **threshold tuning** in the final pipeline for a real **risk-score interpretation**.

## 5. External or temporal validation

Validate the model across:

- a later time period
- a different cohort
- or another ICU population if available

## 6. Focused product direction

The strongest project angle right now is probably:

- **Shock / hypotension**

with **respiratory burden** as a major secondary signal.
