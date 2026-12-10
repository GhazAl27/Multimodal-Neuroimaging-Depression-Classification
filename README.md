# Multimodal Neuroimaging Depression Classification

## Overview

This repository contains the Python implementation of a multimodal neuroimaging framework for the classification of major depressive disorder (MDD), dysthymia, and healthy controls using structural MRI and resting-state functional connectivity features.

The analysis integrates morphometric features extracted using FreeSurfer and ROI-to-ROI functional connectivity features obtained using the CONN toolbox.

## Dataset

Data were obtained from the publicly available Transdiagnostic Connectome Project (TCP).

- OpenNeuro accession: ds005237
- Dataset version: 1.0.6
- Dataset URL: https://openneuro.org/datasets/ds005237/versions/1.0.6

The final analytic sample consisted of 62 participants:

- Major depressive disorder: 27
- Dysthymia: 8
- Healthy controls: 27

The multimodal feature matrix comprised 364 imaging features, including 336 structural MRI features and 28 functional connectivity features derived from the default mode network (DMN) and frontoparietal network (FPN).

## Methodological Framework

The analysis includes:

- Correlation-based greedy reduction of healthy controls
- Outlier detection using Isolation Forest
- Feature standardization
- Synthetic minority-class oversampling
- Sequential forward selection (SFS)
- Multiclass logistic regression
- Stratified five-fold cross-validation
- Classification performance evaluation
- Feature selection stability analysis
- Results visualization

Four augmentation conditions were evaluated: no augmentation, SMOTE, Borderline-SMOTE, and ADASYN.

Sample reduction and outlier detection were performed before outer cross-validation. Standardization and oversampling were performed within each outer training fold before internal feature selection.

## Classification Performance

| Augmentation strategy | Mean macro-F1 | SD |
|---|---:|---:|
| No augmentation | 0.353 | 0.132 |
| SMOTE | 0.330 | 0.154 |
| Borderline-SMOTE (70%) | 0.336 | 0.052 |
| ADASYN (70%) | 0.487 | 0.128 |

ADASYN yielded the highest observed mean macro-F1 score among the evaluated augmentation strategies.

## Software Requirements

The analyses were conducted using Python 3.13.3 with the following library versions:

- NumPy 2.2.4
- pandas 2.2.3
- scikit-learn 1.6.1
- imbalanced-learn 0.14.0
- Matplotlib 3.10.1
- openpyxl 3.1.5

## Usage

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

Run the classification pipeline:

```bash
python Multimodal_MRI_Depression_Classification.py --input final_data_both.xlsx --output results
```

The input workbook must contain the original 67-participant multimodal feature matrix after healthy-control reduction and before outlier exclusion, preserving the original participant and feature order.

The optional healthy-control reduction procedure can be executed using the `--healthy-input` argument. Its output is saved separately and is not automatically merged into the classification input workbook.

The script generates classification reports, cross-validation performance summaries, selected-feature tables, and publication figures.

## Data Availability

The original neuroimaging dataset is publicly available through OpenNeuro. The derived participant-level feature matrix is not included in this repository.

## Code Availability

The Python implementation of the final classification analysis is provided in this repository to support methodological transparency and reproducibility.
