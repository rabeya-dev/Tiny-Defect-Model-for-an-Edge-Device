# Tiny-Defect-Model-for-an-Edge-Device

# Edge Defect Model (Task 6)

Roll-grouped cloth defect classification and 8-bit TFLite quantization workflow built for the **Torodo by Workora** AI & Machine Learning certification track

## Overview
- **Goal:** Split patches by `roll_id` without leakage, train a compact Keras CNN, inspect errors and confusion matrix, quantize to INT8 TFLite, compare size/accuracy against `box_limits.md`, test on unseen camera patches, and document a model card.
- **Environment:** Google Colab / Python (`tensorflow`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`).
- **Deliverable:** Notebook with sample grids, quantization comparison, new-camera evaluation, and model card.

## Repository Structure
```text
edge-defect-model/
├── edge_defect_model.ipynb            # Notebook with CNN training, TFLite check, and model card
├── README.md                          # Documentation and run guide
└── .gitignore                         # Ignores caches, venvs, zips, and kits
