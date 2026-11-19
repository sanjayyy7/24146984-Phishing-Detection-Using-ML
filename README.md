# Simplified phishing detection project

Copy your original `datasets` folder here. Use the same Python environment and dataset files as before. Run `python main.py` (or `python main.py --dataset phiusiil`). Outputs go to `results/`.

## Mentor guide
Open the named file and search the function or PNG filename.

| Question | File | Function | Diagrams |
|---|---|---|---|
| RQ1 | rq1_training_size.py | rq1 | rq1_recall.png, rq1_f1.png, rq1_training_time.png |
| RQ2 | rq2_class_imbalance.py | rq2 | rq2_recall.png, rq2_fpr.png, rq2_f1.png |
| RQ3 | rq3_cross_validation.py | rq3 | rq3_fold_recall.png, rq3_fold_f1.png |
| RQ4 | rq4_missed_phishing.py | rq4_false_negative_features | rq4_url_feature_fnr.png (PhiUSIIL only) |
| Confusion matrix | evaluation.py | save_confusion_matrix | confusion_matrix_MODEL.png |
| Feature importance | final_evaluation.py | save_feature_importance | permutation_importance.png |

RQ1: show the fraction loop and evaluate call. RQ2: show the fraction and repeat loops. RQ3: show the five-fold splitter. RQ4: show `missed = positive & (predicted == 0)` and the pairwise comparison. The common graph function is `save_plot` in evaluation.py.

## Preservation and limitations
Based on your latest Pasted markdown(3).md, restored from Markdown formatting. All original function ASTs are unchanged; only file layout, imports and comments differ. The latest code uses RQ1 fractions 10/25/50/75/100 and RQ2 fractions 50/30/10, not 25 in RQ2. No percentages were changed. All original supplementary functionality is retained. Real datasets were not available for an end-to-end rerun. Timing and paths may differ; use the same library versions and compare performance CSVs against a run of the exact same original code.
