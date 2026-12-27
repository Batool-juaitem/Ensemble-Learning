# Multi-class Ensemble Learning with 5 Optimizers

## 1. Overview
This project predicts a student's academic outcome using three classifiers. Each classifier is trained with five optimizers (3 x 5 = 15 experiments), and the best version of each is combined by hard voting.

## 2. Dataset
[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) (UCI)

- 4424 students, 36 features (academic, demographic, socio-economic)
- Target: 3 classes, imbalanced

| Class | Samples |
|---|---|
| Graduate | 2209 |
| Dropout | 1421 |
| Enrolled | 794 |

## 3. Preprocessing
1. Label encoding of the target.
2. Stratified split: 70% train, 10% validation, 20% test (seed 42).
3. Standardization with `StandardScaler`, fitted on the training set only to avoid data leakage.

## 4. Models
Written from scratch in NumPy with L2 regularization (0.001).

| Model | Loss | Type |
|---|---|---|
| Softmax Regression | Cross-entropy | Linear |
| Linear SVM | Crammer-Singer hinge loss | Linear |
| Neural Network (32 ReLU units) | Cross-entropy | Non-linear |

## 5. Optimizers
| Optimizer | Batch size | Learning rate | Epochs | Momentum |
|---|---|---|---|---|
| GD | Full training set | 0.1 | 300 | 0.9 |
| SGD | 1 | 0.001 | 30 | 0.9 |
| Mini-batch GD | 32 | 0.01 | 60 | 0.9 |
| RMSProp | 32 | 0.001 | 60 | 0.9 |
| Adam | 32 | 0.003 | 60 | Built in (beta1 = 0.9, beta2 = 0.999) |

## 6. Ensemble: Hard Voting
For each model, the optimizer with the best validation macro F1 is selected. The three selected models vote on every test sample, and the majority wins. If all three disagree, the model with the best validation F1 decides.

## 7. Notebooks
| Notebook | Content |
|---|---|
| 01-data-preprocessing | Exploration, split, scaling |
| 02-gd | GD on the 3 models |
| 03-sgd | SGD on the 3 models |
| 04-mini-batch | Mini-batch GD on the 3 models |
| 05-rmsprop | RMSProp on the 3 models |
| 06-adam | Adam on the 3 models |
| 07-softmax-comparison | 5 optimizers on Softmax |
| 08-svm-comparison | 5 optimizers on SVM |
| 09-neural-net-comparison | 5 optimizers on the Neural Network |
| 10-voting-ensemble | All experiments, voting, final evaluation |

Each notebook runs on its own.


## 8. Evaluation
Accuracy, macro F1, classification report, confusion matrix and training loss curves.

## 9. Limitations and Future Work
- Hyperparameters were set manually and not tuned systematically.
- Class imbalance is not handled (class weights could be added).
- Results come from a single split (cross-validation would be more reliable).
- Soft voting and stacking could be compared with hard voting.
