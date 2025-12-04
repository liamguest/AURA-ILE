# Binary Classification Model Performance

**Task**: Predict whether a census tract receives ANY disaster assistance (yes/no)

- Dataset: tract_storm_features.csv
- Train/Test Split: 80/20 (stratified random)
- Class distribution: 72.5% no claims, 27.5% has claims

| model         | phase    |   accuracy |   precision |    recall |       f1 |   auc_roc |
|:--------------|:---------|-----------:|------------:|----------:|---------:|----------:|
| knn           | baseline |   0.701058 |    0.40146  | 0.176282  | 0.244989 |  0.585998 |
| knn           | tuned    |   0.708113 |    0.421488 | 0.163462  | 0.235566 |  0.583854 |
| decision_tree | baseline |   0.632275 |    0.298851 | 0.25      | 0.272251 |  0.521715 |
| decision_tree | tuned    |   0.61552  |    0.360987 | 0.516026  | 0.424802 |  0.616233 |
| random_forest | baseline |   0.724868 |    0.5      | 0.125     | 0.2      |  0.622041 |
| random_forest | tuned    |   0.728395 |    0.541667 | 0.0833333 | 0.144444 |  0.640782 |
| bagging       | baseline |   0.72575  |    0.505747 | 0.141026  | 0.220551 |  0.626971 |
| bagging       | tuned    |   0.727513 |    0.517647 | 0.141026  | 0.221662 |  0.644155 |
