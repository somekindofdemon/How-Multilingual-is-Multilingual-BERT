# 5x5 cross-lingual PoS accuracy matrix

train_cap=2000, seed=42, identical hyperparameters across languages.

Rows = training language, columns = test language. Diagonal is in-language accuracy.

| train \ test | fr | en | zh | ko | ar |
|---|---|---|---|---|---|
| **fr** | **0.9872** | 0.8492 | 0.6475 | 0.6140 | 0.6716 |
| **en** | 0.8798 | **0.9713** | 0.6483 | 0.5977 | 0.5036 |
| **zh** | 0.6804 | 0.6488 | **0.9520** | 0.5767 | 0.4497 |
| **ko** | 0.5516 | 0.5687 | 0.6282 | **0.9263** | 0.5003 |
| **ar** | 0.6364 | 0.5897 | 0.5077 | 0.4658 | **0.9521** |
