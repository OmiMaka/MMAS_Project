## Table 1 - balanced top-1 (%), template anchors

| encoder | dataset | cosine | WO+P | gain |
|---|---|---|---|---|
| imagebind | synthetic | 60.7 | 99.9 | +39.2 |

## Table 2 - imbalance, top-1 (%) [mean recall]

**synthetic / imagebind**

| method | balanced | 10x | 50x |
|---|---|---|---|
| cosine (T) | 60.7 [60.7] | 61.5 [61.5] | 61.4 [60.2] |
| WO+P (T) | 99.9 [99.9] | 76.4 [85.7] | 58.7 [72.6] |
| PA-WO+P (T) | 99.3 [99.3] | 97.8 [98.2] | 88.2 [87.3] |
| EM-WO+P (T) | 96.0 [96.0] | 92.0 [93.1] | 87.7 [84.4] |
| EM-WO+P (T+D) | 97.7 [97.7] | 95.9 [96.8] | 91.1 [89.7] |
| policy (auto) | 100.0 [100.0] | 95.9 [96.8] | 91.1 [89.7] |

