```
# Squeezer Clustering

A faithful Python implementation of the **Squeezer** algorithm for clustering
categorical data.

The implementation follows the algorithm described in Figures 1–4 and
Definitions 1–6 of:

> Zengyou He, Xiaofei Xu, and Shengchun Deng,  
> *Squeezer: An Efficient Algorithm for Clustering Categorical Data*,  
> Journal of Computer Science and Technology, 17, 611–624, 2002.  
> DOI: `10.1007/BF02948829`

## Features

- single-pass clustering of categorical data;
- support for `pandas.DataFrame`, `pandas.Series`, and `numpy.ndarray`;
- incremental processing with `partial_fit`;
- NumPy cluster labels and pandas label output;
- cluster summaries based on per-attribute value frequencies;
- optional marking of explicitly small clusters as outliers.

## Requirements

- Python 3.10+
- NumPy
- pandas

Install the dependencies:

```bash
pip install numpy pandas
```

## Usage with pandas

```python
import pandas as pd

from squeezer import Squeezer

df = pd.read_csv("agaricus-lepiota.csv", sep=";")

true_class = df.pop("class")

for column in df.columns:
    mode = df[column].mode(dropna=True)
    if not mode.empty:
        df[column] = df[column].fillna(mode.iloc[0])

model = Squeezer(threshold=1.0)
labels = model.fit_predict(df)

print(labels)
print(model.n_clusters_)
```

The DataFrame index is used as the tuple identifier.

## Usage with NumPy

```python
import numpy as np

from squeezer import Squeezer

data = np.array(
    [
        ["red", "circle"],
        ["red", "square"],
        ["blue", "circle"],
    ]
)

model = Squeezer(threshold=1.0)
labels = model.fit_predict(data)
```

## Comparing detected clusters with true classes

```python
cluster_summary = pd.crosstab(
    index=pd.Series(labels, name="detected_label"),
    columns=pd.Series(true_class.to_numpy(), name="true_class"),
)

print(cluster_summary)
```

## Important notes

Squeezer processes observations once and in input order, so changing the row
order may change the resulting clusters.

For a dataset with `m` attributes, the similarity threshold uses the range
`[0, m]`. The similarity is not normalized to `[0, 1]`.

The original publication does not define a numeric cutoff for an
“extremely small” cluster. Therefore, this implementation removes no clusters
automatically. A cutoff must be supplied explicitly to
`labels_with_outliers`.

Missing values are treated as ordinary categorical values. Replace them with
a consistent category before fitting when necessary.

```

```
