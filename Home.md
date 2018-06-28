## [Home](Home)

## Write-up
### Solution 1: 
Validation:
5-fold CV with folds generated via custom:

```python
class KFoldByTargetValue(BaseCrossValidator):
    def __init__(self, n_splits=3, shuffle=False, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _iter_test_indices(self, X, y=None, groups=None):
        n_samples = X.shape[0]
        indices = np.arange(n_samples)

        sorted_idx_vals = sorted(zip(indices, X), key=lambda x: x[1])
        indices = [idx for idx, val in sorted_idx_vals]

        for split_start in range(self.n_splits):
            split_indeces = indices[split_start::self.n_splits]
            yield split_indeces

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_split
```
where data is sorted by target value and then observations are put to seperate folds one by one.
It is implemented in the `src/utils.py`

1. Preprocessing:
* drop constant columns
* drop duplicate columns
* drop columns where zero over % of time
2. Feature Extraction:
* as is
3. Model:
* lightGBM raw 1.39 CV 1.43 Public LB
* zero treated as missing

![pipeline-solution-1](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/3d78ce018dd1c22d3eef5a9eac3ec6ad2f6c541f/santander_solution_1_pipeline.png)

### Solution 2: 
1. Preprocessing:
2. Feature Extraction:
* is_missing dummy table
3. Model:
* lightGBM is_missing 1.6 CV 1.77 Public LB

![pipeline-solution-2](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/3d78ce018dd1c22d3eef5a9eac3ec6ad2f6c541f/santander_solution_2_pipeline.png)

### Solution 3: 
1. Preprocessing:
2. Feature Extraction:
* row aggregation features mean/max/min//std/count_non_zero/fraction_non_zero
3. Model:
* lightGBM agg 1.36 CV 1.48 LB
* lightGBM raw + agg  1.35 CV 1.41 LB 

![pipeline-solution-3](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/3d78ce018dd1c22d3eef5a9eac3ec6ad2f6c541f/santander_solution_3_pipeline.png)

### Solution 4: 
1. Preprocessing:
2. Feature Extraction:

* truncated svd projection 

```yaml
  truncated_svd__n_components: 50
  truncated_svd__n_iter: 10
```

* pca projection

```yaml
  pca__n_components: 100
```

* fast ica projection

```yaml
fast_ica__n_components: 15
```

* factor analysis

```yaml
  factor_analysis__n_components: 50
```

* gaussian random projection

```yaml
  gaussian_random_projection__n_components: 50
  gaussian_projection__eps: 0.1
```

**Note** as it turns out the `eps` parameter doesn't matter (tried 0.01,0.1,1.0) with exact same results

* sparse random projection

```yaml
  sparse_random_projection__n_components: 50
```

3. Model:
* lightGBM truncated svd 1.56 CV 
* lightGBM pca 1.55 CV 
* lightGBM fast ica 1.57 CV 
* lightGBM factor analysis 1.51 CV 
* lightGBM gaussian random projection 1.63 CV 
* lightGBM sparse random projection  1.47 CV 
* lightGBM projections (all) 1.47 CV 
* lightGBM projections best (sparse random projection + factor analysis + truncated svd + fast-ica) 1.448 CV 
* lightGBM projections second best (sparse random projection) 1.452 CV 
* lightGBM raw + projections (second best)  1.393 CV 
* lightGBM projections (second best) + aggregations 1.345 CV 
* lightGBM raw + projections (second best) + aggregations 1.3416 CV 1.41 CV

![pipeline-solution-4](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/3d78ce018dd1c22d3eef5a9eac3ec6ad2f6c541f/santander_solution_4_pipeline.png)

### Solution 4: 
1. Preprocessing:
2. Feature Extraction:

* factor analysis

```yaml
  factor_analysis__n_components: 50
```

* sparse random projection

```yaml
  sparse_random_projection__n_components: 50
```
* more row-wise aggregations

```python
def aggregate_row(row):
    non_zero_values = row.iloc[row.nonzero()]
    aggs = {'non_zero_mean': non_zero_values.mean(),
            'non_zero_max': non_zero_values.max(),
            'non_zero_min': non_zero_values.min(),
            'non_zero_std': non_zero_values.std(),
            'non_zero_sum': non_zero_values.sum(),
            'non_zero_count': non_zero_values.count(),
            'non_zero_fraction': non_zero_values.count() / row.count()
            }
    return pd.Series(aggs)
```

* **not** using raw features

3. Model:
* lightGBM new aggregations + projections (second best)  1.33 CV 1.39 LB 

![pipeline-solution-5](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/33d21b709a703d68b5d31d22db36b716a5b424be/santander_pipeline_5.png)

# TODO

- [ ] is_missing + aggregations + projections
- [ ] grid search lgb
