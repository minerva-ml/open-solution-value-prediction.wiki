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
* lightGBM new aggregations + projections (second best)  1.336 CV 1.39 LB 

![pipeline-solution-5](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/33d21b709a703d68b5d31d22db36b716a5b424be/santander_pipeline_5.png)

### Solution 6:
#### solution-3 git tag
1. Preprocessing:
2. Feature Extraction:
  
  * added more aggregations
```
        aggs = {'non_zero_mean': non_zero_values.mean(),
                'non_zero_std': non_zero_values.std(),
                'non_zero_max': non_zero_values.max(),
                'non_zero_min': non_zero_values.min(),
                'non_zero_sum': non_zero_values.sum(),
                'non_zero_skewness': skew(non_zero_values),
                'non_zero_kurtosis': kurtosis(non_zero_values),
                'non_zero_median': non_zero_values.median(),
                'non_zero_q1': np.percentile(non_zero_values, q=25),
                'non_zero_q3': np.percentile(non_zero_values, q=75),
                'non_zero_log_mean': np.log1p(non_zero_values).mean(),
                'non_zero_log_std': np.log1p(non_zero_values).std(),
                'non_zero_log_max': np.log1p(non_zero_values).max(),
                'non_zero_log_min': np.log1p(non_zero_values).min(),
                'non_zero_log_sum': np.log1p(non_zero_values).sum(),
                'non_zero_log_skewness': skew(np.log1p(non_zero_values)),
                'non_zero_log_kurtosis': kurtosis(np.log1p(non_zero_values)),
                'non_zero_log_median': np.log1p(non_zero_values).median(),
                'non_zero_log_q1': np.percentile(np.log1p(non_zero_values), q=25),
                'non_zero_log_q3': np.percentile(np.log1p(non_zero_values), q=75),
                'non_zero_count': non_zero_values.count(),
                'non_zero_fraction': non_zero_values.count() / row.count()
                }
``` 
   * added per bucket aggregations where the columns are divided into buckets and for each bucket the aggregations are calculated. This is parametrized with:
```yaml
  row_aggregations__bucket_nrs: "[1, 2]"
```
  For instance here aggregations are calculated for 1 bucket (the entire dataset) and for each of 2 buckets.

3. Model:
* Less leaves, no row sampling and more column sampling improved both local CV and public LB.
   My guess is that less complexity resulted in less overfitting

```yaml
# Light GBM
  lgbm_random_search_runs: 0
  lgbm__device: cpu # gpu cpu
  lgbm__boosting_type: gbdt
  lgbm__objective: rmse
  lgbm__metric: rmse
  lgbm__number_boosting_rounds: 10000
  lgbm__early_stopping_rounds: 1000
  lgbm__learning_rate: 0.001
  lgbm__num_leaves: 16
  lgbm__max_depth: -1
  lgbm__min_child_samples: 1
  lgbm__max_bin: 300
  lgbm__subsample: 1.0
  lgbm__subsample_freq: 1
  lgbm__colsample_bytree: 0.1
  lgbm__min_child_weight: 10
  lgbm__reg_lambda: 0.1
  lgbm__reg_alpha: 0.0
  lgbm__scale_pos_weight: 1
  lgbm__zero_as_missing: False
```

* lightGBM new aggregations + projections (second best)  1.333 CV 1.38 LB 

![pipeline-solution-6](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/8949a5020ffcf1399ce078d6f7d33c48505960b0/santander_pipeline_6.png)