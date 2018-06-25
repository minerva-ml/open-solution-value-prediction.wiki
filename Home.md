## [Home](Home)

## Write-up
### Solution 1: 
1. Preprocessing:
* drop constant columns
* drop duplicate columns
* drop columns where zero over % of time
2. Feature Extraction:
* as is
3. Model:
* lightGBM raw 1.39 CV 1.43 Public LB
* zero treated as missing

### Solution 2: 
1. Preprocessing:
2. Feature Extraction:
* is_missing dummy table
3. Model:
* lightGBM is_missing 1.6 CV 1.77 Public LB

### Solution 3: 
1. Preprocessing:
2. Feature Extraction:
* row aggregation features mean/max/min//std/count_non_zero/fraction_non_zero
3. Model:
* lightGBM agg 1.35 CV 1.48 LB
* lightGBM raw + agg  1.44 CV 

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
* lightGBM projections  CV 
* lightGBM raw + projections  CV 
* lightGBM raw + projections + aggregations CV 

