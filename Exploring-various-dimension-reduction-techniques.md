# water buffalo :water_buffalo:
### Feature Extraction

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

### Model and result
lightGBM new aggregations + projections (second best) 1.336 CV 1.39 LB 

### Pipeline diagram
![pipeline-solution-5](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/33d21b709a703d68b5d31d22db36b716a5b424be/santander_pipeline_5.png)