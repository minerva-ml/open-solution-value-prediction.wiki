# beetle :beetle:
### Features
are binary:
* `1` if feature value is zero, and
* `0` otherwise.
### Model
is lightGBM
* 1.6 CV
* 1.77 Public LB

### Observation
Surprisingly this model has decent results. Our take on it is that 0 are quite important here.

### Pipeline diagram
`dummies_missing` is Step that implements binarization (shown below). Implementation in the [data_cleaning.py:L78](https://github.com/neptune-ml/open-solution-value-prediction/blob/solution-2/src/data_cleaning.py#L78).
```python
class DummiesMissing(BaseTransformer):
    def __init__(self, missing_value=0):
        self.missing_value = missing_value

    def transform(self, X, **kwargs):
        missing_mask = np.where(X.values == self.missing_value, True, False)
        missing_columns = ['{}_is_missing'.format(col) for col in X.columns]
        X_is_missing = pd.DataFrame(missing_mask.astype(int), columns=missing_columns)
        return {'categorical_features': X_is_missing}
```

![pipeline-solution-2](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/3d78ce018dd1c22d3eef5a9eac3ec6ad2f6c541f/santander_solution_2_pipeline.png)