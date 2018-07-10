# dromedary camel :dromedary_camel:
### Features
Recipe for row aggregations is simple: take single row from the dataset and calculate several summary statistics of that row, for example: mean, max, min, std, count_non_zero, fraction_non_zero. These aggregations are implemented in the [feature_extraction.py:L111](https://github.com/neptune-ml/open-solution-value-prediction/blob/solution-3/src/feature_extraction.py#L111).

In the future solution we will add much more aggregations.

### Model
LightGBM with our [steppy-style wrapper](https://github.com/neptune-ml/open-solution-value-prediction/blob/master/src/models.py#L15).

### Results
* lightGBM on row aggregations data: `1.36 CV` and `1.48 LB`
* lightGBM with both raw features and row aggregations: `1.35 CV` and `1.41 LB` :trophy:

Combined raw features with row aggregations led us to the great increase in the both CV and LB results.

### Pipeline diagram
![pipeline-solution-3](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/3d78ce018dd1c22d3eef5a9eac3ec6ad2f6c541f/santander_solution_3_pipeline.png)