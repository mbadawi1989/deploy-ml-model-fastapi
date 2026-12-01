# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

The model is a scikit-learn `RandomForestClassifier` (scikit-learn 1.7.2) with 100 trees, a maximum depth of 15, a minimum of 2 samples per leaf and `random_state=42`. It is a binary classifier that predicts whether a person earns more than $50K per year (`>50K`) or not (`<=50K`). Categorical features are one-hot encoded with a `OneHotEncoder` (unknown categories are ignored) and the label is encoded with a `LabelBinarizer`. The model, encoder and label binarizer are saved in `model/` as joblib files. The model was trained in December 2026 as part of the Udacity Machine Learning DevOps Engineer program.

## Intended Use

The model is intended for educational use: it demonstrates how to train, test, serve and continuously deploy a machine learning model with FastAPI. It can be used to explore how census attributes relate to income bands. It is not intended for any real decision about individuals, such as hiring, lending, insurance or eligibility for benefits.

## Training Data

The data is the Census Income ("Adult") dataset from the UCI Machine Learning Repository, extracted from the 1994 US Census database. It contains 32,561 rows with 14 features (6 numeric and 8 categorical) and the `salary` label, of which about 24% of rows are `>50K` and 76% are `<=50K`. Leading spaces after each comma in the raw CSV were removed; the column names were not changed. A stratified random 80% of the rows (26,048 rows, `random_state=42`) was used for training.

## Evaluation Data

The remaining stratified 20% of the rows (6,513 rows) was held out as the test set. It was processed with the encoder and label binarizer fitted on the training data.

## Metrics

The model is evaluated with precision, recall and F1 score (F-beta with beta = 1) for the positive class `>50K`. On the held-out test set the model achieves a precision of 0.8009, a recall of 0.5874 and an F1 score of 0.6777.

Performance was also measured on slices of the test set for every value of every categorical feature, and the full output is in `slice_output.txt`. For example, the F1 score is 0.6830 for men and 0.6460 for women, and 0.6836 for White people compared with 0.5946 for Black people and 0.4615 for American Indian or Eskimo people.

## Ethical Considerations

The dataset contains sensitive attributes such as race, sex, marital status and native country, and the model uses them as inputs. The slice metrics show that recall differs between groups, which means that people with high income in some groups are more often misclassified as low income. The data reflects the social and economic conditions of 1994 and may encode historical biases, so predictions should not be used to make or justify decisions about real people.

## Caveats and Recommendations

The data is more than 30 years old and income thresholds have not been adjusted for inflation, so the model does not represent today's population. Several slices contain very few samples (for example `workclass=Without-pay` has only one test row), so their metrics are not reliable. The model favours precision over recall; if missing high earners matters, the decision threshold should be tuned or class weights should be used. Before any further use, a fairness audit (for example with Aequitas) and hyperparameter tuning with cross-validation are recommended.
