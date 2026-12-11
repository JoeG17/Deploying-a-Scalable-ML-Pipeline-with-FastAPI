# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model is a binary classifier that predicts whether a person earns more than $50K per year based on demographic and employment attributes from the U.S. Census. It is a scikit-learn (version 1.5.1) `RandomForestClassifier` with 100 trees, a maximum tree depth of 15 and `random_state=42` so that results are reproducible. Categorical features are one-hot encoded with a `OneHotEncoder` (unknown categories are ignored) and the salary label is binarized with a `LabelBinarizer`. The trained model and the encoder are saved as `model/model.pkl` and `model/encoder.pkl`. The model was developed as part of the Udacity / WGU D501 "Deploying a Scalable ML Pipeline with FastAPI" project in December 2026.

## Intended Use

The model is intended for educational use, to demonstrate how to build, test and serve a machine learning pipeline with continuous integration and a REST API built with FastAPI. It can be used to explore how census attributes relate to income at a group level. It is not intended for making decisions about real individuals, such as hiring, lending, insurance or housing decisions.

## Training Data

The data is the UCI Census Income ("Adult") dataset, extracted from the 1994 U.S. Census database (https://archive.ics.uci.edu/dataset/20/census+income). The cleaned file `data/census.csv` has 32,561 rows and 15 columns: six numeric features (age, fnlgt, education-num, capital-gain, capital-loss, hours-per-week), eight categorical features (workclass, education, marital-status, occupation, relationship, race, sex, native-country) and the label `salary` (`<=50K` or `>50K`). The classes are imbalanced, with about 76% of people earning `<=50K` and about 24% earning `>50K`. Missing values in the original data appear as the category `?` and were kept as their own category. The data was split with a stratified 80/20 train-test split (`random_state=42`), so the training set has 26,048 rows.

## Evaluation Data

The evaluation data is the remaining 20% of the dataset, which is 6,513 rows that the model never saw during training. It was processed with the encoder and label binarizer that were fitted on the training data. Because the split is stratified on salary, the test set has the same class balance as the full dataset.

## Metrics

The model is evaluated with precision, recall and F1 score for the positive class (`>50K`). Precision is the share of people predicted to earn `>50K` who really do, recall is the share of people who earn `>50K` that the model finds, and F1 is the harmonic mean of the two.

On the test set the model achieved a precision of 0.7932, a recall of 0.5918 and an F1 score of 0.6779.

The same metrics were also computed on slices of the test data for every value of every categorical feature, and the full results are in `slice_output.txt`. For example, the F1 score is 0.6806 for men (4,355 rows) and 0.6617 for women (2,158 rows). By race, the F1 score is 0.6818 for White (5,533 rows), 0.6275 for Black (662 rows), 0.6602 for Asian-Pac-Islander (200 rows) and 0.4615 for Amer-Indian-Eskimo (73 rows). Slices with very few rows, such as `workclass: Never-worked` with a single row, give metrics that are not reliable.

## Ethical Considerations

The dataset contains sensitive attributes such as race, sex, marital status and native country, and the model uses them as features. The slice results show that performance is not the same for every group, with lower recall for women and for several racial minority groups, so the model could reinforce existing inequalities if it were used to make decisions about people. The data is from 1994, so it reflects the economic and social conditions of that time, and the $50K threshold has not been adjusted for inflation. The model should not be used for any decision that affects real people.

## Caveats and Recommendations

The model's recall of 0.5918 means it misses about 40% of people who earn more than $50K, partly because of the class imbalance. Using class weights, tuning the decision threshold or tuning the hyperparameters with cross-validation could improve recall. Some categories have very few examples, so their slice metrics should be read with caution, and a larger or more recent dataset would make the model more representative. Fairness should be checked with dedicated tools before any real-world use, and the model should be retrained and re-evaluated whenever the data changes.
