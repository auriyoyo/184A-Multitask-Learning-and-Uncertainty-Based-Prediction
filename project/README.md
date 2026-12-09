
# Multitask Learning and Uncertainty-Based Prediction for Atrial Fibrillation (AF) Detection in ECG Signals

In order to to run the full suite, you will need to download the Noise-Holter databse from https://physionet.org/content/noise-holter-database/1.0.0/ and store it in a folder called DATA. Rename the unzipped file to noise-holter-database-1.0.0. Components must be run in the order listed, as they require locally saved data that can't be uploaded to the repo due to size limits.

## dataset_exploration.ipynb
Exploring the Noise-Holter database, creates visualizations of the kinds of data stored and summary statistics

## preprocessing.ipynb
Runs the pre-processing pipeline that cleans all the signal data and stores its metadata, splits data into train/test/validation

## processed folder
Contains saved csv files and json from pre-processing, holds configuration details, metadata, missing records

## experimental
Contains deprecated files used to experimentally determine which size of window we should use

## model.py
Contains the baseline code for the residual block, feature extractor, basic classifier, and multi-task models.

## baseline_data.ipynb
Training and evaluation for the basic classifier model

## best_windows.pt
Saved model state for the validated best basic classifier

## signal_quality.ipynb
Training and evaluation for the multi-task model

## best_multitask.pt
Saved model state for the validated best multi-task model

## uncertainty.ipynb
Training and evaluation for the uncertainty-based rejection model (built off of basic classifer)

## combined.ipynb
Training and evaluation for final, combined model (multi-task and uncertainty-based rejection)

## comparison_plots.ipynb
Code to create visualizations comparing the evaluation metrics for each of the models

