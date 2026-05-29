# Food Distribution Logistics Predictive Machine Learning Platform

This repository houses an end-to-end machine learning optimization platform designed to analyze, segment, and predict food delivery operational efficiency. Using a dataset consisting of distribution order transactions, the project combines unsupervised K-Means clustering with supervised Random Forest regression and classification architectures to estimate transit timelines and mitigate late delivery risks. This project was developed as a university research project and achieved a first-class grade.

## Structural Overview

Logistics management struggles with multi-variable variance stemming from driver profiles, environmental characteristics, and spatial barriers. This project resolves these bottlenecks through a modular pipeline structure:

* **Unsupervised Segmentation:** Implements K-Means algorithms to isolate and categorize distinct delivery profiles using driver performance parameters and path scales.
* **Continuous Temporal Regression:** Leverages Random Forest Regression to compute localized travel durations based on dynamic categorical and environmental variables.
* **Risk Classification:** Employs Random Forest Classification to proactively flag high-probability transit delays using feature-weighted confusion matrices.

## Core Repository Structure

* **main.py:** The primary entry workspace managing pipeline initialization, configuration execution, and terminal logging outputs.
* **data_loader.py:** Manages missing index imputations, feature parsing, categorical transformations, and continuous standard feature scaling steps.
* **clustering_analysis.py:** Determines optimized structural cluster counts and handles localized driver profile tracking parameters.
* **predictive_modelling.py:** Configures and trains predictive ensemble tree structures, exporting classification matrix arrays.

## Requirements

The platform requires Python 3 and the following dependencies:

* **numpy** (matrix operations)
* **pandas** (structured dataframe compilation)
* **scikit-learn** (unsupervised grouping and predictive algorithms)
* **matplotlib / seaborn** (matrix visualization export engines)

## Execution

To launch the local processing pipeline hub, verify your data paths and run the entry file via your terminal window:

```bash
python main.py
