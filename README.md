# Investigating the Curse of Dimensionality

A comparative study of how increasing irrelevant feature
dimensionality affects the predictive performance, robustness
and computational efficiency of four machine learning algorithms.

## Project Overview

This experiment investigates whether increasing the number
of features without introducing additional predictive
information affects classification performance.

## Technical Report

[When More Features Hurt: A Comparative Study of Classifier Robustness under Increasing Dimensionality](report/When_More_Features_Hurt_Final.pdf)

## Experimental Setup

- 2,000 synthetic observations
- 5 informative features
- Up to 995 irrelevant Gaussian noise features
- 8 experimental dimensionalities
- 80:20 stratified train-test split
- 5 reproducible trials
- 160 model evaluations

### Models

- K-Nearest Neighbours (KNN)
- Logistic Regression (LR)
- Decision Tree (DT)
- Random Forest (RF)

### Evaluation Metrics

- Mean classification accuracy
- Sample standard deviation
- Accuracy loss relative to baseline
- Median fitting and prediction times
- Relative distance contrast

## Results

| Model | 5 Features | 1000 Features | Accuracy Loss (pp) |
|---|---:|---:|---:|
| KNN | 93.95% | 53.60% | 40.35 |
| Logistic Regression | 80.95% | 65.35% | 15.60 |
| Decision Tree | 88.25% | 80.85% | 7.40 |
| Random Forest | 93.25% | 77.80% | 15.45 |

Decision Tree demonstrated the greatest robustness under
the experimental conditions, while KNN experienced the
largest reduction in classification accuracy.

### Classification Accuracy

![Classification Accuracy](figures/accuracy.png)

### Model Robustness

![Model Robustness](figures/robustness.png)

### Computational Efficiency

[View fitting time](figures/fit_time.png) |
[View prediction time](figures/prediction_time.png)

### Distance Concentration

![Distance Concentration](figures/distance_concentration.png)

The reduction in relative distance contrast provides a
possible explanation for the deterioration of KNN's
predictive performance.

## Project Structure

```text
Curse-of-dimensionality_experiment/
├── src/
│   ├── data_generator.py
│   ├── models.py
│   ├── benchmark.py
│   └── analysis.py
├── results/
├── figures/
├── report/
├── requirements.txt
└── README.md
```

## Reproducing the Experiment

Clone the repository:

```bash
git clone https://github.com/praval2006/Curse-of-dimensionality_experiment.git
cd Curse-of-dimensionality_experiment
```

Create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the benchmark and statistical analysis:

```bash
python src/benchmark.py
python src/analysis.py
```

## Technical Report

[Read the complete technical report](report/curse_of_dimensionality_report.pdf)

## Limitations

The experiment uses synthetic data, a fixed sample size,
fixed model configurations and five trials. The findings
may not generalise to all real-world datasets.

## Author

Praval Pratik Nanda  
Bachelor of Advanced Computing  
The University of Sydney
