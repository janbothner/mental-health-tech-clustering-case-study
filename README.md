# Mental Health Tech Clustering Case Study

This repository contains the Python code used for the case study in the course
**Machine Learning – Unsupervised Learning and Feature Engineering (DLBDSMLUSL01)**.

The analysis is based on the **OSMI Mental Health in Tech Survey 2016** and focuses on
identifying interpretable response patterns related to perceived workplace support,
openness, and safety around mental health.

## Data source

The dataset is **not included** in this repository.

Download the 2016 CSV file from:

https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016

Place the file in the `data/` directory and rename it to:

`mental-heath-in-tech-2016_20161114.csv`

Expected path:

`data/mental-heath-in-tech-2016_20161114.csv`

## Analysis workflow

The code reproduces the main analysis used in the case study:

1. Load the OSMI 2016 survey data.
2. Restrict the main analysis to non-self-employed respondents.
3. Select twelve current employer-related survey questions.
4. Preserve the structurally missing response in Q06 as a separate category.
5. Apply full one-hot encoding.
6. Compare preprocessing variants and use PCA without additional standardization.
7. Retain 15 principal components, explaining about 80.09% of the variance.
8. Evaluate k-means solutions for `k = 2` to `k = 10` using WSS and silhouette score.
9. Use the interpretable three-cluster solution (`k = 3`).
10. Compare k-means with Gaussian Mixture Models and hierarchical clustering.
11. Profile the final clusters using the original survey responses and selected variables
    that were not used for clustering.
12. Generate the figures used in the case study.

## Final cluster interpretation

The three clusters are interpreted as:

- **Critical perception**
- **Supportive perception**
- **Uncertain/ambivalent perception**

The labels describe response patterns regarding the perceived workplace environment.
They are not diagnoses and should not be used for individual employee decisions.

## Files

- `mental_health_clustering.py` – complete reproducible Python analysis
- `mental_health_clustering.ipynb` – notebook version of the same workflow
- `requirements.txt` – required Python packages
- `data/README.md` – instructions for placing the dataset
- `figures/` – generated output figures after running the analysis

## Run the analysis

Create a virtual environment if desired, then install the requirements:

```bash
pip install -r requirements.txt
```

Run:

```bash
python mental_health_clustering.py
```

The figures will be saved in the `figures/` directory.

The main analysis runs by default. The optional GMM, hierarchical-clustering, and preprocessing-sensitivity checks can be enabled by setting `RUN_EXTENDED_CHECKS = True` near the top of `mental_health_clustering.py`.

## Reproducibility

The final k-means model uses:

- `random_state=42`
- `n_init=50`
- PCA with 15 components
- no additional standardization after one-hot encoding

These settings reproduce the cluster solution documented in the case study.

## Notes

The repository contains only the analysis code. It does not contain IU examination tasks,
IU course materials, or the OSMI dataset itself.
