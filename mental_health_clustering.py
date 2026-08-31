from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "mental-heath-in-tech-2016_20161114.csv"
FIGURE_DIR = ROOT / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
# Set to True to additionally run GMM, hierarchical clustering, and the
# preprocessing sensitivity analysis. These checks take longer.
RUN_EXTENDED_CHECKS = False


def load_and_prepare_core_data():
    """Load the survey, select employees, and prepare Q05-Q16."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}\n"
            "Download the OSMI 2016 CSV from Kaggle and place it in the data/ folder."
        )

    df = pd.read_csv(DATA_PATH)

    # Q01: self-employed? 0 = no, 1 = yes.
    employees = df[df.iloc[:, 0] == 0].copy()

    # Q05-Q16: current employer-related mental-health questions.
    core_cols = df.columns[4:16].tolist()
    core = employees[core_cols].copy()

    # Q06 has structurally missing responses. Keep them as a separate category.
    core.iloc[:, 1] = core.iloc[:, 1].fillna("Not applicable / no answer")

    core.columns = [f"Q{i:02d}" for i in range(5, 17)]

    # Full one-hot encoding. All categories are retained.
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X = encoder.fit_transform(core)

    return df, employees, core, X, encoder


def create_pca_figure(X):
    pca_full = PCA()
    pca_full.fit(X)

    cumulative = np.cumsum(pca_full.explained_variance_ratio_)

    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, 29), cumulative[:28] * 100, marker="o")
    plt.axhline(80, linestyle="--")
    plt.axvline(15, linestyle="--")
    plt.xlabel("Number of principal components")
    plt.ylabel("Cumulative explained variance (%)")
    plt.title("Cumulative Explained Variance of the Final PCA")
    plt.xticks(np.arange(1, 29, 2))
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "Figure_1_Cumulative_Explained_Variance_EN.png",
                dpi=220, bbox_inches="tight")
    plt.close()

    return cumulative


def evaluate_kmeans(X_pca):
    rows = []

    for k in range(2, 11):
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=50
        )
        labels = model.fit_predict(X_pca)

        rows.append({
            "k": k,
            "WSS": model.inertia_,
            "Silhouette": silhouette_score(X_pca, labels),
            "SmallestCluster": np.bincount(labels).min(),
            "LargestCluster": np.bincount(labels).max()
        })

    results = pd.DataFrame(rows)

    plt.figure(figsize=(8, 5))
    plt.plot(results["k"], results["Silhouette"], marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette score")
    plt.title("Silhouette Scores for Different Numbers of Clusters")
    plt.xticks(results["k"])
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "Figure_2_Silhouette_Scores_EN.png",
                dpi=220, bbox_inches="tight")
    plt.close()

    return results


def plot_final_clusters(X_pca, pca, labels):
    cluster_names = {
        0: "Critical perception",
        1: "Supportive perception",
        2: "Uncertain/ambivalent perception",
    }

    plt.figure(figsize=(8.5, 6))

    for cluster_id in range(3):
        mask = labels == cluster_id
        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=20,
            alpha=0.65,
            label=cluster_names[cluster_id]
        )

    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    plt.title("k-Means Clustering with k = 3 Projected onto PC1 and PC2")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "Figure_3_kMeans_Clusters_PC1_PC2_EN.png",
                dpi=220, bbox_inches="tight")
    plt.close()


def create_cluster_heatmap(core, labels):
    prof = core.copy()
    prof["Cluster"] = labels

    def pct(cluster_id, q, allowed):
        values = prof.loc[prof["Cluster"] == cluster_id, q]
        return values.isin(allowed).mean() * 100

    indicators = {
        "Mental health benefits available (Q05: Yes)": ("Q05", ["Yes"]),
        "Care options known (Q06: Yes)": ("Q06", ["Yes"]),
        "Formal communication provided (Q07: Yes)": ("Q07", ["Yes"]),
        "Information/resources available (Q08: Yes)": ("Q08", ["Yes"]),
        "Anonymity protected (Q09: Yes)": ("Q09", ["Yes"]),
        "Leave perceived as easy (Q10)": ("Q10", ["Very easy", "Somewhat easy"]),
        "No negative consequences expected (Q11: No)": ("Q11", ["No"]),
        "Comfortable talking to coworkers (Q13: Yes)": ("Q13", ["Yes"]),
        "Comfortable talking to supervisor (Q14: Yes)": ("Q14", ["Yes"]),
        "Mental health taken equally seriously (Q15: Yes)": ("Q15", ["Yes"]),
        "No negative consequences observed (Q16: No)": ("Q16", ["No"]),
    }

    matrix = pd.DataFrame(
        {
            "Critical": [pct(0, q, allowed) for q, allowed in indicators.values()],
            "Supportive": [pct(1, q, allowed) for q, allowed in indicators.values()],
            "Uncertain/ambivalent": [pct(2, q, allowed) for q, allowed in indicators.values()],
        },
        index=indicators.keys()
    ).round(0)

    plt.figure(figsize=(10, 7.5))
    image = plt.imshow(matrix.values, aspect="auto")
    plt.colorbar(image, label="Share within cluster (%)")
    plt.xticks(range(3), matrix.columns)
    plt.yticks(range(len(matrix.index)), matrix.index)
    plt.title("Selected Supportive Response Shares Across the Three Clusters")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, f"{matrix.iloc[i, j]:.0f}",
                     ha="center", va="center")

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "Figure_4_Cluster_Profile_Heatmap_EN.png",
                dpi=220, bbox_inches="tight")
    plt.close()

    return matrix


def supplementary_profile(df, employees, labels):
    career_col = df.columns[40]
    cowork_col = df.columns[41]
    current_col = df.columns[47]
    treatment_col = df.columns[52]

    rows = []
    for cluster_id in range(3):
        sub = employees[labels == cluster_id]

        career = sub[career_col].isin(
            ["Yes, I think it would", "Yes, it has"]
        ).mean() * 100

        cowork = sub[cowork_col].isin(
            ["Yes, I think they would", "Yes, they do"]
        ).mean() * 100

        current = (sub[current_col] == "Yes").mean() * 100
        treatment = (sub[treatment_col] == 1).mean() * 100

        rows.append([career, cowork, current, treatment])

    profile = np.array(rows)

    categories = [
        "Career disadvantage\n(expected/experienced)",
        "Negative coworker perception\n(expected/experienced)",
        "Current mental health\ncondition: Yes",
        "Sought treatment:\nYes",
    ]

    names = [
        "Critical perception",
        "Supportive perception",
        "Uncertain/ambivalent perception",
    ]

    x = np.arange(len(categories))
    width = 0.24

    plt.figure(figsize=(10, 6))
    for cluster_id in range(3):
        plt.bar(
            x + (cluster_id - 1) * width,
            profile[cluster_id],
            width,
            label=names[cluster_id]
        )

    plt.ylabel("Share within cluster (%)")
    plt.title("Supplementary Profiling of the Three Clusters")
    plt.xticks(x, categories)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "Figure_5_Supplementary_Cluster_Profiling_EN.png",
                dpi=220, bbox_inches="tight")
    plt.close()

    return profile


def compare_alternative_methods(X_pca):
    gmm_rows = []
    hierarchical_rows = []

    for k in range(2, 11):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=RANDOM_STATE,
            n_init=3,
            reg_covar=1e-6
        )
        gmm_labels = gmm.fit_predict(X_pca)
        gmm_rows.append({
            "k": k,
            "BIC": gmm.bic(X_pca),
            "Silhouette": silhouette_score(X_pca, gmm_labels)
        })

        hierarchical = AgglomerativeClustering(
            n_clusters=k,
            linkage="ward"
        )
        hierarchical_labels = hierarchical.fit_predict(X_pca)
        hierarchical_rows.append({
            "k": k,
            "Silhouette": silhouette_score(X_pca, hierarchical_labels)
        })

    return pd.DataFrame(gmm_rows), pd.DataFrame(hierarchical_rows)


def scaling_sensitivity(X):
    """Optional sensitivity check documented during model selection."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca_scaled = PCA(n_components=18)
    scaled_space = pca_scaled.fit_transform(X_scaled)

    pca_unscaled = PCA(n_components=15)
    unscaled_space = pca_unscaled.fit_transform(X)

    rows = []
    for name, space in [
        ("Standardized + PCA(18)", scaled_space),
        ("One-hot + PCA(15)", unscaled_space),
        ("Direct one-hot", X),
    ]:
        for k in range(2, 11):
            km = KMeans(
                n_clusters=k,
                random_state=RANDOM_STATE,
                n_init=50
            )
            labels = km.fit_predict(space)
            rows.append({
                "Variant": name,
                "k": k,
                "Silhouette": silhouette_score(space, labels)
            })

    return pd.DataFrame(rows)


def main():
    df, employees, core, X, _ = load_and_prepare_core_data()

    print("Raw dataset shape:", df.shape)
    print("Employee sample shape:", employees.shape)
    print("Selected survey questions:", core.shape[1])
    print("One-hot feature matrix:", X.shape)

    cumulative = create_pca_figure(X)

    print(f"Explained variance with 15 PCs: {cumulative[14] * 100:.2f}%")

    pca = PCA(n_components=15)
    X_pca = pca.fit_transform(X)

    kmeans_results = evaluate_kmeans(X_pca)
    print("\nk-Means evaluation:")
    print(kmeans_results.to_string(index=False))

    final_model = KMeans(
        n_clusters=3,
        random_state=RANDOM_STATE,
        n_init=50
    )
    final_labels = final_model.fit_predict(X_pca)

    counts = np.bincount(final_labels)
    print("\nFinal k=3 cluster sizes:")
    for cluster_id, count in enumerate(counts):
        print(f"Cluster {cluster_id}: {count} ({count / len(final_labels) * 100:.1f}%)")

    plot_final_clusters(X_pca, pca, final_labels)

    heatmap = create_cluster_heatmap(core, final_labels)
    print("\nSelected cluster profile (%):")
    print(heatmap)

    profile = supplementary_profile(df, employees, final_labels)
    print("\nSupplementary profile (%):")
    print(profile)

    if RUN_EXTENDED_CHECKS:
        gmm_results, hierarchical_results = compare_alternative_methods(X_pca)

        print("\nGMM results:")
        print(gmm_results.to_string(index=False))

        print("\nHierarchical clustering results:")
        print(hierarchical_results.to_string(index=False))

        sensitivity = scaling_sensitivity(X)
        print("\nScaling/PCA sensitivity:")
        print(sensitivity.to_string(index=False))
    else:
        print(
            "\nExtended GMM/hierarchical/scaling checks skipped. "
            "Set RUN_EXTENDED_CHECKS = True at the top of the script to run them."
        )

    print(f"\nFigures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
