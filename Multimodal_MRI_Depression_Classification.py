"""Multimodal neuroimaging classification of MDD, dysthymia and healthy controls.

Data: Transdiagnostic Connectome Project (OpenNeuro ds005237, version 1.0.6).
Python 3.13.3; scikit-learn 1.6.1; imbalanced-learn 0.14.0;
NumPy 2.2.4; pandas 2.2.3. Also requires matplotlib and openpyxl.

Run: python Multimodal_MRI_Depression_Classification.py --input final_data_both.xlsx
Input: original 67-participant combined feature workbook, after healthy-control
reduction and before outlier exclusion, in its original row and column order.
Optional: --healthy-input Healthies-Copy.xlsx reproduces the separate historical
healthy-control reduction (headerless workbook, first three columns identifiers).
Its output is not automatically merged into the classification workbook.
The preliminary classifier comparison is not part of this final analysis.
Sample reduction and outlier detection precede outer cross-validation; scaling
and oversampling precede the internal SFS cross-validation within each outer
training fold. This reproduces the reported protocol, not a fully nested pipeline.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN

SEED = 42
CLASSES = {"MDD": 0, "Dysthymia": 1, "Healthy": 2}
METHODS = ("No augmentation", "SMOTE", "Borderline-SMOTE", "ADASYN")


def reduce_healthy_controls(input_path, output_path):
    """Reproduce the original correlation-based greedy reduction to 30 rows."""
    df = pd.read_excel(input_path, header=None)
    ids = df.iloc[:, :3]
    values = df.iloc[:, 3:].apply(pd.to_numeric, errors="coerce")
    valid = ~values.isna().all(axis=1)
    ids = ids.loc[valid].reset_index(drop=True)
    values = values.loc[valid].reset_index(drop=True)
    values = values.fillna(values.mean(axis=0))
    correlations = values.T.corr().abs()
    keep = list(range(len(values)))
    while len(keep) > 30:
        subset = np.array(keep)
        similarity = correlations.iloc[subset, subset].to_numpy()
        np.fill_diagonal(similarity, 0.0)
        average = similarity.sum(axis=1) / (len(keep) - 1)
        keep.remove(int(subset[int(np.argmax(average))]))
    reduced = pd.concat([ids.iloc[keep], values.iloc[keep]], axis=1)
    reduced.to_excel(output_path, index=False, header=False)
    print("Retained healthy controls:", len(reduced))


def prepare_data(input_path):
    """Remove duplicate rows/columns and identify outliers once for all methods."""
    data = pd.read_excel(input_path).drop_duplicates()
    data = data.loc[:, ~data.T.duplicated()]
    data.columns = [col.strip().replace(" ", "_") for col in data.columns]
    features = data.drop(columns=["Participant", "ID", "Condition"])
    if features.shape != (67, 364):
        raise ValueError(f"Expected 67 participants and 364 features; got {features.shape}.")
    scaled = StandardScaler().fit_transform(features)
    detector = IsolationForest(contamination="auto", random_state=SEED)
    labels = detector.fit_predict(scaled)
    print("Excluded outliers:")
    print(data.loc[labels == -1, ["Participant", "ID", "Condition"]])
    clean = data.loc[labels == 1].copy()
    X = clean.drop(columns=["Participant", "ID", "Condition"])
    y = clean["Condition"].map(CLASSES).astype(int)
    if y.value_counts().to_dict() != {0: 27, 1: 8, 2: 27}:
        raise ValueError("Unexpected final class distribution; check input and software versions.")
    print("Final sample:", X.shape, y.value_counts().sort_index().to_dict())
    return X, y


def evaluate(X, y, method, jobs):
    """Evaluate one augmentation strategy using the original five-fold protocol."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    base = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=SEED)
    scores, true, predicted, selected = [], [], [], {}
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        scaler = StandardScaler()
        train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
        val = pd.DataFrame(scaler.transform(X_val), columns=X.columns)
        print(method, "fold", fold, "before:", y_train.value_counts().sort_index().to_dict())
        sampler = None
        if method == "SMOTE":
            sampler = SMOTE(random_state=SEED, k_neighbors=3)
        elif method in ("Borderline-SMOTE", "ADASYN"):
            counts = y_train.value_counts()
            target = max(int(np.ceil(0.70 * counts.max())), counts.get(1, 0))
            if target > counts.get(1, 0):
                if method == "Borderline-SMOTE":
                    sampler = BorderlineSMOTE(sampling_strategy={1: target},
                        random_state=SEED, k_neighbors=3, m_neighbors=5, kind="borderline-1")
                else:
                    sampler = ADASYN(sampling_strategy={1: target},
                        random_state=SEED, n_neighbors=3)
        if sampler is not None:
            train, y_train = sampler.fit_resample(train, y_train)
            train = pd.DataFrame(train, columns=X.columns)
            y_train = pd.Series(y_train)
        print("After:", y_train.value_counts().sort_index().to_dict())
        selector = SequentialFeatureSelector(clone(base), n_features_to_select=10,
            direction="forward", scoring="f1_macro", cv=5, n_jobs=jobs)
        selector.fit(train, y_train)
        names = train.columns[selector.get_support()]
        selected[f"Fold {fold}"] = list(names)
        model = clone(base).fit(train[names], y_train)
        pred = model.predict(val[names])
        score = f1_score(y_val, pred, average="macro")
        scores.append(score)
        true.extend(y_val.tolist())
        predicted.extend(pred.tolist())
        print(f"Macro-F1: {score:.6f}", list(names))
    cm = confusion_matrix(true, predicted, labels=[0, 1, 2])
    report = classification_report(true, predicted, labels=[0, 1, 2],
        target_names=list(CLASSES), output_dict=True, zero_division=0)
    print(classification_report(true, predicted, labels=[0, 1, 2],
        target_names=list(CLASSES), zero_division=0))
    print(cm)
    return scores, cm, selected, report

def plot_performance(results, output_dir):
    # ============================================================
    # COMPUTED CROSS-VALIDATION RESULTS
    # ============================================================


    methods = list(results.keys())

    means = np.array([
        np.mean(results[m])
        for m in methods
    ])

    stds = np.array([
        np.std(results[m])
        for m in methods
    ])

    # ============================================================
    # FIGURE
    # ============================================================

    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    x = np.arange(len(methods))

    # Light distribution range
    for i, method in enumerate(methods):

        values = np.array(results[method])

        # Deterministic small horizontal offsets
        offsets = np.linspace(-0.09, 0.09, len(values))

        # Connect fold values lightly to mean position
        for offset, value in zip(offsets, values):
            ax.plot(
                [i, i + offset],
                [means[i], value],
                linewidth=0.7,
                alpha=0.18,
                zorder=1
            )

        # Individual fold observations
        ax.scatter(
            i + offsets,
            values,
            s=75,
            edgecolor="black",
            linewidth=0.7,
            zorder=3,
            label=None
        )

    # Mean ± SD
    ax.errorbar(
        x,
        means,
        yerr=stds,
        fmt="D",
        markersize=8,
        capsize=7,
        elinewidth=2,
        markeredgecolor="black",
        linewidth=2,
        zorder=5,
        label="Mean ± SD"
    )

    # Mean labels
    for i, mean in enumerate(means):

        ax.text(
            i,
            mean + stds[i] + 0.035,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold"
        )

    # ============================================================
    # STYLE
    # ============================================================

    ax.set_xticks(x)

    ax.set_xticklabels(
        methods,
        fontsize=11
    )

    ax.set_ylabel(
        "Macro-F1 score",
        fontsize=12
    )

    ax.set_xlabel(
        "Augmentation strategy",
        fontsize=12
    )

    ax.set_ylim(0, 0.75)

    ax.set_title(
        "Cross-Validated Classification Performance",
        fontsize=15,
        pad=15
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=False,
        loc="upper left"
    )

    plt.tight_layout()

    # ============================================================
    # SAVE
    # ============================================================

    plt.savefig(
        output_dir / "Figure1_Performance_Publication.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.savefig(
        output_dir / "Figure1_Performance_Publication.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    # ============================================================
    # PRINT VALUES FOR QC
    # ============================================================

    print("\nMean ± SD")
    print("=" * 50)

    for method, mean, sd in zip(methods, means, stds):
        print(f"{method:20s}: {mean:.4f} ± {sd:.4f}")



def plot_confusion(cm, output_dir):
    # ============================================================
    # CONFUSION MATRIX
    # Rows    = True class
    # Columns = Predicted class
    # ============================================================


    classes = [
        "MDD",
        "Dysthymia",
        "Healthy"
    ]

    # ============================================================
    # ROW-NORMALIZED PERCENTAGES
    # ============================================================

    row_percent = (
        cm /
        cm.sum(axis=1, keepdims=True)
    ) * 100

    # ============================================================
    # FIGURE
    # ============================================================

    fig, ax = plt.subplots(
        figsize=(7.4, 6.4)
    )

    im = ax.imshow(
        row_percent,
        vmin=0,
        vmax=100,
        aspect="equal"
    )

    # ============================================================
    # AXES
    # ============================================================

    ax.set_xticks(
        np.arange(len(classes))
    )

    ax.set_yticks(
        np.arange(len(classes))
    )

    ax.set_xticklabels(
        classes,
        fontsize=12
    )

    ax.set_yticklabels(
        classes,
        fontsize=12
    )

    ax.set_xlabel(
        "Predicted class",
        fontsize=13,
        labelpad=10
    )

    ax.set_ylabel(
        "True class",
        fontsize=13,
        labelpad=10
    )

    ax.set_title(
        "Out-of-Fold Classification Performance",
        fontsize=15,
        pad=16
    )

    # ============================================================
    # CELL ANNOTATIONS
    # ============================================================

    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            percentage = row_percent[i, j]

            # Improve text contrast
            text_color = (
                "white"
                if percentage > 45
                else "black"
            )

            ax.text(
                j,
                i - 0.07,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                color=text_color
            )

            ax.text(
                j,
                i + 0.13,
                f"{percentage:.1f}%",
                ha="center",
                va="center",
                fontsize=10,
                color=text_color
            )

    # ============================================================
    # CELL BORDERS
    # ============================================================

    ax.set_xticks(
        np.arange(-0.5, len(classes), 1),
        minor=True
    )

    ax.set_yticks(
        np.arange(-0.5, len(classes), 1),
        minor=True
    )

    ax.grid(
        which="minor",
        linewidth=2
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    # ============================================================
    # COLORBAR
    # ============================================================

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    cbar.set_label(
        "Percentage within true class (%)",
        fontsize=11
    )

    # ============================================================
    # SAVE
    # ============================================================

    plt.tight_layout()

    plt.savefig(
        output_dir / "Figure2_ConfusionMatrix_Publication.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.savefig(
        output_dir / "Figure2_ConfusionMatrix_Publication.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)



def plot_stability(fold_features, output_dir):
    # ============================================================
    # FEATURES SELECTED IN EACH FOLD
    # Computed by the final ADASYN analysis
    # ============================================================


    # ============================================================
    # CREATE SELECTION MATRIX
    # ============================================================

    all_features = sorted(
        set(
            feature
            for features in fold_features.values()
            for feature in features
        )
    )

    selection_matrix = pd.DataFrame(
        0,
        index=all_features,
        columns=fold_features.keys()
    )

    for fold, features in fold_features.items():

        for feature in features:
            selection_matrix.loc[
                feature,
                fold
            ] = 1

    # ============================================================
    # CALCULATE FREQUENCY
    # ============================================================

    selection_matrix["Frequency"] = (
        selection_matrix.sum(axis=1)
    )

    # Keep recurrent features only
    recurrent = selection_matrix[
        selection_matrix["Frequency"] >= 2
    ].copy()

    recurrent = recurrent.sort_values(
        by="Frequency",
        ascending=False
    )

    # ============================================================
    # SHORT LABELS FOR PUBLICATION
    # ============================================================

    short_names = {

        "lh_parstriangularis_meancurv":
            "L pars triangularis\nmean curvature",

        "5th-Ventricle":
            "5th ventricle",

        "lh_entorhinal_meancurv":
            "L entorhinal\nmean curvature",

        "lh_rostralanteriorcingulate_volume":
            "L rostral anterior cingulate\nvolume",

        "lh_lateralorbitofrontal_thickness":
            "L lateral orbitofrontal\nthickness",

        "Left-WM-hypointensities":
            "Left WM\nhypointensities",

        "networks.DefaultMode.LP_(R)_(47,-67,29)-networks.FrontoParietal.LPFC_(R)__(41,38,30)":
            "DMN LP(R) – FPN LPFC(R)",

        "rh_bankssts_volume":
            "R banks STS\nvolume",

        "lh_middletemporal_thickness":
            "L middle temporal\nthickness"
    }

    labels = [
        short_names.get(feature, feature)
        for feature in recurrent.index
    ]

    # ============================================================
    # IDENTIFY MODALITY
    # ============================================================

    modalities = [
        "Functional"
        if feature.startswith("networks.")
        else "Structural"
        for feature in recurrent.index
    ]

    # ============================================================
    # COLORS
    # ============================================================

    structural_color = "#4C78A8"
    functional_color = "#E07A5F"

    bar_colors = [
        functional_color
        if modality == "Functional"
        else structural_color
        for modality in modalities
    ]

    # ============================================================
    # FIGURE LAYOUT
    # ============================================================

    fig = plt.figure(
        figsize=(12, 7.5)
    )

    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.45, 1],
        wspace=0.10
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # ============================================================
    # PANEL A — FEATURE FREQUENCY
    # ============================================================

    y = np.arange(len(recurrent))

    ax1.barh(
        y,
        recurrent["Frequency"],
        color=bar_colors,
        edgecolor="black",
        linewidth=0.7,
        height=0.68
    )

    ax1.set_yticks(y)

    ax1.set_yticklabels(
        labels,
        fontsize=10
    )

    ax1.invert_yaxis()

    ax1.set_xlim(0, 5)

    ax1.set_xticks(
        np.arange(0, 6, 1)
    )

    ax1.set_xlabel(
        "Selection frequency",
        fontsize=11
    )

    ax1.set_title(
        "A   Recurrent selected features",
        loc="left",
        fontsize=13,
        fontweight="bold",
        pad=12
    )

    ax1.grid(
        axis="x",
        linestyle="--",
        alpha=0.20
    )

    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Frequency numbers
    for i, value in enumerate(
        recurrent["Frequency"]
    ):

        ax1.text(
            value + 0.08,
            i,
            str(int(value)),
            va="center",
            fontsize=10,
            fontweight="bold"
        )

    # ============================================================
    # LEGEND
    # ============================================================

    legend_elements = [

        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="None",
            markerfacecolor=structural_color,
            markeredgecolor="black",
            markersize=10,
            label="Structural MRI"
        ),

        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="None",
            markerfacecolor=functional_color,
            markeredgecolor="black",
            markersize=10,
            label="Functional connectivity"
        )
    ]

    ax1.legend(
        handles=legend_elements,
        frameon=False,
        loc="lower right",
        fontsize=10
    )

    # ============================================================
    # PANEL B — FOLD × FEATURE MATRIX
    # ============================================================

    fold_columns = [
        "Fold 1",
        "Fold 2",
        "Fold 3",
        "Fold 4",
        "Fold 5"
    ]

    matrix = recurrent[
        fold_columns
    ].values

    ax2.set_xlim(
        -0.5,
        len(fold_columns) - 0.5
    )

    ax2.set_ylim(
        len(recurrent) - 0.5,
        -0.5
    )

    # Draw light grid
    for xline in np.arange(-0.5, len(fold_columns), 1):
        ax2.axvline(
            xline,
            linewidth=0.7,
            alpha=0.15
        )

    for yline in np.arange(-0.5, len(recurrent), 1):
        ax2.axhline(
            yline,
            linewidth=0.7,
            alpha=0.15
        )

    # Selected cells as circles
    for row in range(matrix.shape[0]):

        for col in range(matrix.shape[1]):

            if matrix[row, col] == 1:

                color = (
                    functional_color
                    if modalities[row] == "Functional"
                    else structural_color
                )

                ax2.scatter(
                    col,
                    row,
                    s=330,
                    color=color,
                    edgecolor="black",
                    linewidth=0.7,
                    zorder=3
                )

    # ============================================================
    # PANEL B STYLE
    # ============================================================

    ax2.set_xticks(
        np.arange(len(fold_columns))
    )

    ax2.set_xticklabels(
        fold_columns,
        rotation=45,
        ha="right",
        fontsize=10
    )

    ax2.set_yticks(y)

    # No duplicated labels
    ax2.set_yticklabels(
        [""] * len(y)
    )

    ax2.tick_params(
        axis="y",
        length=0
    )

    ax2.set_title(
        "B   Fold-wise stability",
        loc="left",
        fontsize=13,
        fontweight="bold",
        pad=12
    )

    for spine in [
        "top",
        "right",
        "left",
        "bottom"
    ]:
        ax2.spines[spine].set_visible(False)

    # ============================================================
    # MAIN TITLE
    # ============================================================

    fig.suptitle(
        "Stability and Multimodal Composition of Selected Features",
        fontsize=16,
        y=0.99
    )

    # ============================================================
    # SAVE
    # ============================================================

    plt.savefig(
        output_dir / "Figure3_Feature_Stability_Publication.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.savefig(
        output_dir / "Figure3_Feature_Stability_Publication.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    # ============================================================
    # QC OUTPUT
    # ============================================================

    print("\nRecurrent features:")
    print("=" * 80)

    for feature, row in recurrent.iterrows():

        modality = (
            "Functional"
            if feature.startswith("networks.")
            else "Structural"
        )

        selected_folds = [
            fold
            for fold in fold_columns
            if row[fold] == 1
        ]

        print(
            f"\n{feature}"
            f"\n  Modality  : {modality}"
            f"\n  Frequency : {int(row['Frequency'])}"
            f"\n  Folds     : {', '.join(selected_folds)}"
        )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("final_data_both.xlsx"))
    parser.add_argument("--healthy-input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.healthy_input is not None:
        reduce_healthy_controls(args.healthy_input, args.output / "Healthy_controls_reduced.xlsx")
    X, y = prepare_data(args.input)
    results, summaries, feature_rows = {}, [], []
    for method in METHODS:
        scores, cm, selected, report = evaluate(X, y, method, args.jobs)
        results[method] = scores
        summaries.append({"Method": method, "Mean macro-F1": np.mean(scores), "SD": np.std(scores)})
        for fold, names in selected.items():
            feature_rows.extend({"Method": method, "Fold": fold, "Feature": n} for n in names)
        # Accuracy is a scalar, not a class-specific metric.
        report_table = pd.DataFrame(report).T
        report_table.loc["accuracy", ["precision", "recall"]] = np.nan
        report_table.loc["accuracy", "support"] = report["macro avg"]["support"]
        report_table.to_csv(args.output / f"{method}_classification_report.csv")
        if method == "ADASYN":
            final_cm, final_features = cm, selected
    pd.DataFrame(summaries).to_csv(args.output / "Comparison_Results.csv", index=False)
    pd.DataFrame(results, index=range(1, 6)).to_csv(args.output / "Fold_Macro_F1.csv", index_label="Fold")
    pd.DataFrame(feature_rows).to_csv(args.output / "Selected_Features.csv", index=False)
    plot_performance(results, args.output)
    plot_confusion(final_cm, args.output)
    plot_stability(final_features, args.output)


if __name__ == "__main__":
    main()
