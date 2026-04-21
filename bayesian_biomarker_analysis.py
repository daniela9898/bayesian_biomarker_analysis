import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PyMC is used for the hierarchical Bayesian model.
# Install if needed: pip install pymc pandas numpy openpyxl matplotlib
import pymc as pm
from matplotlib.lines import Line2D
from string import ascii_lowercase
from matplotlib.ticker import LinearLocator, FormatStrFormatter

# =========================
# User settings
# =========================
DEFAULT_DAYS_FOR_FIT = [3, 7, 10]   # as in the draft: day 1 is not used in fitting
DEFAULT_COMPARE_DAYS = [3, 7, 10]
DEFAULT_BIOMARKERS = ["MDA", "Catalaza", "Vitamina C", "Fenoli"]
DEFAULT_TREATMENTS = ["20 min", "40 min"]
GROUP_ORDER = ["iunie__nord", "iunie__sud", "august__nord", "august__sud"]

GROUP_LABELS_EN = {
    "iunie__nord": "June North",
    "iunie__sud": "June South",
    "august__nord": "August North",
    "august__sud": "August South",
}

MONTH_LABELS_EN = {
    "iunie": "June",
    "august": "August",
}

BIOMARKER_LABELS_EN = {
    "MDA": "MDA",
    "Catalaza": "Catalase",
    "Vitamina C": "Vitamin C",
    "Fenoli": "Phenols",
}

Y_AXIS_LABELS_EN = {
    "MDA": "MDA content\n(nmol g$^{-1}$ FW)",
    "Catalaza": "Catalase activity\n($\\mu$mol H$_2$O$_2$ min$^{-1}$ mg$^{-1}$ protein)",
    "Vitamina C": "Ascorbic acid\n(mg g$^{-1}$ FW)",
    "Fenoli": "Total phenolic content\n(mg GAE g$^{-1}$ DW)",
}

FIGURE1_ROW_LAYOUT = [
    ("MDA", "iunie"),
    ("MDA", "august"),
    ("Catalaza", "iunie"),
    ("Catalaza", "august"),
    ("Vitamina C", "iunie"),
    ("Vitamina C", "august"),
    ("Fenoli", "iunie"),
    ("Fenoli", "august"),
]

FIGURE1_COLUMN_LAYOUT = ["nord", "sud"]

FIGURE1_PANEL_A_LAYOUT = [
    ("MDA", "iunie"),
    ("MDA", "august"),
    ("Catalaza", "iunie"),
    ("Catalaza", "august"),
]

FIGURE1_PANEL_B_LAYOUT = [
    ("Vitamina C", "iunie"),
    ("Vitamina C", "august"),
    ("Fenoli", "iunie"),
    ("Fenoli", "august"),
]


TREATMENT_LABELS_EN = {
    "20 min": "20 min",
    "40 min": "40 min",
}

SIDE_LABELS_EN = {
    "nord": "North",
    "sud": "South",
}

FIGURE23_ROW_LAYOUT = FIGURE1_ROW_LAYOUT

FIGURE45_ROW_LAYOUT = [
    ("MDA", "nord"),
    ("MDA", "sud"),
    ("Catalaza", "nord"),
    ("Catalaza", "sud"),
    ("Vitamina C", "nord"),
    ("Vitamina C", "sud"),
    ("Fenoli", "nord"),
    ("Fenoli", "sud"),
]


def create_8x2_journal_canvas():
    fig_width_in = mm_to_inches(174)
    fig_height_in = mm_to_inches(468)  # double height vs the 4x2 panel
    fig, axes = plt.subplots(
        nrows=8,
        ncols=2,
        figsize=(fig_width_in, fig_height_in),
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.135,
        right=0.995,
        top=0.985,
        bottom=0.085,
        hspace=0.46,
        wspace=0.26,
    )
    return fig, axes

FIGURE1_STYLE_ROW_YPOS = {
    0: 0.50,
    1: 0.50,
    2: 0.57,
    3: 0.43,
}


def create_4x2_canvas_like_figure1():
    fig_width_in = mm_to_inches(174)
    fig_height_in = mm_to_inches(234)

    fig, axes = plt.subplots(
        nrows=4,
        ncols=2,
        figsize=(fig_width_in, fig_height_in),
        squeeze=False,
    )

    fig.subplots_adjust(
        left=0.135,
        right=0.995,
        top=0.968,
        bottom=0.140,
        hspace=0.46,
        wspace=0.26,
    )
    return fig, axes


def add_4x2_column_headers_like_figure1(fig, axes, headers):
    for col_idx, header in enumerate(headers):
        bbox = axes[0, col_idx].get_position()
        x_center = 0.5 * (bbox.x0 + bbox.x1)
        fig.text(
            x_center,
            bbox.y1 + 0.012,
            header,
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )


def add_4x2_left_labels_like_figure1(fig, axes, labels, x=0.018):
    for row_idx, label in enumerate(labels):
        bbox = axes[row_idx, 0].get_position()
        y_center = 0.5 * (bbox.y0 + bbox.y1)
        fig.text(
            x,
            y_center,
            label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
        )


def set_figure1_style_ylabel(ax, text: str, row_idx: int):
    ax.set_ylabel(text, fontsize=9.5, linespacing=0.95)
    ax.yaxis.set_label_coords(-0.135, FIGURE1_STYLE_ROW_YPOS[row_idx])

def add_panel_column_headers(fig, axes, column_layout):
    for col_idx, col_name in enumerate(column_layout):
        bbox = axes[0, col_idx].get_position()
        x_center = 0.5 * (bbox.x0 + bbox.x1)
        fig.text(
            x_center,
            bbox.y1 + 0.010,
            TREATMENT_LABELS_EN.get(col_name, col_name),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )


def add_panel_left_labels(fig, axes, labels, x=0.018):
    for row_idx, label in enumerate(labels):
        bbox = axes[row_idx, 0].get_position()
        y_center = 0.5 * (bbox.y0 + bbox.y1)
        fig.text(
            x,
            y_center,
            label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
        )


def save_tif_only(fig, out_path: str | Path):
    out_path = Path(out_path)
    fig.savefig(
        out_path.with_suffix(".tif"),
        format="tiff",
        dpi=1200,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def set_common_panel_ylabel(ax, text: str):
    ax.set_ylabel(text, fontsize=9.5, linespacing=0.95)
    ax.yaxis.set_label_coords(-0.135, 0.50)


def get_result_from_cache(results_cache: dict, treatment: str, biomarker: str):
    return results_cache.get(treatment, {}).get(biomarker, None)

def mm_to_inches(mm: float) -> float:
    """Convert millimetres to inches."""
    return mm / 25.4


def style_axis_for_journal(ax):
    """Apply a black-and-white journal style with only left/bottom axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)

    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        width=0.45,
        length=2.6,
        labelsize=7,
    )

    ax.grid(False)
    ax.set_facecolor("white")
# =========================
# I/O and data preparation
# =========================
def load_statistica_sheet(xlsx_path: str | Path) -> pd.DataFrame:
    """
    Reads the first block of the sheet 'Statistica' (columns B:J), which contains:
    luna, arboret, tratament, ziua, arbore, and the 4 biomarkers.
    """
    df = pd.read_excel(
        xlsx_path,
        sheet_name="Statistica",
        header=2,
        usecols="B:J",
        engine="openpyxl",
    )

    df = df.rename(columns={"Unnamed: 1": "Luna", "DMA": "MDA"})
    needed = ["Luna", "arboret", "tratament", "ziua", "arbore", "MDA", "Catalaza", "Vitamina C", "Fenoli"]
    df = df[needed].copy()
    df = df.dropna(subset=["Luna", "arboret", "tratament", "ziua", "arbore"]).copy()

    # Clean text columns
    for c in ["Luna", "arboret", "tratament"]:
        df[c] = df[c].astype(str).str.strip().str.lower()

    # Standardize treatment strings if needed
    df["tratament"] = (
        df["tratament"]
        .str.replace("ş", "s", regex=False)
        .str.replace("ș", "s", regex=False)
        .str.replace("Ş", "s", regex=False)
        .str.replace("Ș", "s", regex=False)
        .str.replace("  ", " ", regex=False)
        .str.strip()
    )
    df["tratament"] = df["tratament"].replace({"20 min": "20 min", "40 min": "40 min"})

    df["ziua"] = pd.to_numeric(df["ziua"], errors="coerce").astype(int)
    df["arbore"] = pd.to_numeric(df["arbore"], errors="coerce").astype(int)

    # Numeric biomarkers
    for c in ["MDA", "Catalaza", "Vitamina C", "Fenoli"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["MDA", "Catalaza", "Vitamina C", "Fenoli"]).copy()
    return df


def build_model_dataframe(df: pd.DataFrame, biomarker: str, treatment: str, days_for_fit=None) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Builds the dataframe for one biomarker and one treatment.
    The hierarchical groups are the 4 combinations: (luna, arboret).
    Trees are nested inside each group.
    """
    if days_for_fit is None:
        days_for_fit = DEFAULT_DAYS_FOR_FIT

    d = df[df["tratament"] == treatment].copy()
    d = d[d["ziua"].isin(days_for_fit)].copy()
    d = d[["Luna", "arboret", "tratament", "ziua", "arbore", biomarker]].rename(columns={biomarker: "y"})
    d["group_key"] = d["Luna"] + "__" + d["arboret"]

    # Force group order for consistent outputs
    present_groups = [g for g in GROUP_ORDER if g in d["group_key"].unique()]
    d["group_key"] = pd.Categorical(d["group_key"], categories=present_groups, ordered=True)
    d = d.sort_values(["group_key", "arbore", "ziua"]).reset_index(drop=True)

    group_levels = list(d["group_key"].cat.categories)
    group_map = {g: i for i, g in enumerate(group_levels)}
    d["group_idx"] = d["group_key"].map(group_map).astype(int)
    d["t_shift"] = d["ziua"] - 3.0  # model uses exp(-k*(t-3))

    # Tree ids nested inside group
    tree_table = d[["group_key", "arbore"]].drop_duplicates().copy().reset_index(drop=True)
    tree_table["tree_key"] = tree_table["group_key"].astype(str) + "__tree_" + tree_table["arbore"].astype(str)
    tree_table["tree_idx"] = np.arange(len(tree_table))
    tree_table["group_idx"] = tree_table["group_key"].map(group_map).astype(int)
    d = d.merge(tree_table[["group_key", "arbore", "tree_idx"]], on=["group_key", "arbore"], how="left")

    return d, tree_table, group_levels


# =========================
# Bayesian model
# =========================
def fit_hierarchical_exponential_model(
    d: pd.DataFrame,
    tree_table: pd.DataFrame,
    group_levels: list[str],
    draws: int = 1500,
    tune: int = 1500,
    chains: int = 4,
    cores: int = 4,
    target_accept: float = 0.95,
    random_seed: int = 123,
):
    """
    Model from the draft:
        y_ij(t) = C_i + A_i * exp(-k_ij * (t - 3)) + eps_ijt
        eps_ijt ~ N(0, sigma^2)
        k_ij ~ Normal(k_group_i, sigma_k), truncated to positive values

    Notes:
    - C_i = asymptotic/final level for group i
    - A_i = initial amplitude at day 3 for group i
    - k_ij = recovery rate for tree j in group i
    """
    y = d["y"].to_numpy(dtype=float)
    t_shift = d["t_shift"].to_numpy(dtype=float)
    group_idx = d["group_idx"].to_numpy(dtype=int)
    tree_idx = d["tree_idx"].to_numpy(dtype=int)
    tree_group_idx = tree_table["group_idx"].to_numpy(dtype=int)

    y_mean = float(np.mean(y))
    y_sd = float(np.std(y, ddof=1))
    if not np.isfinite(y_sd) or y_sd <= 1e-8:
        y_sd = max(abs(y_mean) * 0.25, 1.0)

    # Data-informed prior centers per group: day 10 for C, day 3 - day 10 for A
    g_day10 = d[d["ziua"] == 10].groupby("group_key")["y"].mean().reindex(group_levels)
    g_day3 = d[d["ziua"] == 3].groupby("group_key")["y"].mean().reindex(group_levels)
    c_prior_center = g_day10.fillna(y_mean).to_numpy(dtype=float)
    a_prior_center = (g_day3 - g_day10).fillna(0.0).to_numpy(dtype=float)

    coords = {
        "group": group_levels,
        "tree": tree_table["tree_key"].tolist(),
        "obs": np.arange(len(d)),
    }

    with pm.Model(coords=coords) as model:
        pm.Data("group_idx", group_idx, dims="obs")
        pm.Data("tree_idx", tree_idx, dims="obs")
        pm.Data("t_shift", t_shift, dims="obs")

        C = pm.Normal("C", mu=c_prior_center, sigma=3.0 * y_sd + 1e-6, dims="group")
        A = pm.Normal("A", mu=a_prior_center, sigma=3.0 * y_sd + 1e-6, dims="group")

        # Positive recovery rates
        k_group = pm.HalfNormal("k_group", sigma=1.0, dims="group")
        sigma_k = pm.HalfNormal("sigma_k", sigma=0.5)
        k_tree = pm.TruncatedNormal(
            "k_tree",
            mu=k_group[tree_group_idx],
            sigma=sigma_k + 1e-6,
            lower=1e-6,
            dims="tree",
        )

        sigma = pm.HalfNormal("sigma", sigma=max(y_sd, 1e-3))
        mu = C[group_idx] + A[group_idx] * pm.math.exp(-k_tree[tree_idx] * t_shift)

        pm.Normal("likelihood", mu=mu, sigma=sigma, observed=y, dims="obs")

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            random_seed=random_seed,
            return_inferencedata=True,
        )

    return model, idata


# =========================
# Posterior utilities
# =========================
def stack_samples(xarray_var, last_dim_name: str):
    """Convert posterior DataArray (chain, draw, ...) -> numpy array (sample, ...)."""
    return xarray_var.stack(sample=("chain", "draw")).transpose("sample", last_dim_name).values


def summarise_samples(x: np.ndarray, prob=0.95) -> dict:
    alpha = (1.0 - prob) / 2.0
    lo = float(np.quantile(x, alpha))
    hi = float(np.quantile(x, 1.0 - alpha))
    return {
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "ci_low": lo,
        "ci_high": hi,
    }


def posterior_group_predictions(idata, tree_table: pd.DataFrame, group_levels: list[str], days=None) -> dict:
    """
    Computes posterior group-level trajectories by averaging the tree-level trajectories
    inside each group for every posterior sample.

    Returns a nested dict:
        preds[group_key][day] = array of size (n_samples,)
    """
    if days is None:
        days = DEFAULT_COMPARE_DAYS

    posterior = idata.posterior
    C = stack_samples(posterior["C"], "group")
    A = stack_samples(posterior["A"], "group")
    k_tree = stack_samples(posterior["k_tree"], "tree")

    preds = {g: {} for g in group_levels}
    for g_idx, g in enumerate(group_levels):
        tree_mask = tree_table["group_key"].astype(str).to_numpy() == g
        if tree_mask.sum() == 0:
            continue
        k_g = k_tree[:, tree_mask]  # (sample, n_trees_in_group)
        for day in days:
            dt = day - 3.0
            pred = C[:, g_idx] + A[:, g_idx] * np.exp(-k_g * dt).mean(axis=1)
            preds[g][day] = pred
    return preds


def posterior_parameter_summary(idata, group_levels: list[str], biomarker: str, treatment: str) -> pd.DataFrame:
    posterior = idata.posterior
    out = []

    C = stack_samples(posterior["C"], "group")
    A = stack_samples(posterior["A"], "group")
    k_group = stack_samples(posterior["k_group"], "group")
    sigma = posterior["sigma"].stack(sample=("chain", "draw")).values
    sigma_k = posterior["sigma_k"].stack(sample=("chain", "draw")).values

    for i, g in enumerate(group_levels):
        for param_name, samples in [("C", C[:, i]), ("A", A[:, i]), ("k_group", k_group[:, i])]:
            s = summarise_samples(samples)
            out.append(
                {
                    "biomarker": biomarker,
                    "tratament": treatment,
                    "group": g,
                    "parameter": param_name,
                    **s,
                }
            )

    for param_name, samples in [("sigma", sigma), ("sigma_k", sigma_k)]:
        s = summarise_samples(samples)
        out.append(
            {
                "biomarker": biomarker,
                "tratament": treatment,
                "group": "all",
                "parameter": param_name,
                **s,
            }
        )

    return pd.DataFrame(out)


def posterior_difference_summary(
    preds: dict,
    biomarker: str,
    treatment: str,
    comparison_map: dict,
    prob=0.95,
) -> pd.DataFrame:
    """
    comparison_map example:
        {
            "nord_vs_sud_in_iunie": ("iunie__nord", "iunie__sud"),
            ...
        }
    """
    rows = []
    alpha = (1.0 - prob) / 2.0

    for comp_name, (gA, gB) in comparison_map.items():
        common_days = sorted(set(preds[gA].keys()).intersection(preds[gB].keys()))
        for day in common_days:
            diff = preds[gA][day] - preds[gB][day]
            rows.append(
                {
                    "biomarker": biomarker,
                    "tratament": treatment,
                    "comparison": comp_name,
                    "group_A": gA,
                    "group_B": gB,
                    "ziua": day,
                    "mean_diff": float(np.mean(diff)),
                    "sd_diff": float(np.std(diff, ddof=1)),
                    "ci_low": float(np.quantile(diff, alpha)),
                    "ci_high": float(np.quantile(diff, 1.0 - alpha)),
                    "P_delta_gt_0": float(np.mean(diff > 0.0)),
                }
            )
    return pd.DataFrame(rows)


def posterior_cost_summary(
    idata,
    tree_table: pd.DataFrame,
    group_levels: list[str],
    biomarker: str,
    treatment: str,
) -> pd.DataFrame:
    """
    Computes T_rec and AUC using the model-consistent time origin at day 3.

    T_rec_elapsed = -log(0.05)/k_ij      # days needed after day 3 to recover 95%
    T_rec_calendar = 3 + T_rec_elapsed   # calendar day corresponding to recovery

    AUC_day3_to_Trec = integral from day 3 to T_rec of:
        C_i + A_i * exp(-k_ij * (t-3))
      = C_i * T_rec_elapsed + (A_i/k_ij) * (1 - exp(-k_ij * T_rec_elapsed))

    This is the mathematically consistent version for the model written in the draft.
    """
    posterior = idata.posterior
    C = stack_samples(posterior["C"], "group")
    A = stack_samples(posterior["A"], "group")
    k_tree = stack_samples(posterior["k_tree"], "tree")

    rows = []
    for g_idx, g in enumerate(group_levels):
        tree_mask = tree_table["group_key"].astype(str).to_numpy() == g
        if tree_mask.sum() == 0:
            continue

        k_g = k_tree[:, tree_mask]  # (sample, n_trees)
        trec_elapsed = -np.log(0.05) / k_g
        trec_calendar = 3.0 + trec_elapsed
        auc_day3_to_trec = C[:, [g_idx]] * trec_elapsed + (A[:, [g_idx]] / k_g) * (1.0 - np.exp(-k_g * trec_elapsed))

        # Average across trees in the same group, sample by sample
        trec_elapsed_mean = trec_elapsed.mean(axis=1)
        trec_calendar_mean = trec_calendar.mean(axis=1)
        auc_mean = auc_day3_to_trec.mean(axis=1)

        s1 = summarise_samples(trec_elapsed_mean)
        s2 = summarise_samples(trec_calendar_mean)
        s3 = summarise_samples(auc_mean)

        rows.append(
            {
                "biomarker": biomarker,
                "tratament": treatment,
                "group": g,
                "metric": "Trec_elapsed",
                **s1,
            }
        )
        rows.append(
            {
                "biomarker": biomarker,
                "tratament": treatment,
                "group": g,
                "metric": "Trec_calendar_day",
                **s2,
            }
        )
        rows.append(
            {
                "biomarker": biomarker,
                "tratament": treatment,
                "group": g,
                "metric": "AUC_day3_to_Trec",
                **s3,
            }
        )

    return pd.DataFrame(rows)



# =========================
# Plotting
# =========================
# =========================
# Plotting
# =========================
def get_biomarker_label_en(biomarker: str) -> str:
    return BIOMARKER_LABELS_EN.get(biomarker, biomarker)


def get_y_label_en(biomarker: str) -> str:
    return Y_AXIS_LABELS_EN.get(biomarker, biomarker)


def compute_group_curve_samples(
    idata,
    tree_table: pd.DataFrame,
    group_levels: list[str],
    group_key: str,
    days_grid: np.ndarray,
) -> np.ndarray:
    """
    Returns posterior samples of the group-level trajectory:
        shape = (n_samples, len(days_grid))
    """
    posterior = idata.posterior
    C = stack_samples(posterior["C"], "group")
    A = stack_samples(posterior["A"], "group")
    k_tree = stack_samples(posterior["k_tree"], "tree")

    g_idx = group_levels.index(group_key)
    tree_mask = tree_table["group_key"].astype(str).to_numpy() == group_key
    if tree_mask.sum() == 0:
        raise ValueError(f"No trees found for group {group_key}")

    k_g = k_tree[:, tree_mask]  # (sample, n_trees_in_group)

    curve_samples = []
    for day in days_grid:
        dt = day - 3.0
        pred = C[:, g_idx] + A[:, g_idx] * np.exp(-k_g * dt).mean(axis=1)
        curve_samples.append(pred)

    return np.vstack(curve_samples).T  # (sample, n_grid)


def simple_kde(samples: np.ndarray, n_grid: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """
    Lightweight Gaussian KDE implemented with NumPy only.
    """
    x = np.asarray(samples, dtype=float).ravel()
    x = x[np.isfinite(x)]

    if x.size == 0:
        return np.array([0.0]), np.array([0.0])

    if x.size == 1:
        grid = np.array([max(0.0, x[0] - 1e-3), x[0], x[0] + 1e-3])
        dens = np.array([0.0, 1.0, 0.0])
        return grid, dens

    sd = np.std(x, ddof=1)
    bw = 1.06 * sd * (x.size ** (-1.0 / 5.0))
    if not np.isfinite(bw) or bw <= 1e-8:
        bw = max(0.05 * (x.max() - x.min() + 1e-6), 1e-3)

    xmin = max(0.0, x.min() - 3.0 * bw)
    xmax = x.max() + 3.0 * bw
    grid = np.linspace(xmin, xmax, n_grid)

    z = (grid[:, None] - x[None, :]) / bw
    dens = np.exp(-0.5 * z**2).mean(axis=1) / (bw * np.sqrt(2.0 * np.pi))
    return grid, dens

def save_figure1_treatment_subpanel(
    results_by_biomarker: dict,
    out_path: str | Path,
    row_layout: list[tuple[str, str]],
    start_letter: str = "a",
    show_column_headers: bool = True,
):
    """
    Save one 8-panel subfigure for Figure 1.
    Layout:
    - 2 columns: North / South
    - 4 rows: biomarker-month pairs
    - single shared legend
    - panel lettering can continue from a custom starting letter
    - column headers can optionally be hidden
    """
    days_grid = np.linspace(3, 10, 200)
    out_path = Path(out_path)

    fig_width_in = mm_to_inches(174)
    fig_height_in = mm_to_inches(234)

    tree_color = "#00A651"   # green
    ci_color = "#87CEFA"     # light blue
    mean_color = "#0066CC"   # blue

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.linewidth": 0.8,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, axes = plt.subplots(
            nrows=4,
            ncols=2,
            figsize=(fig_width_in, fig_height_in),
            squeeze=False,
        )

        fig.subplots_adjust(
            left=0.135,
            right=0.995,
            top=0.968,
            bottom=0.140,
            hspace=0.46,
            wspace=0.26,
        )

        row_ypos = {
            0: 0.50,
            1: 0.50,
            2: 0.57,
            3: 0.43,
        }
        phenol_panel_b_ypos = {
            2: 0.50,  # m, n
            3: 0.49,  # o, p
        }

        letter_idx = ascii_lowercase.index(start_letter)

        for row_idx, (biomarker, month) in enumerate(row_layout):
            for col_idx, side in enumerate(FIGURE1_COLUMN_LAYOUT):
                ax = axes[row_idx, col_idx]
                style_axis_for_journal(ax)

                group_key = f"{month}__{side}"
                y_label = get_y_label_en(biomarker)

                ax.text(
                    0.04,
                    1.03,
                    ascii_lowercase[letter_idx],
                    transform=ax.transAxes,
                    fontsize=9,
                    fontweight="bold",
                    ha="left",
                    va="bottom",
                )
                letter_idx += 1

                ax.set_xlabel("Days after heat shock", fontsize=9)
                ax.set_ylabel(y_label, fontsize=9.5, linespacing=0.95)

                y_label_pos = row_ypos[row_idx]

                # Apply only to Figure 1 second block (i...p) and only to Phenols
                if start_letter == "i" and biomarker == "Fenoli" and row_idx in phenol_panel_b_ypos:
                    y_label_pos = phenol_panel_b_ypos[row_idx]

                ax.yaxis.set_label_coords(-0.135, y_label_pos)

                ax.set_xlim(3, 10.5)
                ax.set_xticks(np.arange(3, 11, 1))

                if biomarker not in results_by_biomarker:
                    ax.axis("off")
                    continue

                result = results_by_biomarker[biomarker]
                d = result["d"]
                idata = result["idata"]
                tree_table = result["tree_table"]
                group_levels = result["group_levels"]

                if group_key not in group_levels:
                    ax.axis("off")
                    continue

                group_obs = d[d["group_key"].astype(str) == group_key].copy()
                tree_ids = sorted(group_obs["arbore"].dropna().unique())[:5]

                first_tree = True
                local_y_max = 0.0

                for tree_id in tree_ids:
                    tree_obs = group_obs[group_obs["arbore"] == tree_id].sort_values("ziua")
                    y_obs = np.clip(tree_obs["y"].to_numpy(dtype=float), 0.0, None)

                    if len(y_obs):
                        local_y_max = max(local_y_max, float(np.max(y_obs)))

                    ax.plot(
                        tree_obs["ziua"],
                        y_obs,
                        color=tree_color,
                        linewidth=0.7,
                        marker="o",
                        markersize=2.2,
                        markerfacecolor=tree_color,
                        markeredgecolor=tree_color,
                        markeredgewidth=0.5,
                        alpha=0.95,
                        label="Observed trees" if first_tree else None,
                        zorder=3,
                    )
                    first_tree = False

                curve_samples = compute_group_curve_samples(
                    idata=idata,
                    tree_table=tree_table,
                    group_levels=group_levels,
                    group_key=group_key,
                    days_grid=days_grid,
                )

                mean_curve = curve_samples.mean(axis=0)
                lo_curve = np.quantile(curve_samples, 0.025, axis=0)
                hi_curve = np.quantile(curve_samples, 0.975, axis=0)

                mean_curve = np.clip(mean_curve, 0.0, None)
                lo_curve = np.clip(lo_curve, 0.0, None)
                hi_curve = np.clip(hi_curve, 0.0, None)

                if len(mean_curve):
                    local_y_max = max(local_y_max, float(np.max(mean_curve)))
                if len(hi_curve):
                    local_y_max = max(local_y_max, float(np.max(hi_curve)))

                ax.fill_between(
                    days_grid,
                    lo_curve,
                    hi_curve,
                    color=ci_color,
                    alpha=0.45,
                    label="95% credible interval",
                    zorder=1,
                )

                ax.plot(
                    days_grid,
                    mean_curve,
                    color=mean_color,
                    linewidth=2.8,
                    linestyle="-",
                    label="Posterior mean",
                    zorder=2,
                )

                upper = 1.05 * local_y_max if local_y_max > 0 else 1.0
                ax.set_ylim(0.0, upper)

                ax.yaxis.set_major_locator(LinearLocator(6))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

        # Column headers only for the first continuation block
        if show_column_headers:
            for col_idx, side in enumerate(FIGURE1_COLUMN_LAYOUT):
                bbox = axes[0, col_idx].get_position()
                x_center = 0.5 * (bbox.x0 + bbox.x1)
                fig.text(
                    x_center,
                    bbox.y1 + 0.012,
                    "North" if side == "nord" else "South",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    fontweight="bold",
                )

        # Month labels
        for row_idx, (_, month) in enumerate(row_layout):
            bbox = axes[row_idx, 0].get_position()
            y_center = 0.5 * (bbox.y0 + bbox.y1)
            fig.text(
                0.018,
                y_center,
                MONTH_LABELS_EN[month],
                rotation=90,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
            )

        legend_handles = [
            Line2D(
                [0], [0],
                color=tree_color,
                linewidth=0.7,
                marker="o",
                markersize=4,
                markerfacecolor=tree_color,
                markeredgecolor=tree_color,
                label="Observed trees",
            ),
            Line2D(
                [0], [0],
                color=mean_color,
                linewidth=2.8,
                linestyle="-",
                label="Posterior mean",
            ),
            Line2D(
                [0], [0],
                color=ci_color,
                linewidth=8,
                alpha=0.45,
                label="95% credible interval",
            ),
        ]

        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.038),
            ncol=3,
            frameon=False,
            fontsize=9,
            handlelength=2.5,
            columnspacing=1.5,
            handletextpad=0.7,
        )

        save_tif_only(fig, out_path)
        plt.close(fig)

def save_figure2_treatment_subpanel(
    results_by_biomarker: dict,
    treatment: str,
    out_path: str | Path,
):
    """
    Figure 2 for one treatment only.
    Layout 4x2 like Figure 1:
    - rows = biomarkers
    - columns = June / August
    Each panel compares North vs South for the selected month.
    """
    days_grid = np.linspace(3, 10, 200)
    months = ["iunie", "august"]
    biomarker_rows = DEFAULT_BIOMARKERS

    legend_handles = [
        Line2D([0], [0], color="green", linewidth=2.2, label="North mean"),
        Line2D([0], [0], color="blue", linewidth=2.2, label="South mean"),
        Line2D([0], [0], color="gray", linewidth=2.2, linestyle="--", label="Difference"),
        Line2D([0], [0], color="lightgray", linewidth=8, alpha=0.55, label="95% credible interval"),
    ]

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.linewidth": 0.8,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, axes = create_4x2_canvas_like_figure1()
        letter_idx = 0

        figure2_row_ypos = {
            0: 0.50,
            1: 0.50,
            2: 0.53,  # e, f
            3: 0.47,  # g, h
        }

        for row_idx, biomarker in enumerate(biomarker_rows):
            for col_idx, month in enumerate(months):
                ax = axes[row_idx, col_idx]
                style_axis_for_journal(ax)

                ax.text(
                    0.04, 1.03, ascii_lowercase[letter_idx],
                    transform=ax.transAxes,
                    fontsize=9,
                    fontweight="bold",
                    ha="left",
                    va="bottom",
                )
                letter_idx += 1

                ax.set_xlabel("Days after heat shock", fontsize=9)
                ax.set_ylabel(get_y_label_en(biomarker), fontsize=9.5, linespacing=0.95)
                ax.yaxis.set_label_coords(-0.135, figure2_row_ypos[row_idx])

                ax.set_xlim(3, 10.5)
                ax.set_xticks(np.arange(3, 11, 1))

                result = results_by_biomarker.get(biomarker)
                if result is None:
                    ax.axis("off")
                    continue

                idata = result["idata"]
                tree_table = result["tree_table"]
                group_levels = result["group_levels"]

                north_key = f"{month}__nord"
                south_key = f"{month}__sud"

                if north_key not in group_levels or south_key not in group_levels:
                    ax.axis("off")
                    continue

                north_samples = compute_group_curve_samples(idata, tree_table, group_levels, north_key, days_grid)
                south_samples = compute_group_curve_samples(idata, tree_table, group_levels, south_key, days_grid)
                diff_samples = north_samples - south_samples

                north_mean = north_samples.mean(axis=0)
                south_mean = south_samples.mean(axis=0)
                diff_mean = diff_samples.mean(axis=0)
                diff_lo = np.quantile(diff_samples, 0.025, axis=0)
                diff_hi = np.quantile(diff_samples, 0.975, axis=0)

                ax.fill_between(days_grid, diff_lo, diff_hi, color="lightgray", alpha=0.55, zorder=1)
                ax.plot(days_grid, north_mean, color="green", linewidth=2.2, zorder=3)
                ax.plot(days_grid, south_mean, color="blue", linewidth=2.2, zorder=3)
                ax.plot(days_grid, diff_mean, color="gray", linewidth=2.2, linestyle="--", zorder=2)
                ax.axhline(0.0, color="black", linewidth=1.0, linestyle=":")

                ymin = float(min(np.min(diff_lo), np.min(north_mean), np.min(south_mean), np.min(diff_mean)))
                ymax = float(max(np.max(diff_hi), np.max(north_mean), np.max(south_mean), np.max(diff_mean)))
                pad = 0.05 * (ymax - ymin) if ymax > ymin else 1.0
                ax.set_ylim(ymin - pad, ymax + pad)

                ax.yaxis.set_major_locator(LinearLocator(6))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

        add_4x2_column_headers_like_figure1(
            fig, axes, [MONTH_LABELS_EN[m] for m in months]
        )

        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.038),
            ncol=2,
            frameon=False,
            fontsize=9,
            handlelength=2.5,
            columnspacing=1.5,
            handletextpad=0.7,
        )

        save_tif_only(fig, out_path)
        plt.close(fig)
        
def save_figure3_treatment_subpanel(
    results_by_biomarker: dict,
    treatment: str,
    out_path: str | Path,
):
    """
    Figure 3 for one treatment only.
    Layout 4x2 like Figure 1:
    - rows = biomarkers
    - columns = June / August
    Each panel shows posterior k distributions for North vs South.
    """
    months = ["iunie", "august"]
    biomarker_rows = DEFAULT_BIOMARKERS

    legend_handles = [
        Line2D([0], [0], color="green", linewidth=2.2, label="North"),
        Line2D([0], [0], color="blue", linewidth=2.2, label="South"),
        Line2D([0], [0], color="green", linewidth=1.6, linestyle="--", label="North mean"),
        Line2D([0], [0], color="blue", linewidth=1.6, linestyle="--", label="South mean"),
    ]

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.linewidth": 0.8,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, axes = create_4x2_canvas_like_figure1()
        letter_idx = 0

        figure3_row_ypos = {
            0: 0.50,
            1: 0.50,
            2: 0.50,  # e, f
            3: 0.50,  # g, h
        }

        for row_idx, biomarker in enumerate(biomarker_rows):
            for col_idx, month in enumerate(months):
                ax = axes[row_idx, col_idx]
                style_axis_for_journal(ax)

                ax.text(
                    0.04, 1.03, ascii_lowercase[letter_idx],
                    transform=ax.transAxes,
                    fontsize=9,
                    fontweight="bold",
                    ha="left",
                    va="bottom",
                )
                letter_idx += 1

                ax.set_xlabel(r"Recovery rate $k$ (day$^{-1}$)", fontsize=9)
                ax.set_ylabel("Posterior density", fontsize=9.5, linespacing=0.95)
                ax.yaxis.set_label_coords(-0.135, figure3_row_ypos[row_idx])

                result = results_by_biomarker.get(biomarker)
                if result is None:
                    ax.axis("off")
                    continue

                idata = result["idata"]
                group_levels = result["group_levels"]
                posterior = idata.posterior
                k_group = stack_samples(posterior["k_group"], "group")

                north_key = f"{month}__nord"
                south_key = f"{month}__sud"

                if north_key not in group_levels or south_key not in group_levels:
                    ax.axis("off")
                    continue

                north_idx = group_levels.index(north_key)
                south_idx = group_levels.index(south_key)

                north_samples = k_group[:, north_idx]
                south_samples = k_group[:, south_idx]

                x_n, d_n = simple_kde(north_samples)
                x_s, d_s = simple_kde(south_samples)

                ax.plot(x_n, d_n, color="green", linewidth=2.2)
                ax.plot(x_s, d_s, color="blue", linewidth=2.2)
                ax.axvline(np.mean(north_samples), color="green", linestyle="--", linewidth=1.6)
                ax.axvline(np.mean(south_samples), color="blue", linestyle="--", linewidth=1.6)

                xmax = max(float(np.max(x_n)), float(np.max(x_s)))
                ymax = max(float(np.max(d_n)), float(np.max(d_s)))
                ax.set_xlim(0.0, 1.02 * xmax if xmax > 0 else 1.0)
                ax.set_ylim(0.0, 1.08 * ymax if ymax > 0 else 1.0)

                ax.yaxis.set_major_locator(LinearLocator(6))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

        add_4x2_column_headers_like_figure1(
            fig, axes, [MONTH_LABELS_EN[m] for m in months]
        )

        fig3_left_labels = ["MDA", "Catalase", "Ascorbic acid", "Phenols"]
        add_4x2_left_labels_like_figure1(
            fig, axes, fig3_left_labels, x=0.018
        )

        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.038),
            ncol=2,
            frameon=False,
            fontsize=9,
            handlelength=2.5,
            columnspacing=1.5,
            handletextpad=0.7,
        )

        save_tif_only(fig, out_path)
        plt.close(fig)
        
def save_figure4_treatment_subpanel(
    results_by_biomarker: dict,
    treatment: str,
    out_path: str | Path,
):
    """
    Figure 4 for one treatment only.
    Layout 4x2 like Figure 1:
    - rows = biomarkers
    - columns = North / South
    Each panel compares June vs August for the selected side.
    """
    sides = ["nord", "sud"]
    days_grid = np.linspace(3, 10, 200)
    biomarker_rows = DEFAULT_BIOMARKERS

    legend_handles = [
        Line2D([0], [0], color="green", linewidth=2.2, label="June mean"),
        Line2D([0], [0], color="blue", linewidth=2.2, label="August mean"),
        Line2D([0], [0], color="gray", linewidth=2.2, linestyle="--", label="Difference"),
        Line2D([0], [0], color="lightgray", linewidth=8, alpha=0.55, label="95% credible interval"),
    ]

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.linewidth": 0.8,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, axes = create_4x2_canvas_like_figure1()
        letter_idx = 0

        figure4_row_ypos = {
            0: 0.50,
            1: 0.50,
            2: 0.53,  # e, f
            3: 0.47,  # g, h
        }

        for row_idx, biomarker in enumerate(biomarker_rows):
            for col_idx, side in enumerate(sides):
                ax = axes[row_idx, col_idx]
                style_axis_for_journal(ax)

                ax.text(
                    0.04, 1.03, ascii_lowercase[letter_idx],
                    transform=ax.transAxes,
                    fontsize=9,
                    fontweight="bold",
                    ha="left",
                    va="bottom",
                )
                letter_idx += 1

                ax.set_xlabel("Days after heat shock", fontsize=9)
                ax.set_ylabel(get_y_label_en(biomarker), fontsize=9.5, linespacing=0.95)
                ax.yaxis.set_label_coords(-0.135, figure4_row_ypos[row_idx])

                ax.set_xlim(3, 10.5)
                ax.set_xticks(np.arange(3, 11, 1))

                result = results_by_biomarker.get(biomarker)
                if result is None:
                    ax.axis("off")
                    continue

                idata = result["idata"]
                tree_table = result["tree_table"]
                group_levels = result["group_levels"]

                june_key = f"iunie__{side}"
                august_key = f"august__{side}"

                if june_key not in group_levels or august_key not in group_levels:
                    ax.axis("off")
                    continue

                june_samples = compute_group_curve_samples(idata, tree_table, group_levels, june_key, days_grid)
                august_samples = compute_group_curve_samples(idata, tree_table, group_levels, august_key, days_grid)
                diff_samples = june_samples - august_samples

                june_mean = june_samples.mean(axis=0)
                august_mean = august_samples.mean(axis=0)
                diff_mean = diff_samples.mean(axis=0)
                diff_lo = np.quantile(diff_samples, 0.025, axis=0)
                diff_hi = np.quantile(diff_samples, 0.975, axis=0)

                ax.fill_between(days_grid, diff_lo, diff_hi, color="lightgray", alpha=0.55, zorder=1)
                ax.plot(days_grid, june_mean, color="green", linewidth=2.2, zorder=3)
                ax.plot(days_grid, august_mean, color="blue", linewidth=2.2, zorder=3)
                ax.plot(days_grid, diff_mean, color="gray", linewidth=2.2, linestyle="--", zorder=2)
                ax.axhline(0.0, color="black", linewidth=1.0, linestyle=":")

                ymin = float(min(np.min(diff_lo), np.min(june_mean), np.min(august_mean), np.min(diff_mean)))
                ymax = float(max(np.max(diff_hi), np.max(june_mean), np.max(august_mean), np.max(diff_mean)))
                pad = 0.05 * (ymax - ymin) if ymax > ymin else 1.0
                ax.set_ylim(ymin - pad, ymax + pad)

                ax.yaxis.set_major_locator(LinearLocator(6))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

        add_4x2_column_headers_like_figure1(
            fig, axes, [SIDE_LABELS_EN[s] for s in sides]
        )

        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.038),
            ncol=2,
            frameon=False,
            fontsize=9,
            handlelength=2.5,
            columnspacing=1.5,
            handletextpad=0.7,
        )

        save_tif_only(fig, out_path)
        plt.close(fig)

def save_figure5_treatment_subpanel(
    results_by_biomarker: dict,
    treatment: str,
    out_path: str | Path,
):
    """
    Figure 5 for one treatment only.
    Layout 4x2 like Figure 1:
    - rows = biomarkers
    - columns = North / South
    Each panel shows posterior k distributions for June vs August.
    """
    sides = ["nord", "sud"]
    biomarker_rows = DEFAULT_BIOMARKERS

    legend_handles = [
        Line2D([0], [0], color="green", linewidth=2.2, label="June"),
        Line2D([0], [0], color="blue", linewidth=2.2, label="August"),
        Line2D([0], [0], color="green", linewidth=1.6, linestyle="--", label="June mean"),
        Line2D([0], [0], color="blue", linewidth=1.6, linestyle="--", label="August mean"),
    ]

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.linewidth": 0.8,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, axes = create_4x2_canvas_like_figure1()
        letter_idx = 0

        figure5_row_ypos = {
            0: 0.50,
            1: 0.50,
            2: 0.50,  # e, f
            3: 0.50,  # g, h
        }

        for row_idx, biomarker in enumerate(biomarker_rows):
            for col_idx, side in enumerate(sides):
                ax = axes[row_idx, col_idx]
                style_axis_for_journal(ax)

                ax.text(
                    0.04, 1.03, ascii_lowercase[letter_idx],
                    transform=ax.transAxes,
                    fontsize=9,
                    fontweight="bold",
                    ha="left",
                    va="bottom",
                )
                letter_idx += 1

                ax.set_xlabel(r"Recovery rate $k$ (day$^{-1}$)", fontsize=9)
                ax.set_ylabel("Posterior density", fontsize=9.5, linespacing=0.95)
                ax.yaxis.set_label_coords(-0.135, figure5_row_ypos[row_idx])

                result = results_by_biomarker.get(biomarker)
                if result is None:
                    ax.axis("off")
                    continue

                idata = result["idata"]
                group_levels = result["group_levels"]
                posterior = idata.posterior
                k_group = stack_samples(posterior["k_group"], "group")

                june_key = f"iunie__{side}"
                august_key = f"august__{side}"

                if june_key not in group_levels or august_key not in group_levels:
                    ax.axis("off")
                    continue

                june_idx = group_levels.index(june_key)
                august_idx = group_levels.index(august_key)

                june_samples = k_group[:, june_idx]
                august_samples = k_group[:, august_idx]

                x_j, d_j = simple_kde(june_samples)
                x_a, d_a = simple_kde(august_samples)

                ax.plot(x_j, d_j, color="green", linewidth=2.2)
                ax.plot(x_a, d_a, color="blue", linewidth=2.2)
                ax.axvline(np.mean(june_samples), color="green", linestyle="--", linewidth=1.6)
                ax.axvline(np.mean(august_samples), color="blue", linestyle="--", linewidth=1.6)

                xmax = max(float(np.max(x_j)), float(np.max(x_a)))
                ymax = max(float(np.max(d_j)), float(np.max(d_a)))
                ax.set_xlim(0.0, 1.02 * xmax if xmax > 0 else 1.0)
                ax.set_ylim(0.0, 1.08 * ymax if ymax > 0 else 1.0)

                ax.yaxis.set_major_locator(LinearLocator(6))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

        add_4x2_column_headers_like_figure1(
            fig, axes, [SIDE_LABELS_EN[s] for s in sides]
        )

        fig5_left_labels = ["MDA", "Catalase", "Ascorbic acid", "Phenols"]
        add_4x2_left_labels_like_figure1(
            fig, axes, fig5_left_labels, x=0.018
        )

        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.038),
            ncol=2,
            frameon=False,
            fontsize=9,
            handlelength=2.5,
            columnspacing=1.5,
            handletextpad=0.7,
        )

        save_tif_only(fig, out_path)
        plt.close(fig)
        
# =========================
# Main analysis
# =========================
def run_analysis(
    xlsx_path: str | Path,
    out_dir: str | Path,
    biomarkers=None,
    treatments=None,
    draws: int = 1500,
    tune: int = 1500,
    chains: int = 4,
    cores: int = 4,
    target_accept: float = 0.95,
    random_seed: int = 123,
):
    if biomarkers is None:
        biomarkers = DEFAULT_BIOMARKERS
    if treatments is None:
        treatments = DEFAULT_TREATMENTS

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_dir = out_dir / "plots"
    fig1_dir = plot_dir / "figure1_temporal_trajectories"
    fig2_dir = plot_dir / "figure2_phase_differences"
    fig3_dir = plot_dir / "figure3_posterior_k"
    fig4_dir = plot_dir / "figure4_month_differences"
    fig5_dir = plot_dir / "figure5_posterior_k_months"

    plot_dir.mkdir(exist_ok=True)
    fig1_dir.mkdir(parents=True, exist_ok=True)
    fig2_dir.mkdir(parents=True, exist_ok=True)
    fig3_dir.mkdir(parents=True, exist_ok=True)
    fig4_dir.mkdir(parents=True, exist_ok=True)
    fig5_dir.mkdir(parents=True, exist_ok=True)

    df = load_statistica_sheet(xlsx_path)

    # Cache di tutti i risultati del modello, organizzata per treatment -> biomarker
    figure_cache = {treatment: {} for treatment in treatments}

    for biomarker in biomarkers:
        for treatment in treatments:
            print(f"\n=== Running: biomarker={biomarker}, treatment={treatment} ===")
            d, tree_table, group_levels = build_model_dataframe(df, biomarker, treatment)

            if d.empty:
                warnings.warn(f"No data for biomarker={biomarker}, treatment={treatment}. Skipping.")
                continue

            model, idata = fit_hierarchical_exponential_model(
                d=d,
                tree_table=tree_table,
                group_levels=group_levels,
                draws=draws,
                tune=tune,
                chains=chains,
                cores=cores,
                target_accept=target_accept,
                random_seed=random_seed,
            )

            figure_cache[treatment][biomarker] = {
                "d": d.copy(),
                "idata": idata,
                "tree_table": tree_table.copy(),
                "group_levels": list(group_levels),
                "model": model,
            }
    # =========================
    # Figure 1
    # =========================
    for treatment in treatments:
        if treatment not in figure_cache or len(figure_cache[treatment]) == 0:
            continue

        safe_treat = treatment.replace(" ", "_")

        # First block: MDA + Catalase -> a ... h
        panel_a_biomarkers = {
            biomarker: figure_cache[treatment][biomarker]
            for biomarker in [b for b, _ in FIGURE1_PANEL_A_LAYOUT]
            if biomarker in figure_cache[treatment]
        }
        if len(panel_a_biomarkers) > 0:
            save_figure1_treatment_subpanel(
                results_by_biomarker=panel_a_biomarkers,
                out_path=fig1_dir / f"figure1a_panel_{safe_treat}",
                row_layout=FIGURE1_PANEL_A_LAYOUT,
                start_letter="a",
                show_column_headers=True,
            )

        # Second block: Ascorbic acid + Phenolic -> i ... p
        panel_b_biomarkers = {
            biomarker: figure_cache[treatment][biomarker]
            for biomarker in [b for b, _ in FIGURE1_PANEL_B_LAYOUT]
            if biomarker in figure_cache[treatment]
        }
        if len(panel_b_biomarkers) > 0:
            save_figure1_treatment_subpanel(
                results_by_biomarker=panel_b_biomarkers,
                out_path=fig1_dir / f"figure1b_panel_{safe_treat}",
                row_layout=FIGURE1_PANEL_B_LAYOUT,
                start_letter="i",
                show_column_headers=False,
            )

    # =========================
    # Figure 2, 3, 4, 5
    # One 4x2 panel per treatment, same style as Figure 1
    # =========================
    for treatment in treatments:
        if treatment not in figure_cache or len(figure_cache[treatment]) == 0:
            continue

        safe_treat = treatment.replace(" ", "_")
        results_by_biomarker = figure_cache[treatment]

        save_figure2_treatment_subpanel(
            results_by_biomarker=results_by_biomarker,
            treatment=treatment,
            out_path=fig2_dir / f"figure2_panel_{safe_treat}",
        )

        save_figure3_treatment_subpanel(
            results_by_biomarker=results_by_biomarker,
            treatment=treatment,
            out_path=fig3_dir / f"figure3_panel_{safe_treat}",
        )

        save_figure4_treatment_subpanel(
            results_by_biomarker=results_by_biomarker,
            treatment=treatment,
            out_path=fig4_dir / f"figure4_panel_{safe_treat}",
        )

        save_figure5_treatment_subpanel(
            results_by_biomarker=results_by_biomarker,
            treatment=treatment,
            out_path=fig5_dir / f"figure5_panel_{safe_treat}",
        )

    print("\nDone. Files written to:", out_dir)
# =========================
# Command-line interface
# =========================
def parse_args():
    parser = argparse.ArgumentParser(description="Hierarchical Bayesian analysis for the biomarker data in 'Statistica'.")
    parser.add_argument("--xlsx", type=str, default="iunie-iulie statistica.xlsx", help="Path to the Excel file")
    parser.add_argument("--out", type=str, default="bayesian_outputs", help="Output directory")
    parser.add_argument("--biomarkers", nargs="*", default=DEFAULT_BIOMARKERS, help="Subset of biomarkers to run")
    parser.add_argument("--treatments", nargs="*", default=DEFAULT_TREATMENTS, help="Subset of treatments to run")
    parser.add_argument("--draws", type=int, default=1500)
    parser.add_argument("--tune", type=int, default=1500)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--target_accept", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_analysis(
        xlsx_path=args.xlsx,
        out_dir=args.out,
        biomarkers=args.biomarkers,
        treatments=args.treatments,
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        cores=args.cores,
        target_accept=args.target_accept,
        random_seed=args.seed,
    )
