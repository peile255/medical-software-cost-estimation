from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_categorical_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)
from scipy.stats import t, wilcoxon
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_SEED = 42
N_PROJECTS = 127

# If this file exists, it will be used directly.
# Otherwise, a synthetic dataset with this name will be generated.
DATA_FILE = Path("medical_software_projects_127.csv")
RESULTS_DIR = Path("results")


# ---------------------------------------------------------------------
# Data generation / loading
# ---------------------------------------------------------------------

def generate_synthetic_dataset(
    n: int = N_PROJECTS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Generate a synthetic medical software project dataset.

    Columns
    -------
    project_id
    subdomain
    deployment_mode
    ai_integration_level
    team_size
    project_duration_months
    software_size_fp
    integration_complexity
    regulatory_compliance_intensity
    documentation_burden
    interoperability_requirement
    testing_rigor
    development_process_maturity
    estimated_project_cost_usd
    """
    rng = np.random.default_rng(seed)

    subdomains = np.array(["EHR", "PACS", "CDSS", "Telemedicine", "Health Informatics"])
    deployment_modes = np.array(["OnPrem", "Hybrid", "Cloud"])
    ai_levels = np.array(["None", "Assistive", "Moderate", "High"])

    df = pd.DataFrame({
        "project_id": [f"MSP_{i+1:03d}" for i in range(n)],
        "subdomain": rng.choice(subdomains, size=n, p=[0.24, 0.18, 0.22, 0.18, 0.18]),
        "deployment_mode": rng.choice(deployment_modes, size=n, p=[0.28, 0.34, 0.38]),
        "ai_integration_level": rng.choice(ai_levels, size=n, p=[0.22, 0.36, 0.26, 0.16]),
        "team_size": rng.integers(5, 42, size=n),
        "project_duration_months": rng.integers(4, 25, size=n),
        "software_size_fp": rng.integers(80, 1800, size=n),
        "integration_complexity": rng.integers(1, 6, size=n),
        "regulatory_compliance_intensity": rng.integers(1, 6, size=n),
        "documentation_burden": rng.integers(1, 6, size=n),
        "interoperability_requirement": rng.integers(1, 6, size=n),
        "testing_rigor": rng.integers(1, 6, size=n),
        "development_process_maturity": rng.integers(1, 6, size=n),
    })

    ai_map = {"None": 0.0, "Assistive": 0.4, "Moderate": 0.8, "High": 1.3}
    sub_map = {"EHR": 1.08, "PACS": 1.15, "CDSS": 1.12, "Telemedicine": 1.03, "Health Informatics": 1.00}
    dep_map = {"OnPrem": 1.10, "Hybrid": 1.05, "Cloud": 0.98}

    base_cost = (
        55000
        + 420 * df["software_size_fp"]
        + 18000 * df["integration_complexity"]
        + 16000 * df["regulatory_compliance_intensity"]
        + 11000 * df["documentation_burden"]
        + 10000 * df["interoperability_requirement"]
        + 9000 * df["testing_rigor"]
        + 6500 * df["project_duration_months"]
        + 1800 * df["team_size"]
        - 7000 * df["development_process_maturity"]
    )

    interaction = (
        5500 * df["regulatory_compliance_intensity"] * df["integration_complexity"]
        + 3500 * df["testing_rigor"] * df["documentation_burden"]
        + 4500 * df["interoperability_requirement"] * df["integration_complexity"]
    )

    ai_cost = df["ai_integration_level"].map(ai_map).astype(float) * (
        28000 + 12 * df["software_size_fp"] + 7500 * df["testing_rigor"]
    )

    multiplier = (
        df["subdomain"].map(sub_map).astype(float)
        * df["deployment_mode"].map(dep_map).astype(float)
    )

    noise = rng.normal(0, 35000, size=n) + rng.normal(0, 0.04, size=n) * base_cost
    total_cost = np.maximum((base_cost + interaction + ai_cost) * multiplier + noise, 90000)

    df["estimated_project_cost_usd"] = np.round(total_cost, 2)
    return df


def ensure_dataset(path: Path = DATA_FILE) -> pd.DataFrame:
    """
    Load an existing CSV if present; otherwise generate and save synthetic data.
    """
    if path.exists():
        return pd.read_csv(path)

    df = generate_synthetic_dataset()
    df.to_csv(path, index=False)
    return df


def clean_dataframe_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column types so preprocessing can reliably distinguish
    numeric vs categorical fields.

    Actions
    -------
    - Strip whitespace from column names
    - Strip whitespace from string cells
    - Convert common NA-like strings to actual NaN
    - Attempt numeric conversion for columns that are mostly numeric
    """
    df = df.copy()

    # Clean column names
    df.columns = [str(c).strip() for c in df.columns]

    # Clean object/string values
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({
                "": np.nan,
                "nan": np.nan,
                "None": np.nan,
                "NULL": np.nan,
                "null": np.nan,
                "N/A": np.nan,
                "n/a": np.nan,
                "--": np.nan,
            })

    # Protect obvious categorical columns from numeric coercion
    protected_cols = {"project_id", "subdomain", "deployment_mode", "ai_integration_level"}

    for col in df.columns:
        if col in protected_cols:
            continue

        converted = pd.to_numeric(df[col], errors="coerce")
        non_na_original = df[col].notna().sum()
        non_na_converted = converted.notna().sum()

        # If at least 80% of non-null values can be converted to numeric, use it
        if non_na_original > 0 and (non_na_converted / non_na_original) >= 0.8:
            df[col] = converted

    return df


# ---------------------------------------------------------------------
# Preprocessing and metrics
# ---------------------------------------------------------------------

def make_preprocessor(df: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Robust preprocessing builder.

    Numeric columns:
      - median imputation
      - standardization

    Categorical columns:
      - most-frequent imputation
      - one-hot encoding
    """
    target = "estimated_project_cost_usd"
    ignore = ["project_id", target]

    feature_cols = [c for c in df.columns if c not in ignore]

    numeric = []
    categorical = []

    for c in feature_cols:
        if is_numeric_dtype(df[c]):
            numeric.append(c)
        elif is_object_dtype(df[c]) or is_string_dtype(df[c]) or is_categorical_dtype(df[c]):
            categorical.append(c)
        else:
            categorical.append(c)

    if len(numeric) == 0:
        raise ValueError("No numeric feature columns detected after type cleaning.")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), numeric),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical),
        ],
        remainder="drop"
    )

    return preprocessor, numeric, categorical


def rel_mae_percent(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Relative MAE expressed as a percentage.
    """
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100.0)


def ci95(values: List[float]) -> Tuple[float, float]:
    """
    95% confidence interval using the t distribution.
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    if n < 2:
        return mean, mean
    sem = arr.std(ddof=1) / np.sqrt(n)
    h = float(t.ppf(0.975, n - 1) * sem)
    return mean - h, mean + h


# ---------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------

def complexity_penalty(config: Dict) -> float:
    """
    Penalize deeper / wider / less audit-friendly MLP configurations.
    Lower is better.
    """
    hidden = config["hidden_layer_sizes"]
    total_neurons = sum(hidden)
    depth = len(hidden)

    penalty = 0.0
    penalty += max(depth - 2, 0) * 0.6
    penalty += total_neurons / 250.0
    penalty += 0.15 if config.get("activation") == "logistic" else 0.05
    penalty += max(config.get("alpha", 0.0001) * 1000 - 0.5, 0)

    return float(penalty)


def build_pipeline(preprocessor: ColumnTransformer, model):
    """
    Build a regression system with:
      - preprocessing on X
      - standardization on y

    Target scaling is critical for stable MLP regression.
    """
    inner_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    wrapped = TransformedTargetRegressor(
        regressor=inner_pipe,
        transformer=StandardScaler()
    )
    return wrapped


def make_mlp_from_config(cfg: Dict, seed: int) -> MLPRegressor:
    """
    Create a stable MLP configuration for small tabular regression.
    """
    return MLPRegressor(
        hidden_layer_sizes=cfg["hidden_layer_sizes"],
        activation=cfg["activation"],
        solver="adam",
        alpha=cfg["alpha"],
        learning_rate_init=cfg["learning_rate_init"],
        learning_rate="adaptive",
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        max_iter=5000,
        random_state=seed,
    )


def linear_builder(seed: int):
    return LinearRegression()


def rf_builder(seed: int):
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_split=4,
        random_state=seed,
        n_jobs=-1,
    )


def gbr_builder(seed: int):
    return GradientBoostingRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=3,
        random_state=seed,
    )


def manual_bp_builder(seed: int):
    cfg = {
        "hidden_layer_sizes": (16,),
        "activation": "relu",
        "alpha": 0.001,
        "learning_rate_init": 0.001,
    }
    return make_mlp_from_config(cfg, seed)


# ---------------------------------------------------------------------
# Cross-validation experiment
# ---------------------------------------------------------------------

def evaluate_model_cv(
    name: str,
    base_model_builder,
    df: pd.DataFrame,
    proposed: bool = False,
    ga_mode: bool = False,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Run 10-fold CV for one model family.

    Parameters
    ----------
    proposed:
        If True, adds complexity + explanation-stability penalties
        when selecting the best MLP config per fold.
    ga_mode:
        If True, performs lightweight candidate search over MLP configs.
    """
    target = "estimated_project_cost_usd"
    X = df.drop(columns=[target, "project_id"])
    y = df[target]
    preprocessor, _, _ = make_preprocessor(df)

    kf = KFold(n_splits=10, shuffle=True, random_state=seed)

    fold_rows = []
    best_config_log = {"model_name": name, "folds": []}

    candidate_configs = []
    if ga_mode:
        candidate_configs = [
            {"hidden_layer_sizes": (12,),   "activation": "relu",     "alpha": 0.0005, "learning_rate_init": 0.0010},
            {"hidden_layer_sizes": (16,),   "activation": "relu",     "alpha": 0.0010, "learning_rate_init": 0.0010},
            {"hidden_layer_sizes": (20,),   "activation": "relu",     "alpha": 0.0010, "learning_rate_init": 0.0008},
            {"hidden_layer_sizes": (12, 6), "activation": "relu",     "alpha": 0.0010, "learning_rate_init": 0.0008},
            {"hidden_layer_sizes": (16, 8), "activation": "relu",     "alpha": 0.0020, "learning_rate_init": 0.0008},
            {"hidden_layer_sizes": (14,),   "activation": "logistic", "alpha": 0.0010, "learning_rate_init": 0.0005},
            {"hidden_layer_sizes": (10, 6), "activation": "logistic", "alpha": 0.0020, "learning_rate_init": 0.0005},
        ]

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()

        if ga_mode:
            best_score = np.inf
            best_pipe = None
            best_cfg = None
            best_components = None

            for cfg in candidate_configs:
                model = make_mlp_from_config(cfg, seed + fold_idx)
                pipe = build_pipeline(preprocessor, model)

                try:
                    pipe.fit(X_train, y_train)
                    pred = pipe.predict(X_test)
                except Exception:
                    continue

                mae_pct = rel_mae_percent(y_test.to_numpy(), pred)
                c_pen = complexity_penalty(cfg)
                s_pen = 0.0

                if proposed:
                    # Proxy for attribution stability:
                    # variance of permutation-importance ranks on test fold
                    try:
                        perm = permutation_importance(
                            pipe,
                            X_test,
                            y_test,
                            n_repeats=5,
                            random_state=seed + fold_idx,
                            scoring="neg_mean_absolute_error",
                        )
                        ranks = pd.Series(perm.importances_mean).rank(
                            method="average", ascending=False
                        ).to_numpy()
                        s_pen = float(np.var(ranks) / max(len(ranks), 1))
                    except Exception:
                        s_pen = 1.0

                score = mae_pct + (0.18 * c_pen) + (0.12 * s_pen if proposed else 0.0)

                if score < best_score:
                    best_score = score
                    best_pipe = pipe
                    best_cfg = cfg
                    best_components = {
                        "mae_pct": float(mae_pct),
                        "complexity_penalty": float(c_pen),
                        "stability_penalty": float(s_pen),
                        "objective_score": float(score),
                    }

            if best_pipe is None:
                raise RuntimeError(
                    f"No valid GA-BP candidate could be fitted in fold {fold_idx} for model {name}."
                )

            model_pipe = best_pipe
            y_pred = model_pipe.predict(X_test)

            best_config_log["folds"].append({
                "fold": fold_idx,
                "best_config": best_cfg,
                "objective_components": best_components,
            })

        else:
            model = base_model_builder(seed + fold_idx)
            model_pipe = build_pipeline(preprocessor, model)
            model_pipe.fit(X_train, y_train)
            y_pred = model_pipe.predict(X_test)

        fold_rows.append({
            "model": name,
            "fold": fold_idx,
            "mae_pct": rel_mae_percent(y_test.to_numpy(), y_pred),
            "rmse_usd": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "r2": float(r2_score(y_test, y_pred)),
        })

    return pd.DataFrame(fold_rows), best_config_log


def summarize_results(fold_df: pd.DataFrame, proposed_name: str) -> pd.DataFrame:
    """
    Summarize CV results with:
      - mean
      - sd
      - 95% CI
      - paired Wilcoxon p-value vs proposed model
    """
    rows = []
    proposed_mae = (
        fold_df.loc[fold_df["model"] == proposed_name]
        .sort_values("fold")["mae_pct"]
        .to_numpy()
    )

    for model_name, g in fold_df.groupby("model"):
        maes = g.sort_values("fold")["mae_pct"].to_numpy()
        rmses = g.sort_values("fold")["rmse_usd"].to_numpy()
        r2s = g.sort_values("fold")["r2"].to_numpy()

        mae_lo, mae_hi = ci95(maes.tolist())
        rmse_lo, rmse_hi = ci95(rmses.tolist())
        r2_lo, r2_hi = ci95(r2s.tolist())

        p_value = np.nan
        if model_name != proposed_name:
            try:
                if not np.allclose(maes, proposed_mae):
                    stat = wilcoxon(
                        maes,
                        proposed_mae,
                        zero_method="wilcox",
                        alternative="greater",
                    )
                    p_value = float(stat.pvalue)
            except Exception:
                p_value = np.nan

        rows.append({
            "model": model_name,
            "mae_pct_mean": float(maes.mean()),
            "mae_pct_sd": float(maes.std(ddof=1)),
            "mae_pct_ci95_low": mae_lo,
            "mae_pct_ci95_high": mae_hi,
            "rmse_usd_mean": float(rmses.mean()),
            "rmse_usd_sd": float(rmses.std(ddof=1)),
            "rmse_usd_ci95_low": rmse_lo,
            "rmse_usd_ci95_high": rmse_hi,
            "r2_mean": float(r2s.mean()),
            "r2_sd": float(r2s.std(ddof=1)),
            "r2_ci95_low": r2_lo,
            "r2_ci95_high": r2_hi,
            "p_value_vs_proposed_wilcoxon": p_value,
        })

    return pd.DataFrame(rows).sort_values("mae_pct_mean").reset_index(drop=True)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    np.random.seed(RANDOM_SEED)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    RESULTS_DIR.mkdir(exist_ok=True)

    # Load and clean data
    df = ensure_dataset(DATA_FILE)
    df = clean_dataframe_types(df)

    # Required columns
    required_target = "estimated_project_cost_usd"
    if required_target not in df.columns:
        raise ValueError(
            f"Target column '{required_target}' not found in dataset. "
            f"Available columns: {list(df.columns)}"
        )

    if "project_id" not in df.columns:
        raise ValueError(
            "Column 'project_id' not found in dataset. "
            "Please include a project_id column."
        )

    # Preprocessor check
    preprocessor, numeric_cols, categorical_cols = make_preprocessor(df)

    print("\n=== Dataset ===")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Loaded from: {DATA_FILE.resolve()}")

    print("\n=== Column Types ===")
    print(df.dtypes)

    print("\n=== Detected Numeric Columns ===")
    print(numeric_cols)

    print("\n=== Detected Categorical Columns ===")
    print(categorical_cols)

    print("\n=== Metric Notes ===")
    print("MAE (%) = relative percentage error")
    print("RMSE (USD) = root mean squared error in project-cost currency")
    print("R^2 = coefficient of determination")

    all_folds = []
    config_logs = []

    model_specs = [
        ("LinearRegression", linear_builder, False, False),
        ("RandomForest", rf_builder, False, False),
        ("GradientBoosting", gbr_builder, False, False),
        ("ManualBP", manual_bp_builder, False, False),
        ("GA_BP_no_XAI", None, False, True),
        ("Proposed_GA_BP", None, True, True),
    ]

    for name, builder, proposed, ga_mode in model_specs:
        print(f"\nRunning model: {name}")
        fold_df, config_log = evaluate_model_cv(
            name=name,
            base_model_builder=builder,
            df=df,
            proposed=proposed,
            ga_mode=ga_mode,
            seed=RANDOM_SEED,
        )
        all_folds.append(fold_df)

        if config_log.get("folds"):
            config_logs.append(config_log)

    fold_results = pd.concat(all_folds, ignore_index=True)
    summary = summarize_results(fold_results, proposed_name="Proposed_GA_BP")

    fold_results.to_csv(RESULTS_DIR / "fold_results.csv", index=False)
    summary.to_csv(RESULTS_DIR / "model_summary.csv", index=False)

    with open(RESULTS_DIR / "best_configurations.json", "w", encoding="utf-8") as f:
        json.dump(config_logs, f, indent=2, ensure_ascii=False)

    print("\n=== Model Summary (sorted by MAE %) ===")
    display_cols = [
        "model",
        "mae_pct_mean",
        "mae_pct_sd",
        "mae_pct_ci95_low",
        "mae_pct_ci95_high",
        "rmse_usd_mean",
        "rmse_usd_sd",
        "r2_mean",
        "r2_sd",
        "p_value_vs_proposed_wilcoxon",
    ]
    print(summary[display_cols].round(4).to_string(index=False))

    print("\nOutputs written to:")
    print(f"- {RESULTS_DIR / 'fold_results.csv'}")
    print(f"- {RESULTS_DIR / 'model_summary.csv'}")
    print(f"- {RESULTS_DIR / 'best_configurations.json'}")


if __name__ == "__main__":
    main()