import joblib
import pandas as pd
import numpy as np
from scipy.stats import randint, uniform
from scipy.stats.mstats import winsorize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from typing import Optional, Tuple
from dataclasses import dataclass, field, asdict
import os
import time

_SAFE_N_JOBS    = min(4, os.cpu_count() or 1)
_MMAP_THRESHOLD = "500M"

# ─────────────────────────────────────────────
# HYPERPARAMETER SEARCH SPACE
# ─────────────────────────────────────────────

PARAM_DISTRIBUTIONS = {
    "clf__max_iter":          randint(100, 600),
    "clf__learning_rate":     uniform(0.01, 0.29),
    "clf__max_depth":         [3, 4, 5, 6, None],
    "clf__min_samples_leaf":  randint(10, 100),
    "clf__max_leaf_nodes":    randint(15, 63),
    "clf__l2_regularization": uniform(0.0, 1.0),
    "clf__max_bins":          [63, 127, 255],
    "clf__class_weight":      [None, "balanced"],
}

# ─────────────────────────────────────────────
# RESULT CONTAINER
# ─────────────────────────────────────────────

@dataclass
class WindowResult:
    train_start  : str
    train_end    : str
    test_start   : str
    test_end     : str
    n_train      : int
    n_test       : int
    roc_auc      : float
    cv_roc_auc   : float          # best in-sample CV score
    best_params  : dict = field(default_factory=dict)
    elapsed_sec  : float = 0.0
    skipped      : bool  = False  # True if window had too few samples
    skip_reason  : str   = ""


def smoother(df, source_col):
    if source_col not in df.columns:
        raise ValueError(f"{source_col} column not found in DataFrame")

    src = df[source_col].astype(float).values
    n = len(src)

    if n < 50:
        raise ValueError("Dataset too small. Provide at least 50 rows.")

    pi = 2 * np.arcsin(1)

    # ==========================================================
    # 1. Smooth (weighted 4-bar smoother)
    # ==========================================================
    smooth = np.convolve(src, [1, 2, 2, 1], mode="same") / 6.0
    return smooth

def rsi(df, source_col):
    gamma = 0.5
    if source_col not in df.columns:
        raise ValueError(f"{source_col} column not found")

    price = df[source_col].astype(float).values
    n = len(price)

    if n < 10:
        raise ValueError("Dataset too small")

    L0 = np.zeros(n)
    L1 = np.zeros(n)
    L2 = np.zeros(n)
    L3 = np.zeros(n)

    # Initialize with first price
    L0[0] = price[0]
    L1[0] = price[0]
    L2[0] = price[0]
    L3[0] = price[0]

    # Recursive Laguerre filter
    for i in range(1, n):
        L0[i] = (1 - gamma) * price[i] + gamma * L0[i - 1]
        L1[i] = -gamma * L0[i] + L0[i - 1] + gamma * L1[i - 1]
        L2[i] = -gamma * L1[i] + L1[i - 1] + gamma * L2[i - 1]
        L3[i] = -gamma * L2[i] + L2[i - 1] + gamma * L3[i - 1]

    CU = np.zeros(n)
    CD = np.zeros(n)

    for i in range(n):
        if L0[i] >= L1[i]:
            CU[i] += L0[i] - L1[i]
        else:
            CD[i] += L1[i] - L0[i]

        if L1[i] >= L2[i]:
            CU[i] += L1[i] - L2[i]
        else:
            CD[i] += L2[i] - L1[i]

        if L2[i] >= L3[i]:
            CU[i] += L2[i] - L3[i]
        else:
            CD[i] += L3[i] - L2[i]

    denom = CU + CD

    lag_rsi = np.divide(
        CU,
        denom,
        out=np.zeros_like(CU),
        where=denom != 0
    )

    return lag_rsi

def chaikin(df):
    df['mfi'] = (df['close'] - df['low']) / (df['high'] - df['low'])
    df['mfv'] = df['mfi'] * df['qvolume']

    df['ad'] = np.zeros(len(df))
    df['ad'] = df['ad'].shift(1).fillna(0) + df['mfv']
    
    df['ewm3'] = df['ad'].ewm(span=3).mean().fillna(0)
    df['ewm10'] = df['ad'].ewm(span=10).mean().fillna(0)
    df['diff'] = df['ewm3'] - df['ewm10']

    return df['diff'].values

def natr(df,lookback):
    result = []
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close']
    shifts = df['close'].shift(1).fillna(0).values

    for i in range(0, len(df)):
        if i != 0:
            atr =(np.max([highs[i] - lows[i], highs[i] - shifts[i], lows[i] - shifts[i]]))
            result.append((atr / closes.iloc[i]) * 100)
        else: result.append(0)
    
    natr = np.convolve(result, np.ones(lookback)/lookback, mode='same')
    
    natr = pd.Series(natr)
    ewm3 = natr.ewm(span=3).mean().fillna(0)
    ewm10 = natr.ewm(span=10).mean().fillna(0)
    diff = ewm3 - ewm10
    return diff.values

def build_features(buffer: pd.DataFrame) -> pd.DataFrame:
    if len(buffer) < 1000: return None

    df = buffer.copy()

    df['qvolume'] = winsorize(df['combined_quote_volume'], limits=(0.01, 0.01))
    df['qvbuy'] = winsorize(df['buy_quote_volume'], limits=(0.01, 0.01))
    df['qvsell'] = winsorize(df['sell_quote_volume'], limits=(0.01, 0.01))
    log_prices = np.log(df[['open', 'high', 'low', 'close', 'qvolume', 'qvbuy', 'qvsell']])
    log_prices.index = pd.to_datetime(df['ts'])
    log_prices = log_prices.sort_index()

    trend = smoother(log_prices, 'close')
    trend_mr = log_prices['close'] - trend
    trend_mr = winsorize(trend_mr, limits=[0.05,0.05])
    log_prices['trend'] = trend_mr

    momentum = rsi(log_prices, 'close')
    log_prices['momentum'] = momentum

    vol = chaikin(log_prices)
    log_prices['vol'] = vol

    volat = natr(log_prices, 10)
    log_prices['volat'] = volat

    log_prices['close1'] = log_prices['close'].shift(1)
    log_prices['close6'] = log_prices['close'].shift(6)

    log_prices['momentum1'] = log_prices['momentum'].shift(1)
    log_prices['momentum3'] = log_prices['momentum'].shift(3)
    log_prices['momentum6'] = log_prices['momentum'].shift(6)

    log_prices['vol1'] = log_prices['vol'].shift(1)

    log_prices['volat1'] = log_prices['volat'].shift(1)
    log_prices['volat2'] = log_prices['volat'].shift()

    log_prices['shift'] = log_prices['close'].shift(-6)
    log_prices['outcome'] = np.where(log_prices['shift'] > log_prices['close'], 1, 0)

    log_prices = log_prices.dropna()

    log_prices['streak'] = np.where(log_prices['close'] > log_prices['close6'], 1, 0)

    model_df = log_prices.drop(columns=['open', 'high', 'low', 'volat1', 'volat2', 'shift', 'outcome'])

    return model_df

def predict(model: Pipeline, features: pd.DataFrame):
    predict = model.predict(features.values)[-1]
    up_proba = model.predict_proba(features.values)[-1][1]

    return predict, up_proba

def _build_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    HistGradientBoostingClassifier(
            random_state=random_state,
            early_stopping=True,
            n_iter_no_change=15,
            validation_fraction=0.1,
            scoring="loss",
            verbose=0,
        )),
    ])

def train_model(
    history: pd.DataFrame,
    n_splits: int = 5,
    n_iter: int = 40,
    n_jobs: int = _SAFE_N_JOBS,
    random_state: int = 42,
    verbose: int = 1,
):
    """
    Fit on a single (X, y) window with RandomizedSearchCV + TimeSeriesSplit.

    Parameters
    ----------
    X            : feature matrix  (n_samples, n_features)
    y            : class labels     (n_samples,)
    n_splits     : TimeSeriesSplit folds
    n_iter       : hyperparameter candidates to evaluate
    n_jobs       : parallel workers — do NOT use -1 on Windows
    random_state : seed
    verbose      : 0 silent / 1 progress / 2 detailed

    Returns
    -------
    search  : fitted RandomizedSearchCV
    results : dict(best_params, best_cv_score, elapsed_sec)
    """

    df = history.copy()
    if len(df) < 400000: return 'provide at least 12 month of history'
    features = build_features(df)
    features['shifted_close'] = features['close'].shift(-6)
    features['outcome'] = np.where(features['shifted_close'] > features['close'], 1, 0)
    features = features.dropna()

    y = features['outcome'].values

    features = features.drop(columns=['shifted_close', 'outcome'])
    
    X = features.values

    search = RandomizedSearchCV(
        estimator=_build_pipeline(random_state),
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring="roc_auc_ovr_weighted",
        refit=True,
        n_jobs=n_jobs,
        random_state=random_state,
        verbose=verbose,
        return_train_score=False,
        pre_dispatch="2*n_jobs",
        error_score="raise",
    )

    if verbose:
        print(f"  RandomizedSearchCV: {n_iter} iters x {n_splits} folds | workers={n_jobs}")
        print(f"  Train: {X.shape[0]:,} samples x {X.shape[1]} features")

    t0 = time.perf_counter()
    with joblib.parallel_config(backend="loky", max_nbytes=_MMAP_THRESHOLD, inner_max_num_threads=1):
        search.fit(X, y)
    elapsed = time.perf_counter() - t0

    results = {
        "best_params":   search.best_params_,
        "best_cv_score": search.best_score_,
        "elapsed_sec":   round(elapsed, 1),
    }

    if verbose:
        print(f"  CV ROC-AUC={search.best_score_:.4f}  ({elapsed:.1f}s)")

    return search.best_estimator_

def save_model(model):
    joblib.dump(model, 'model.joblib')

def load_model():
    model = joblib.load('model.joblib')
    return model