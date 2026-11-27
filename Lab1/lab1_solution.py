"""Лабораторная работа 1: предсказание RiskScore линейной регрессией.
Скриптовая версия ноутбука lab1.ipynb - тот же пайплайн одним файлом.
Запуск: python lab1_solution.py  (данные ищутся в data/, ../data/ или lab1/data/)

Этапы: очистка -> EDA -> свои инструменты (нормализация, метрики, МНК с L2) ->
двухрежимная структура данных -> финальная модель -> кросс-валидация -> submission.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LinearRegression as SkLinearRegression, Ridge
from sklearn.metrics import mean_squared_error

SEED = 42
TARGET = 'RiskScore'
np.random.seed(SEED)
pd.set_option('display.width', 200, 'display.max_columns', 60)

# ---------- данные ----------
DATA = None
for p in [Path('data'), Path('../data'), Path('lab1/data')]:
    if (p / 'train.csv').exists():
        DATA = p
        break
assert DATA is not None, 'не нашёл папку с train.csv'

raw_train = pd.read_csv(DATA / 'train.csv')
test = pd.read_csv(DATA / 'test.csv')
sample = pd.read_csv(DATA / 'ex.csv')
assert TARGET in raw_train and TARGET not in test
assert test['ID'].equals(sample['ID'])


def clean_train(df):
    """удаляет пустые строки, дубликаты, заглушки таргета и строки с пропусками"""
    log = {}
    df = df.dropna(how='all'); log['без пустых строк'] = len(df)
    df = df.drop_duplicates(); log['без дубликатов'] = len(df)
    df = df[df[TARGET].abs() < 1000]; log['без заглушек таргета'] = len(df)
    df = df.dropna(); log['без строк с пропусками'] = len(df)
    return df.reset_index(drop=True), log


train, clean_log = clean_train(raw_train)
y_all_ = train[TARGET].to_numpy(float)
print(pd.Series(clean_log).to_string())
assert train.isna().sum().sum() == 0 and not train.duplicated().any()

# ---------- нормализация и метрики ----------
class ZScoreScaler:
    """z = (x - среднее_train) / сигма_train"""
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def mse(y_true, y_pred):
    return float(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)

# ---------- МНК с L2 (аналитическое решение) ----------
class LinearRegression:
    """МНК с аналитическим решением для штрафов None и l2 (нормальное уравнение)"""

    def __init__(self, penalty=None, lam=0.0):
        if penalty not in (None, 'l2'):
            raise ValueError(f'аналитически решаются только None и l2, пришло: {penalty}')
        self.penalty, self.lam = penalty, lam

    def fit(self, X, y):
        X = np.asarray(X, dtype=float); y = np.asarray(y, float).ravel()
        n, m = X.shape
        self.x_mean_, self.y_mean_ = X.mean(axis=0), y.mean()
        Xc, yc = X - self.x_mean_, y - self.y_mean_
        A = Xc.T @ Xc
        if self.penalty == 'l2':
            A = A + n * self.lam * np.eye(m)
        self.coef_ = np.linalg.solve(A + 1e-10 * np.eye(m), Xc.T @ yc)
        self.intercept_ = self.y_mean_ - self.x_mean_ @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


def ols_l2(X, y, lam=0.0):
    """МНК, при lam>0 добавляет n*lam*I на диагональ"""
    n0 = len(y)
    A = X.T @ X + (n0 * lam * np.eye(X.shape[1]) if lam > 0 else 0)
    try:
        return np.linalg.solve(A, X.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, X.T @ y, rcond=None)[0]

# ---------- зачем регуляризация: МНК против Ridge на всех признаках ----------
feat_num = [c for c in train.select_dtypes('number').columns if c != TARGET]
X_all = pd.concat([train[feat_num], pd.get_dummies(train[['EmploymentStatus', 'EducationLevel',
    'HomeOwnershipStatus', 'MaritalStatus', 'LoanPurpose']], dtype=float)], axis=1).to_numpy(float)

def cv_mse(make_model, X, y, idx=None):
    """5-fold CV, нормализация внутри фолда (без утечки)"""
    if idx is None:
        idx = np.arange(len(y))
    oof = np.zeros(len(y))
    for fold in np.array_split(idx, 5):
        tr = np.setdiff1d(idx, fold)
        sc = ZScoreScaler().fit(X[tr])
        model = make_model()
        model.fit(sc.transform(X[tr]), y[tr])
        oof[fold] = model.predict(sc.transform(X[fold]))
    return mse(y[idx], oof[idx])


rng_sub = np.random.default_rng(SEED)
sub600 = rng_sub.choice(len(y_all_), 600, replace=False)
print('600 строк, все признаки:')
print('  МНК без штрафа : MSE = %.2f' % cv_mse(lambda: SkLinearRegression(), X_all, y_all_, sub600))
for lam in [0.1, 0.3, 1.0, 3.0]:
    print(f'  Ridge lam={lam:4.1f}  : MSE = {cv_mse(lambda l=lam: LinearRegression(penalty="l2", lam=l), X_all, y_all_, sub600):.2f}')
print('вся выборка (9332 строки):')
print('  МНК без штрафа : MSE = %.2f' % cv_mse(lambda: SkLinearRegression(), X_all, y_all_))
print(f'  Ridge lam=0.1  : MSE = {cv_mse(lambda: LinearRegression(penalty="l2", lam=0.1), X_all, y_all_):.2f}')

# ---------- скоринговая карта: отбор порогов на круглых значениях ----------
THRESHOLD_GRID = {
    'CreditScore': np.arange(600, 751, 50), 'DebtToIncomeRatio': np.arange(.2, .51, .1),
    'AnnualIncome': [30000, 50000, 80000, 120000], 'NetWorth': [50000, 100000, 250000, 500000, 1000000],
    'CreditCardUtilizationRate': [.2, .4, .6], 'LengthOfCreditHistory': [3, 5, 7, 10],
}


def scorecard_features(d):
    """индикаторы порогов скоринговой карты + три бинарных признака"""
    columns = {f'{col}>={t:g}': (d[col].to_numpy(float) >= t).astype(float)
               for col, grid in THRESHOLD_GRID.items() for t in grid}
    columns['BankruptcyHistory'] = d['BankruptcyHistory'].to_numpy(float)
    columns['PreviousLoanDefaults'] = d['PreviousLoanDefaults'].to_numpy(float)
    columns['Employed'] = (d['EmploymentStatus'] == 'Employed').to_numpy(float)
    return pd.DataFrame(columns, index=d.index)


def scorecard_em(d, y):
    """EM: МНК при текущих метках полос -> каждой строке ближайшая полоса -> повторять"""
    A = np.column_stack([np.ones(len(y)), scorecard_features(d).to_numpy()])
    kappa, labels = 0.36, None
    w = ols_l2(A, y / (1 + kappa * (y > np.median(y))))
    for _ in range(25):
        S = A @ w
        new_labels = (np.abs(y - S * (1 + kappa)) < np.abs(y - S)).astype(float)
        if labels is not None and (new_labels == labels).all():
            break
        labels = new_labels
        for _ in range(3):
            w = ols_l2(A * (1 + kappa * labels)[:, None], y)
            kappa = ols_l2((labels * (A @ w))[:, None], y - A @ w)[0]
    return A, w, kappa, labels


A_card, w_card, kappa, b = scorecard_em(train, y_all_)
S_card = A_card @ w_card
print(f'\nkappa = {kappa:.3f} | доля верхней полосы = {b.mean():.3f} | '
      f'MSE при известной полосе = {mse(y_all_, S_card * (1 + kappa * b)):.3f}')

# ---------- финальная двухрежимная модель ----------
CARD_CUTS = {c: tuple(sorted(t for t in g)) for c, g in THRESHOLD_GRID.items()}
INDEX_COLUMNS = ['CreditScore', 'MonthlyIncome', 'TotalDebtToIncomeRatio', 'LoanAmount', 'InterestRate',
                 'BankruptcyHistory', 'PreviousLoanDefaults', 'PaymentHistory', 'LengthOfCreditHistory',
                 'NetWorth', 'Age', 'Experience']


def card_matrix(frame):
    counts = [np.searchsorted(cuts, frame[name], side='right') for name, cuts in CARD_CUTS.items()]
    return np.column_stack([np.ones(len(frame)), *counts, frame['BankruptcyHistory'],
                            frame['PreviousLoanDefaults'], frame['EmploymentStatus'].eq('Employed')]).astype(float)


def index_matrix(frame):
    age = frame['Age'].to_numpy()
    return np.column_stack([frame[INDEX_COLUMNS].to_numpy(float),
                            frame['EmploymentStatus'].eq('Unemployed'),
                            frame['HomeOwnershipStatus'].isin(['Own', 'Mortgage']),
                            *[frame['EducationLevel'].eq(l) for l in ('Associate', 'Bachelor', 'Master', 'Doctorate')],
                            *[np.maximum(age - cut, 0) for cut in (30, 40, 50, 60)]]).astype(float)


def fit_card(A, y, weights, uplift):
    """взвешенный МНК карты: строка масштабируется на корень из дисперсии её режима"""
    high = 1 + uplift
    row_scale = np.sqrt(1 - weights + weights * high ** 2)
    target = y * (1 - weights + weights * high) / row_scale
    return np.linalg.lstsq(A * row_scale[:, None], target, rcond=None)[0]


def fit_uplift(base, y, weights):
    return np.dot(weights * base, y - base) / np.dot(weights, base ** 2)


def fit_index_reg(B, weights):
    """МНК с L2 по мягким весам полосы + дообучение на строках у границы"""
    B1 = np.column_stack([np.ones(len(B)), B])
    w = ols_l2(B1, weights, 0.001)
    for _ in range(4):
        u = B1 @ w
        near = (0.1 < u) & (u < 0.9)
        if near.sum() <= B1.shape[1]:
            break
        w = ols_l2(B1[near], weights[near], 0.001)
    return w


def two_regime_fit(frame, y):
    """обучение итоговой модели; возвращает функцию предсказания"""
    A = card_matrix(frame)
    B_raw = index_matrix(frame)
    mu_i, sd_i = B_raw.mean(0), B_raw.std(0) + 1e-12
    B = (B_raw - mu_i) / sd_i
    Xg = np.column_stack([np.ones(len(B)), B])

    uplift = 0.36
    weights = (y > np.median(y)).astype(float)
    coef = np.linalg.lstsq(A, y / (1 + uplift * weights), rcond=None)[0]
    for _ in range(25):
        base = A @ coef
        new_weights = (y > base * (1 + uplift / 2)).astype(float)
        if np.array_equal(new_weights, weights):
            break
        weights = new_weights
        for _ in range(3):
            coef = fit_card(A, y, weights, uplift)
            uplift = fit_uplift(A @ coef, y, weights)

    variance = max(np.mean((y - (A @ coef) * (1 + uplift * weights)) ** 2), 1e-8)
    prior_log_odds = np.zeros(len(y))
    idx_w = None
    for _ in range(4):
        for _ in range(10):
            base = A @ coef
            low_error, high_error = (y - base) ** 2, (y - base * (1 + uplift)) ** 2
            weights = expit(prior_log_odds + (low_error - high_error) / (2 * variance))
            coef = fit_card(A, y, weights, uplift)
            uplift = fit_uplift(A @ coef, y, weights)
            variance = max(np.mean((1 - weights) * (y - base) ** 2
                                   + weights * (y - base * (1 + uplift)) ** 2), 1e-8)
        idx_w = fit_index_reg(B, weights)
        prior_log_odds = logit(np.clip(Xg @ idx_w, 0.001, 0.999))

    base_tr = A @ coef
    share_tr = np.clip(Xg @ idx_w, 0, 1)
    w_fin = ols_l2(np.column_stack([base_tr, base_tr * share_tr]), y, 1e-3)  # финальная регрессия с L2

    def predict(frame_te):
        base_te = card_matrix(frame_te) @ coef
        share_te = np.clip(np.column_stack([np.ones(len(frame_te)),
                                            (index_matrix(frame_te) - mu_i) / sd_i]) @ idx_w, 0, 1)
        return np.column_stack([base_te, base_te * share_te]) @ w_fin
    return predict


def kfold_seeds(nn, seeds=(0, 1, 2), k=5):
    for seed in seeds:
        order_ = np.random.default_rng(seed).permutation(nn)
        for fold in np.array_split(order_, k):
            yield np.setdiff1d(order_, fold), fold


n_rows = len(y_all_)
oof = np.zeros(n_rows)
for tr_i, te_i in kfold_seeds(n_rows):
    predict = two_regime_fit(train.iloc[tr_i], y_all_[tr_i])
    oof[te_i] = predict(train.iloc[te_i])
print('\nИтоговая модель, 5-fold x 3 разбиения: CV MSE = %.4f | MAE = %.3f | R2 = %.4f'
      % (mse(y_all_, oof), mae(y_all_, oof), r2(y_all_, oof)))

# ---------- посылка ----------
predict_test = two_regime_fit(train, y_all_)
test_pred = predict_test(test)
pd.DataFrame({'ID': test['ID'], TARGET: test_pred}).to_csv('submission.csv', index=False)

# альтернативные посылки: прогноз одной полосы (если тест собран без разброса полос)
A_full = card_matrix(train)
w_lo = ols_l2(A_full[b < .5], y_all_[b < .5])
w_hi = ols_l2(A_full[b > .5], y_all_[b > .5])
base_te = card_matrix(test)
pd.DataFrame({'ID': test['ID'], TARGET: base_te @ w_lo}).to_csv('submission_lower_band.csv', index=False)
pd.DataFrame({'ID': test['ID'], TARGET: base_te @ w_hi}).to_csv('submission_upper_band.csv', index=False)

saved = pd.read_csv('submission.csv')
assert list(saved.columns) == ['ID', TARGET] and saved['ID'].equals(sample['ID'])
assert saved[TARGET].notna().all() and np.isfinite(saved[TARGET]).all()
print('submission.csv: %s, среднее %.2f, min %.2f, max %.2f'
      % (saved.shape, saved[TARGET].mean(), saved[TARGET].min(), saved[TARGET].max()))
print('сохранены также submission_lower_band.csv и submission_upper_band.csv')
