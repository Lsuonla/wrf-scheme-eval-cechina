import pandas as pd
import numpy as np
import pymc as pm
import arviz as az
import os
import re

USE_NUMPYRO = True
try:
    import numpyro
except ImportError:
    USE_NUMPYRO = False
    print("⚠️ 未安装 numpyro，使用默认 NUTS。加速: pip install numpyro jax jaxlib")

INPUT_CSV = r"D:\Data\WRF_sens_plots\Taylor_diagrams\all_comparison_china.csv"
OUTPUT_DIR = r"D:\Data\VScode\PythonCode"
TARGET_DOM = "d02"

N_CHAINS = 6
N_CORES  = 6
N_DRAWS_MAIN, N_TUNE_MAIN = 10000, 8000

MP_MAP  = {'6': 1, '8': 2, '10': 3}
CU_MAP  = {'3': 1, '11': 2, '14': 3}
PBL_MAP = {'1': 1, '5': 2, '7': 3}

MP_NAME  = {1: 'WSM6',   2: 'Thompson', 3: 'Morrison'}
CU_NAME  = {1: 'GF',     2: 'MSKF',     3: 'KSAS'}
PBL_NAME = {1: 'YSU',    2: 'MYNN',     3: 'ACM2'}

# ================= 实验组合编号映射 =================
_COMBO_TABLE = {
    'C1':  ('WSM6', 'GF', 'YSU'),  'C2':  ('WSM6', 'GF', 'MYNN'), 'C3':  ('WSM6', 'GF', 'ACM2'),
    'C4':  ('WSM6', 'MSKF', 'YSU'),  'C5':  ('WSM6', 'MSKF', 'MYNN'), 'C6':  ('WSM6', 'MSKF', 'ACM2'),
    'C7':  ('WSM6', 'KSAS', 'YSU'),  'C8':  ('WSM6', 'KSAS', 'MYNN'), 'C9':  ('WSM6', 'KSAS', 'ACM2'),
    'C10': ('Thompson', 'GF', 'YSU'),  'C11': ('Thompson', 'GF', 'MYNN'), 'C12': ('Thompson', 'GF', 'ACM2'),
    'C13': ('Thompson', 'MSKF', 'YSU'),  'C14': ('Thompson', 'MSKF', 'MYNN'), 'C15': ('Thompson', 'MSKF', 'ACM2'),
    'C16': ('Thompson', 'KSAS', 'YSU'),  'C17': ('Thompson', 'KSAS', 'MYNN'), 'C18': ('Thompson', 'KSAS', 'ACM2'),
    'C19': ('Morrison', 'GF', 'YSU'),  'C20': ('Morrison', 'GF', 'MYNN'), 'C21': ('Morrison', 'GF', 'ACM2'),
    'C22': ('Morrison', 'MSKF', 'YSU'),  'C23': ('Morrison', 'MSKF', 'MYNN'), 'C24': ('Morrison', 'MSKF', 'ACM2'),
    'C25': ('Morrison', 'KSAS', 'YSU'),  'C26': ('Morrison', 'KSAS', 'MYNN'), 'C27': ('Morrison', 'KSAS', 'ACM2'),
}
_MP_CODE  = {'WSM6': 6,  'Thompson': 8,  'Morrison': 10}
_CU_CODE  = {'GF': 3,    'MSKF': 11,     'KSAS': 14}
_PBL_CODE = {'YSU': 1,   'MYNN': 5,      'ACM2': 7}

_C_TO_CODES = {}
for _cname, (_mp, _cu, _pbl) in _COMBO_TABLE.items():
    _C_TO_CODES[_cname] = (str(_MP_CODE[_mp]), str(_CU_CODE[_cu]), str(_PBL_CODE[_pbl]))

def exp_to_c(exp):
    s = str(exp).strip()
    nums = re.findall(r'\d+', s)
    if len(nums) >= 3:
        tup = (int(nums[0]), int(nums[1]), int(nums[2]))
        for k, v in _COMBO_TABLE.items():
            if (_MP_CODE[v[0]], _CU_CODE[v[1]], _PBL_CODE[v[2]]) == tup:
                return k
    return s

def _exp_sort_key(s):
    m = re.search(r'\d+', str(s))
    return int(m.group()) if m else 10 ** 9

def orth_contrasts(x):
    m = 2.0
    return x - m, (x - m) ** 2 - 2.0 / 3.0

def scale_unit_ms(x):
    return x / np.sqrt(np.mean(x ** 2))

def build_design_matrix(exps, mp_map, cu_map, pbl_map):
    mp_lv  = np.array([mp_map[_C_TO_CODES[e][0]]  for e in exps])
    cu_lv  = np.array([cu_map[_C_TO_CODES[e][1]]  for e in exps])
    pbl_lv = np.array([pbl_map[_C_TO_CODES[e][2]] for e in exps])

    mp_L, mp_Q   = orth_contrasts(mp_lv);  mp_L, mp_Q   = scale_unit_ms(mp_L), scale_unit_ms(mp_Q)
    cu_L, cu_Q   = orth_contrasts(cu_lv);  cu_L, cu_Q   = scale_unit_ms(cu_L), scale_unit_ms(cu_Q)
    pbl_L, pbl_Q = orth_contrasts(pbl_lv); pbl_L, pbl_Q = scale_unit_ms(pbl_L), scale_unit_ms(pbl_Q)

    cols = [mp_L, mp_Q, cu_L, cu_Q, pbl_L, pbl_Q]
    labels = ['MP_L', 'MP_Q', 'CU_L', 'CU_Q', 'PBL_L', 'PBL_Q']
    main_idx = list(range(6))

    pair_groups = {'MP×CU': (0,1,2,3), 'MP×PBL': (0,1,4,5), 'CU×PBL': (2,3,4,5)}
    two_way_idx = {}
    for name, (i_L, i_Q, j_L, j_Q) in pair_groups.items():
        n1, n2 = name.split('×')
        idxs = []
        for a, an in [(i_L,'L'),(i_Q,'Q')]:
            for b, bn in [(j_L,'L'),(j_Q,'Q')]:
                cols.append(cols[a] * cols[b])
                labels.append(f"{n1}_{an}×{n2}_{bn}")
                idxs.append(len(cols)-1)
        two_way_idx[name] = idxs

    three_way_idx = []
    for a, an in [(0,'L'),(1,'Q')]:
        for b, bn in [(2,'L'),(3,'Q')]:
            for c, cn in [(4,'L'),(5,'Q')]:
                cols.append(cols[a] * cols[b] * cols[c])
                labels.append(f"MP_{an}×CU_{bn}×PBL_{cn}")
                three_way_idx.append(len(cols)-1)

    Z = np.column_stack(cols)
    return Z, labels, main_idx, two_way_idx, three_way_idx, mp_lv, cu_lv, pbl_lv

def critic_weights(X):
    sigma = np.std(X, axis=0, ddof=1)
    p = X.shape[1]
    corr = np.corrcoef(X, rowvar=False)
    h = np.array([np.sum(1 - np.abs(corr[j, :])) - (1 - np.abs(corr[j, j])) for j in range(p)])
    return (sigma * h) / np.sum(sigma * h)

def topsis_scores(X, w):
    Zn = X / np.sqrt(np.sum(X ** 2, axis=0, keepdims=True))
    V = Zn * w.reshape(1, -1)
    A_plus, A_minus = np.max(V, axis=0), np.min(V, axis=0)
    Dp = np.sqrt(np.sum((V - A_plus) ** 2, axis=1))
    Dm = np.sqrt(np.sum((V - A_minus) ** 2, axis=1))
    return Dm / (Dp + Dm)

def fit_group_r2d2(Z, Y, n_main, n_two, n_three, multi_output, n_draws, n_tune, n_chains, n_cores, seed=42):
    p_eff = Z.shape[1]
    with pm.Model() as model:
        intercept = pm.Normal('intercept', mu=0, sigma=5)
        R2 = pm.Beta('R2', alpha=5.0, beta=2.0)
        W_group = pm.Dirichlet('W_group', a=np.ones(3))
        W_main  = pm.Dirichlet('W_main',  a=np.ones(n_main))
        W_two   = pm.Dirichlet('W_two',   a=np.ones(n_two))
        W_three = pm.Dirichlet('W_three', a=np.ones(n_three))
        W = pm.Deterministic('W', pm.math.concatenate([W_group[0]*W_main, W_group[1]*W_two, W_group[2]*W_three]))
        beta = pm.Normal('beta', mu=0, sigma=pm.math.sqrt(R2 * W), shape=p_eff)
        base_sigma = pm.math.sqrt(1 - R2)
        mu = intercept + pm.math.dot(Z, beta)
        if multi_output:
            n_vars = Y.shape[1]
            sigma_j = pm.HalfNormal('sigma_j', sigma=base_sigma, shape=n_vars)
            pm.Normal('y_obs', mu=mu[:, None], sigma=sigma_j[None, :], observed=Y)
        else:
            pm.Deterministic('sigma_noise', base_sigma)
            pm.Normal('y_obs', mu=mu, sigma=base_sigma, observed=Y)
        sample_kwargs = dict(draws=n_draws, tune=n_tune, chains=n_chains, cores=n_cores,
                             target_accept=0.95, random_seed=seed, return_inferencedata=True, progressbar=True)
        if USE_NUMPYRO: sample_kwargs['nuts_sampler'] = 'numpyro'
        trace = pm.sample(**sample_kwargs)
    return trace, model

def get_yhat_samples(Z, trace):
    beta = trace.posterior['beta'].values.reshape(-1, Z.shape[1])
    intercept = trace.posterior['intercept'].values.reshape(-1)
    return intercept[None, :] + Z @ beta.T

def summarise_from_beta(beta_samples, groups):
    ss = beta_samples ** 2
    total = ss.sum(axis=1, keepdims=True)
    total = np.where(total > 0, total, 1.0)
    out = {}
    for name, idxs in groups.items():
        c = ss[:, idxs].sum(axis=1) / total[:, 0]
        out[name] = {'median': float(np.median(c)), 'mean': float(np.mean(c)),
                     'lo': float(np.percentile(c, 5)), 'hi': float(np.percentile(c, 95))}
    return out

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_csv(INPUT_CSV, dtype={'exp': str})
    df['exp'] = df['exp'].map(exp_to_c)
    filtered = df[df['dom'] == TARGET_DOM].copy()

    pivot = filtered.pivot_table(index='exp', columns='var', values='kge', aggfunc='mean')
    target_vars = sorted(pivot.columns.tolist())
    pivot = pivot[target_vars]
    exps = np.asarray(sorted(pivot.index.values, key=_exp_sort_key))
    pivot = pivot.loc[exps]
    X_all = pivot.values
    n_runs, n_vars = X_all.shape

    w_comb = critic_weights(X_all)
    C_comb = topsis_scores(X_all, w_comb)

    # 保存图1必要数据
    pd.DataFrame({'Variable': target_vars, 'Weight': w_comb}).to_csv(os.path.join(OUTPUT_DIR, "1_critic_weights.csv"), index=False)
    pd.DataFrame({'Exp': exps, 'Score': C_comb}).to_csv(os.path.join(OUTPUT_DIR, "1_topsis_scores.csv"), index=False)
    
    # ⭐️ 修改核心：导出所有实验的 KGE 数据，以便绘图脚本支持动态计算前 N 名/倒数 N 名的均值
    pd.DataFrame({
        'Exp': np.repeat(exps, n_vars),
        'Var': target_vars * len(exps),
        'KGE': X_all.flatten()
    }).to_csv(os.path.join(OUTPUT_DIR, "1_radar_data.csv"), index=False)

    # 贝叶斯拟合
    Z, labels, main_idx, two_way_idx, three_way_idx, mp_lv, cu_lv, pbl_lv = build_design_matrix(exps, MP_MAP, CU_MAP, PBL_MAP)
    n_main, n_two, n_three = 6, 12, 8
    y_main_scaled = (C_comb - C_comb.mean()) / C_comb.std(ddof=1)
    trace_main, _ = fit_group_r2d2(Z, y_main_scaled, n_main, n_two, n_three, False, N_DRAWS_MAIN, N_TUNE_MAIN, N_CHAINS, N_CORES)

    beta_scaled = trace_main.posterior['beta'].values.reshape(-1, Z.shape[1])
    beta_raw = beta_scaled * C_comb.std(ddof=1)
    sig = ((beta_scaled > 0).mean(axis=0) >= 0.9) | ((beta_scaled < 0).mean(axis=0) >= 0.9)

    groups = {'MP': [0,1], 'CU': [2,3], 'PBL': [4,5], 'MP×CU': two_way_idx['MP×CU'], 
              'MP×PBL': two_way_idx['MP×PBL'], 'CU×PBL': two_way_idx['CU×PBL'], 'Three-way': three_way_idx}
    contrib_main = summarise_from_beta(beta_scaled, groups)
    major = {'Main': main_idx, 'Two-way': (two_way_idx['MP×CU'] + two_way_idx['MP×PBL'] + two_way_idx['CU×PBL']), 'Three-way': three_way_idx}
    
    # 保存图2必要数据
    rows_contrib = []
    for k, v in contrib_main.items():
        rows_contrib.append({'Type': 'Sub', 'Name': k, 'Median': v['median'], 'Lo': v['lo'], 'Hi': v['hi']})
    for name, idxs in major.items():
        s = (beta_scaled[:, idxs] ** 2).sum(axis=1) / (beta_scaled ** 2).sum(axis=1)
        rows_contrib.append({'Type': 'Main', 'Name': name, 'Median': np.median(s), 'Lo': np.percentile(s, 5), 'Hi': np.percentile(s, 95)})
    pd.DataFrame(rows_contrib).to_csv(os.path.join(OUTPUT_DIR, "2_contributions.csv"), index=False)

    pd.DataFrame({
        'Label': labels, 'Mean': beta_raw.mean(axis=0),
        'Low': np.percentile(beta_raw, 5, axis=0), 'High': np.percentile(beta_raw, 95, axis=0),
        'Sig': sig
    }).to_csv(os.path.join(OUTPUT_DIR, "2_forest_plot.csv"), index=False)

    pair_defs = [('MP×CU', mp_lv, cu_lv, MP_NAME, CU_NAME),
                 ('MP×PBL', mp_lv, pbl_lv, MP_NAME, PBL_NAME),
                 ('CU×PBL', cu_lv, pbl_lv, CU_NAME, PBL_NAME)]
    yhat_main = get_yhat_samples(Z, trace_main)
    rows_heat = []
    for name, f1, f2, lb1, lb2 in pair_defs:
        for l1 in [1, 2, 3]:
            for l2 in [1, 2, 3]:
                mask = (f1 == l1) & (f2 == l2)
                val = np.median(yhat_main[mask].mean(axis=0))
                rows_heat.append({'Matrix': name, 'Row': lb1[l1], 'Col': lb2[l2], 'Value': val})
    pd.DataFrame(rows_heat).to_csv(os.path.join(OUTPUT_DIR, "2_heatmaps.csv"), index=False)

    print(f"✅ 计算完成，数据已导出至: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()
