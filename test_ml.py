import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Lasso
from scipy.stats import spearmanr
import os

df = pd.read_excel('PCGITA_metadata.xlsx', sheet_name='PD+HC', header=None)
records = []
for i in range(1, len(df)):
    row = df.iloc[i]
    code = str(row.iloc[0]).strip()
    if not code.startswith('AVP'): continue
    try: mfda = float(row.iloc[10])
    except: continue
    records.append({'code': code, 'mfda': mfda})
meta = pd.DataFrame(records).dropna().reset_index(drop=True)

X_list, y_list = [], []
for _, row in meta.iterrows():
    cache_path = f"results/fresh_run/feature_cache/Vowels__{row['code']}__v30ms_50ov_rqa_13mfcc.npz"
    if os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=True)
        vec, keys = data['vec'], list(data['keys'])
        X_list.append(vec)
        y_list.append(row['mfda'])

X = np.array(X_list)
y = np.array(y_list)

# Filter out DMFCC
filtered_X = []
for vec in X:
    f_vec = [v for k, v in zip(keys, vec) if 'DMFCC' not in k]
    filtered_X.append(f_vec)
X = np.array(filtered_X)
keys = [k for k in keys if 'DMFCC' not in k]

# Test zeroing RQA
rqa_keys = ['RR', 'DET', 'LAM', 'L_max', 'L_mean', 'V_max', 'V_mean', 'TT', 'ENTR', 'Avg_Degree', 'Transitivity', 'Global_Clustering', 'Local_Clustering', 'Density', 'Assortativity', 'Avg_Path_Length', 'Efficiency']

X_zero_rqa = X.copy()
for i, k in enumerate(keys):
    if any(rqa in k for rqa in rqa_keys):
        X_zero_rqa[:, i] = 0.0

pipe = Pipeline([('scaler', StandardScaler()), ('select', SelectKBest(score_func=f_regression, k=10)), ('model', Lasso(max_iter=10000))])
grid = GridSearchCV(pipe, {'model__alpha': [0.01, 0.1, 1.0, 10.0]}, cv=3, scoring='neg_mean_absolute_error', n_jobs=-1)

preds_zero = []
for train, test in LeaveOneOut().split(X_zero_rqa):
    grid.fit(X_zero_rqa[train], y[train])
    preds_zero.append(grid.predict(X_zero_rqa[test])[0])
rho_zero, p = spearmanr(y, preds_zero)
print(f'Zero RQA -> Vowels LASSO rho: {rho_zero:.4f}')

preds_real = []
for train, test in LeaveOneOut().split(X):
    grid.fit(X[train], y[train])
    preds_real.append(grid.predict(X[test])[0])
rho_real, p_real = spearmanr(y, preds_real)
print(f'Real RQA -> Vowels LASSO rho: {rho_real:.4f}')
