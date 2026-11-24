import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, LabelEncoder
)
from utils.display import console


def read_table(path):
    # on lit selon le CONTENU du fichier, pas l'extension (.xls ici = CSV)
    if not os.path.exists(path):
        console.print(f'[bold red]Error:[/bold red] {path} does not exist.')
        sys.exit(1)
    if path.endswith('.parquet'):
        return pd.read_parquet(path)
    with open(path, 'rb') as f:
        magic = f.read(4)
    if magic in (b'PK\x03\x04', b'\xd0\xcf\x11\xe0'):  # vrai Excel
        return pd.read_excel(path)
    return pd.read_csv(path)


def _is_identifier(name, s):
    # identifiant = unique par ligne ET (nom finissant par 'id' OU colonne texte)
    unique_per_row = s.nunique(dropna=False) == len(s)
    named_id = re.search(r'id$', name, flags=re.IGNORECASE) is not None
    return unique_per_row and (named_id or not pd.api.types.is_numeric_dtype(s))


def clean_dataframe(df, drop_cols=None):
    df = df.copy()
    dropped = list(drop_cols or [])
    for c in df.columns:
        if c in dropped:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].astype(str).str.strip().replace({'': np.nan, 'nan': np.nan})
            as_num = pd.to_numeric(s, errors='coerce')
            if as_num.notna().sum() >= 0.9 * s.notna().sum():  # nombre écrit en texte
                console.print(f'[yellow]Colonne {c} convertie en numérique.[/yellow]')
                df[c] = as_num
            else:
                df[c] = s
        if _is_identifier(c, df[c]):
            console.print(f'[yellow]Colonne {c} = identifiant, supprimée.[/yellow]')
            dropped.append(c)
    df = df.drop(columns=dropped)
    info = {'dropped': dropped,
            'numeric_cols': [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]}
    return df, info


def load_dataset(data_path, target_col=None, drop_cols=None):
    df = read_table(data_path)
    y, label_encoder = None, None
    if target_col:
        if target_col not in df.columns:
            console.print(f'[bold red]Error:[/bold red] {target_col} not found.')
            sys.exit(1)
        y_series = df[target_col]
        if y_series.isna().any():
            console.print(f'[bold red]Error:[/bold red] target {target_col} contains missing values.')
            sys.exit(1)
        df = df.drop(columns=[target_col])   # la cible ne reste JAMAIS dans X
        if pd.api.types.is_numeric_dtype(y_series):
            y = y_series.to_numpy()
        else:
            label_encoder = LabelEncoder()    # cible texte -> 0, 1, 2...
            y = label_encoder.fit_transform(y_series.astype(str).to_numpy())
    raw_columns = df.columns.tolist()
    X_df, info = clean_dataframe(df, drop_cols)
    info['raw_columns'] = raw_columns
    return X_df, y, label_encoder, info


def build_preprocessor(X_df, scaler_type='standard'):
    scalers = {'standard': StandardScaler(), 'minmax': MinMaxScaler(), 'robust': RobustScaler()}
    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')),
                         ('scaler', scalers.get(scaler_type, StandardScaler()))])
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                         ('onehot', OneHotEncoder(drop='if_binary', handle_unknown='ignore',
                                                  sparse_output=False))])
    return ColumnTransformer([('num', num_pipe, num_cols), ('cat', cat_pipe, cat_cols)])


def parse_new_sample(text, info):
    values = [v.strip() for v in text.strip().strip('[]').split(',')]
    cols = info['raw_columns']
    if len(values) != len(cols):
        console.print(f'[bold red]Error:[/bold red] {len(values)} valeurs, {len(cols)} attendues : {cols}')
        sys.exit(1)
    row = pd.DataFrame([values], columns=cols).drop(columns=info['dropped'])
    for c in info['numeric_cols']:
        row[c] = pd.to_numeric(row[c], errors='coerce')
    return row