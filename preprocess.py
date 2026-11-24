import argparse
import os

import pandas as pd

from utils.data import load_dataset, read_table


def resolve(path):
    # un simple nom de fichier est rangé dans data/
    return path if os.path.dirname(path) else os.path.join('data', path)


def main():
    parser = argparse.ArgumentParser(
        description='Sépare attributs et cible, retire les identifiants.'
    )
    parser.add_argument('file_path', type=str)
    parser.add_argument('--data_out', type=str, default='data.csv')
    parser.add_argument('--label_out', type=str, default='label.csv')
    parser.add_argument('--target_col', type=str, default=None,
                        help='défaut : dernière colonne')
    parser.add_argument('--drop_cols', type=str, nargs='*', default=None)
    args = parser.parse_args()

    if not os.path.exists(args.file_path):
        print(f'Error: {args.file_path} does not exist.')
        return

    target_col = args.target_col or read_table(args.file_path).columns[-1]
    X_df, y, encoder, info = load_dataset(args.file_path, target_col, args.drop_cols)

    data_out, label_out = resolve(args.data_out), resolve(args.label_out)
    for out in (data_out, label_out):
        os.makedirs(os.path.dirname(out), exist_ok=True)

    X_df.to_csv(data_out, index=False)
    pd.DataFrame({target_col: y}).to_csv(label_out, index=False)

    print(f"Colonnes retirées (identifiants) : {info['dropped']}")
    if encoder is not None:
        print(f'Cible {target_col} numérisée : {dict(enumerate(encoder.classes_))}')
    print(f'{len(X_df)} lignes -> {data_out} ({X_df.shape[1]} attributs) et {label_out}')


if __name__ == '__main__':
    main()