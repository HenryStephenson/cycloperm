import os
import collections
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

def generate_scaffold(smiles, include_chirality=False):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    except Exception:
        return ""

def scaffold_split(df, smiles_col='SMILES', target_col='PAMPA', train_frac=0.8, val_frac=0.1, test_frac=0.1, seed=42):
    assert np.isclose(train_frac + val_frac + test_frac, 1.0), "Split fractions must sum to 1.0"
    np.random.seed(seed)
    
    scaffold_to_indices = collections.defaultdict(list)
    for i, smi in enumerate(df[smiles_col]):
        scaffold = generate_scaffold(smi)
        scaffold_to_indices[scaffold].append(i)
        
    scaffold_sets = sorted(scaffold_to_indices.values(), key=lambda x: len(x), reverse=True)
    
    train_idx, val_idx, test_idx = [], [], []
    total_size = len(df)
    target_train = int(train_frac * total_size)
    target_val = int(val_frac * total_size)
    
    for scaffold_group in scaffold_sets:
        if len(train_idx) < target_train:
            train_idx.extend(scaffold_group)
        elif len(val_idx) < target_val:
            val_idx.extend(scaffold_group)
        else:
            test_idx.extend(scaffold_group)
            
    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    np.random.shuffle(test_idx)
    
    return df.iloc[train_idx].reset_index(drop=True), \
           df.iloc[val_idx].reset_index(drop=True), \
           df.iloc[test_idx].reset_index(drop=True)

def load_pampa_data(filepath="data/raw/REAL_CycPeptMPDB.csv", seed=42):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}.")
    
    df = pd.read_csv(filepath, low_memory=False)
    
    if 'PAMPA' not in df.columns or 'SMILES' not in df.columns:
        raise ValueError("Dataset must contain 'SMILES' and 'PAMPA' columns.")
        
    # Drop rows with missing PAMPA or invalid SMILES upfront
    df_filtered = df.dropna(subset=['PAMPA', 'SMILES']).copy()
    
    valid_indices = []
    for idx, smi in enumerate(df_filtered['SMILES']):
        if Chem.MolFromSmiles(str(smi)) is not None:
            valid_indices.append(idx)
            
    df_filtered = df_filtered.iloc[valid_indices].reset_index(drop=True)
    
    # Perform Scaffold Split (80% train, 10% val, 10% test)
    train_df, val_df, test_df = scaffold_split(df_filtered, seed=seed)
    
    return {
        "X_train": train_df['SMILES'].values,
        "y_train": train_df['PAMPA'].values,
        "X_val": val_df['SMILES'].values,
        "y_val": val_df['PAMPA'].values,
        "X_test": test_df['SMILES'].values,
        "y_test": test_df['PAMPA'].values,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df
    }
