#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import h5py
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
tqdm.pandas()
from sklearn.model_selection import StratifiedGroupKFold
from pandarallel import pandarallel
from sklearn.cluster import AgglomerativeClustering
from scipy.spatial.distance import squareform
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import DataStructs
from matchms import Spectrum
from matchms.exporting import save_as_mgf
import massspecgym.utils as utils


# In[26]:


df = pd.read_csv('../../data/data/MassSpecGym_split.tsv', sep='\t')
len(df)


# ### Merge `ITFT` and `QFT` instruments to `Orbitrap`

# In[21]:


display(df['instrument_type'].value_counts())
df['instrument_type'] = df['instrument_type'].replace({'ITFT':'Orbitrap', 'QFT':'Orbitrap'})
display(df['instrument_type'].value_counts())


# ### Use only columns having all metadata available and [M+H]+ adduct for the simulation challenge

# In[22]:


df['simulation_challenge'] = (~df.isna().any(axis=1)) & (df['adduct'] == '[M+H]+')
df['simulation_challenge'].value_counts()


# ### Remove `inchi` column

# In[18]:


df = df.drop(columns=['inchi'])


# ### Reorder columns

# In[29]:


print(df.shape)
cols = [
    'identifier', 'mzs', 'intensities', 'smiles', 'inchikey', 'formula', 'precursor_formula',
    'parent_mass', 'precursor_mz', 'adduct', 'instrument_type', 'collision_energy', 'fold',
    'simulation_challenge'
]
df = df[cols]
print(df.shape)
df


# In[30]:


df.to_csv('../../data/data/MassSpecGym.tsv', sep='\t', index=False)

