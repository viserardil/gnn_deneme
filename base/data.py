"""
data.py  –  Dataset loading, splitting, and DataLoader creation.

Supported datasets
------------------
  OGB  : ogbg-molhiv  (scaffold split provided by OGB – do NOT change)
  TU   : PROTEINS, IMDB-MULTI, REDDIT-BINARY  (you implement the split)

TODOs in this file
------------------
  TODO 6 : DataManager._tu_loaders       – stratified train / val / test split
  TODO 7 : DataManager.get_kfold_loaders – k-fold cross-validation
"""

import os
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import TUDataset
from torch_geometric.transforms import OneHotDegree
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
import numpy as np


DATA_ROOT = os.path.join(os.path.dirname(__file__), "data")

OGB_DATASETS = {"ogbg-molhiv", "ogbg-molpcba", "ogbg-moltox21"}
TU_DATASETS  = {"MUTAG", "PROTEINS", "IMDB-MULTI", "REDDIT-BINARY"}


class DataManager:
    """Loads a dataset and creates DataLoaders for train / val / test splits."""

    def __init__(
        self,
        dataset_name: str,
        batch_size  : int = 64,
        num_workers : int = 0,
        seed        : int = 42,
    ):
        self.dataset_name = dataset_name
        self.batch_size   = batch_size
        self.num_workers  = num_workers
        self.seed         = seed

    def get_loaders(self):
        """
        Return (dataset, train_loader, val_loader, test_loader, meta).

        Dispatches to the OGB or TU loader based on dataset name.
        OGB uses the official scaffold split (do not modify).
        TU uses a stratified split you implement in _tu_loaders (TODO 6).
        """
        name = self.dataset_name
        if name.lower() in {d.lower() for d in OGB_DATASETS}:
            return self._ogb_loaders()
        if name.upper() in TU_DATASETS:
            return self._tu_loaders()
        raise ValueError(
            f"Unknown dataset '{name}'. Supported: {OGB_DATASETS | TU_DATASETS}"
        )

    # OGB loader (do not modify – official scaffold split required by assignment)

    def _ogb_loaders(self):
        """Return (dataset, train_loader, val_loader, test_loader, meta) for an OGB dataset."""
        from ogb.graphproppred import PygGraphPropPredDataset

        dataset   = PygGraphPropPredDataset(name=self.dataset_name.lower(), root=DATA_ROOT)
        split_idx = dataset.get_idx_split()

        train_loader = DataLoader(
            dataset[split_idx["train"]], batch_size=self.batch_size,
            shuffle=True,  num_workers=self.num_workers, pin_memory=True
        )
        val_loader = DataLoader(
            dataset[split_idx["valid"]], batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers, pin_memory=True
        )
        test_loader = DataLoader(
            dataset[split_idx["test"]], batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers, pin_memory=True
        )

        meta = {
            "num_classes"     : dataset.num_classes,
            "num_tasks"       : dataset.num_tasks,
            "node_feat_dim"   : dataset[0].x.shape[1],
            "task_type"       : "classification",
            "metric"          : "rocauc",
            "use_atom_encoder": True,
            "dataset_type"    : "ogb",
        }
        return dataset, train_loader, val_loader, test_loader, meta


    # TODO 6 – TU dataset loader

    def _tu_loaders(self, val_ratio: float = 0.1, test_ratio: float = 0.1):
        # 1. Load the TUDataset
        dataset = TUDataset(root=DATA_ROOT, name=self.dataset_name, use_node_attr=True)

        # Handle missing node features
        if dataset[0].x is None:
            max_degree = 0
            for data in dataset:
                row, col = data.edge_index
                degree = torch.zeros(data.num_nodes, dtype=torch.long)
                degree.scatter_add_(0, row, torch.ones(data.num_edges, dtype=torch.long))
                max_degree = max(max_degree, int(degree.max()))
            
            dataset = TUDataset(root=DATA_ROOT, name=self.dataset_name, use_node_attr=True,
                                transform=OneHotDegree(max_degree))

        # 2. Extract integer labels
        labels = np.array([int(d.y.item()) for d in dataset])
        indices = np.arange(len(dataset))

        # 3. Perform a stratified split
        # First split: train+val and test
        train_val_idx, test_idx = train_test_split(
            indices, test_size=test_ratio, random_state=self.seed, stratify=labels
        )
        
        # Second split: train and val
        train_labels = labels[train_val_idx]
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=val_ratio / (1 - test_ratio), 
            random_state=self.seed, stratify=train_labels
        )

        # 4. Build DataLoaders
        train_loader = DataLoader(dataset[train_idx], batch_size=self.batch_size, 
                                  shuffle=True, num_workers=self.num_workers)
        val_loader   = DataLoader(dataset[val_idx],   batch_size=self.batch_size, 
                                  shuffle=False, num_workers=self.num_workers)
        test_loader  = DataLoader(dataset[test_idx],  batch_size=self.batch_size, 
                                  shuffle=False, num_workers=self.num_workers)

        # 5. Build meta dict
        is_binary = (dataset.num_classes <= 2)
        meta = {
            "num_classes"     : dataset.num_classes,
            "num_tasks"       : 1 if is_binary else dataset.num_classes,
            "node_feat_dim"   : dataset.num_node_features,
            "task_type"       : "classification",
            "metric"          : "rocauc" if is_binary else "accuracy",
            "use_atom_encoder": False,
            "dataset_type"    : "tu",
        }
        return dataset, train_loader, val_loader, test_loader, meta


    # TODO 7 – k-fold cross-validation

    def get_kfold_loaders(self, n_splits: int = 10):
        # 1. Load the TUDataset (same handling as _tu_loaders)
        dataset = TUDataset(root=DATA_ROOT, name=self.dataset_name, use_node_attr=True)
        if dataset[0].x is None:
            max_degree = 0
            for data in dataset:
                row, _ = data.edge_index
                degree = torch.zeros(data.num_nodes, dtype=torch.long)
                degree.scatter_add_(0, row, torch.ones(data.num_edges, dtype=torch.long))
                max_degree = max(max_degree, int(degree.max()))
            dataset = TUDataset(root=DATA_ROOT, name=self.dataset_name, use_node_attr=True,
                                transform=OneHotDegree(max_degree))

        # 2. Build labels array and meta dict
        labels = np.array([int(d.y.item()) for d in dataset])
        is_binary = (dataset.num_classes <= 2)
        meta = {
            "num_classes"     : dataset.num_classes,
            "num_tasks"       : 1 if is_binary else dataset.num_classes,
            "node_feat_dim"   : dataset.num_node_features,
            "task_type"       : "classification",
            "metric"          : "rocauc" if is_binary else "accuracy",
            "use_atom_encoder": False,
            "dataset_type"    : "tu",
        }

        # 3. Use StratifiedKFold
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        indices = np.arange(len(dataset))

        for fold, (train_idx, val_idx) in enumerate(skf.split(indices, labels)):
            train_loader = DataLoader(dataset[train_idx], batch_size=self.batch_size, 
                                      shuffle=True, num_workers=self.num_workers)
            val_loader   = DataLoader(dataset[val_idx],   batch_size=self.batch_size, 
                                      shuffle=False, num_workers=self.num_workers)
            yield fold, train_loader, val_loader, meta
