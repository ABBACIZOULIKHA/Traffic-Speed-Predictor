# run_stggan_pems_fixed.py
"""
Corrected STGGAN-like implementation for PEMS04 / PEMS08 datasets.
- Fixes pairwise tensor broadcasting in the EdgeGAT layer (expand to N x N).
- Handles 3D NPZ (time x nodes x features) by selecting the speed channel.
- Clean training / eval loops and device handling.

Usage:
    python run_stggan_pems_fixed.py --data PEMS04.npz --seq_in 12 --seq_out 1 --epochs 80 --batch 64
"""
import argparse
import os
import random
import math
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# -------------------------
# Reproducibility
# -------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# -------------------------
# Metrics
# -------------------------
def mse_metric(y_true, y_pred): return ((y_true - y_pred) ** 2).mean()
def rmse_metric(y_true, y_pred): return math.sqrt(mse_metric(y_true, y_pred))
def mae_metric(y_true, y_pred): return (np.abs(y_true - y_pred)).mean()
def mape_metric(y_true, y_pred): return (np.abs((y_true - y_pred) / (y_true + 1e-8))).mean() * 100.0

# -------------------------
# NPZ loader (robust)
# -------------------------
def load_pems_npz(path: str):
    npz = np.load(path, allow_pickle=True)
    keys = list(npz.keys())
    print("Found keys in NPZ:", keys)
    # try common names
    data = None
    for k in ['data', 'x', 'speed', 'traffic']:
        if k in npz:
            data = npz[k].astype(np.float32)
            break
    if data is None:
        # fallback to first array
        data = list(npz.values())[0].astype(np.float32)
    # adjacency if present
    adj = None
    for k in ['adj', 'adj_mx', 'W', 'A', 'adjacency']:
        if k in npz:
            adj = npz[k].astype(np.float32)
            break
    return {'data': data, 'adj': adj}

# -------------------------
# Dataset and splitting
# -------------------------
class SlidingWindowDataset(Dataset):
    def __init__(self, series: np.ndarray, seq_in: int, seq_out: int):
        """
        series: T x N (normalized)
        """
        self.series = series
        self.seq_in = seq_in
        self.seq_out = seq_out
        T = series.shape[0]
        self.indices = [(t, t + seq_in + seq_out) for t in range(0, T - seq_in - seq_out + 1)]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        tstart, _ = self.indices[idx]
        seq = self.series[tstart:tstart + self.seq_in, :]    # seq_in x N
        target = self.series[tstart + self.seq_in:tstart + self.seq_in + self.seq_out, :]  # seq_out x N
        # return as float32
        return seq.astype(np.float32), target.astype(np.float32)

def make_splits(series: np.ndarray, train_ratio=0.7, val_ratio=0.1):
    T = series.shape[0]
    train_end = int(T * train_ratio)
    val_end = int(T * (train_ratio + val_ratio))
    train = series[:train_end, :]
    val = series[train_end:val_end, :]
    test = series[val_end:, :]
    return train, val, test

# -------------------------
# Adjacency / edge features
# -------------------------
def build_adj_from_data(series: np.ndarray) -> np.ndarray:
    # series: T x N
    corr = np.corrcoef(series.T)
    np.fill_diagonal(corr, 0.0)
    return np.abs(corr).astype(np.float32)

def build_edge_features(adj: np.ndarray) -> np.ndarray:
    A = adj.copy().astype(np.float32)
    # symmetrize if square
    if A.shape[0] == A.shape[1]:
        A = (A + A.T) / 2.0
    mx = A.max() if A.max() > 0 else 1.0
    A = A / (mx + 1e-8)
    return A.reshape(A.shape[0], A.shape[1], 1)  # N x N x 1

# -------------------------
# Model building blocks
# -------------------------
class GRUGating(nn.Module):
    def __init__(self, in_dim: int = 1, hidden_dim: int = 64):
        super().__init__()
        # per-node GRU: input dim is 1 (single feature per time)
        self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B x seq_in x N
        B, T, N = x.shape
        # reshape to (B*N) x T x 1
        x_r = x.transpose(1, 2).reshape(B * N, T, 1)
        _, h = self.gru(x_r)  # h: 1 x (B*N) x hidden
        h = h.squeeze(0).reshape(B, N, -1)  # B x N x hidden
        return h

class EdgeGATLayer(nn.Module):
    """
    Multi-head Graph Attention layer that uses edge features as multiplicative prior.
    Correct pairing uses expand to create B x N x N x heads x out_dim tensors.
    """
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, edge_feat_dim: int = 1,
                 leaky_slope: float = 0.2, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.W = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.We = nn.Linear(edge_feat_dim, heads * out_dim, bias=False)
        # attention parameter per head for concatenated [Wh_i || Wh_j]
        self.att = nn.Parameter(torch.Tensor(heads, 2 * out_dim))
        nn.init.xavier_uniform_(self.att)
        self.leaky = nn.LeakyReLU(leaky_slope)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_feats: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        h: B x N x in_dim
        edge_feats: N x N x edge_feat_dim  (or tensor broadcastable to that)
        returns: B x N x (heads * out_dim)
        """
        if isinstance(edge_feats, np.ndarray):
            edge_feats = torch.tensor(edge_feats, dtype=h.dtype, device=h.device)

        B, N, _ = h.shape
        # Linear transform and reshape for heads
        Wh = self.W(h)  # B x N x (heads*out_dim)
        Wh = Wh.view(B, N, self.heads, self.out_dim)  # B x N x heads x out_dim

        # transform edge features into same dimensionality per head
        # edge_feats: N x N x edge_feat_dim -> linear -> N x N x (heads*out_dim)
        E = self.We(edge_feats)  # N x N x (heads*out_dim)
        E = E.view(N, N, self.heads, self.out_dim)  # N x N x heads x out_dim
        E = E.unsqueeze(0)  # 1 x N x N x heads x out_dim  (broadcastable to batch)

        # expand Wh to pairwise (B x N x N x heads x out_dim)
        Wh_i = Wh.unsqueeze(2).expand(B, N, N, self.heads, self.out_dim)  # Wh at i repeated across j
        Wh_j = Wh.unsqueeze(1).expand(B, N, N, self.heads, self.out_dim)  # Wh at j repeated across i

        # pair concat on last dim: B x N x N x heads x (2*out_dim)
        pair = torch.cat([Wh_i, Wh_j], dim=-1)

        # att: heads x 2*out_dim -> 1 x 1 x 1 x heads x 2*out_dim
        att_vec = self.att.view(1, 1, 1, self.heads, 2 * self.out_dim)
        # dot product
        att_scores = (pair * att_vec).sum(dim=-1)  # B x N x N x heads
        att_scores = self.leaky(att_scores)

        # multiply by edge prior (reduce E along last dim to scalar per head)
        E_scalar = E.mean(dim=-1)  # 1 x N x N x heads
        att_scores = att_scores * E_scalar  # broadcast along batch dim

        # optional mask (N x N boolean mask where True = allowed)
        if mask is not None:
            if mask.dtype != torch.bool:
                mask = mask.bool()
            att_scores = att_scores.masked_fill(~mask.view(1, N, N, 1), float('-inf'))

        # softmax over neighbors j (dim=2)
        att_logits = torch.softmax(att_scores, dim=2)  # B x N x N x heads
        att_logits = self.dropout(att_logits)

        # weighted sum of Wh_j over j
        att_exp = att_logits.unsqueeze(-1)  # B x N x N x heads x 1
        Wh_j_for_sum = Wh_j  # B x N x N x heads x out_dim
        h_new = (att_exp * Wh_j_for_sum).sum(dim=2)  # sum over j -> B x N x heads x out_dim
        h_new = h_new.view(B, N, self.heads * self.out_dim)  # concat heads
        return h_new

# -------------------------
# STGGAN model
# -------------------------
class STGGAN(nn.Module):
    def __init__(self, seq_in: int, node_count: int, hidden_dim: int = 64,
                 gat_out: int = 32, heads: int = 4, seq_out: int = 1):
        super().__init__()
        self.seq_in = seq_in
        self.N = node_count
        self.gating = GRUGating(in_dim=1, hidden_dim=hidden_dim)
        self.gat1 = EdgeGATLayer(in_dim=hidden_dim, out_dim=gat_out, heads=heads, edge_feat_dim=1, dropout=0.1)
        self.readout = nn.Sequential(
            nn.Linear(gat_out * heads, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, seq_out)
        )
        # residual projection from last input value to outputs
        self.res_proj = nn.Linear(1, seq_out)

    def forward(self, X_seq: torch.Tensor, edge_feats: torch.Tensor) -> torch.Tensor:
        """
        X_seq: B x seq_in x N (float)
        edge_feats: N x N x 1
        returns: B x seq_out x N
        """
        # gating -> node embeddings
        h_nodes = self.gating(X_seq)  # B x N x hidden_dim
        # graph attention
        h_g = self.gat1(h_nodes, edge_feats)  # B x N x (heads*gat_out)
        # readout -> B x N x seq_out
        out = self.readout(h_g)
        # residual from last input timestep
        last = X_seq[:, -1, :].unsqueeze(-1)  # B x N x 1
        res = self.res_proj(last)  # B x N x seq_out
        out = out + res
        # return permuted to B x seq_out x N to match dataset targets
        return out.permute(0, 2, 1)

# -------------------------
# Training / evaluation
# -------------------------
def evaluate(model: nn.Module, loader: DataLoader, edge_feats: torch.Tensor, device: str, mean: float, std: float):
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            yhat = model(xb, edge_feats.to(device))
            preds.append(yhat.cpu().numpy())
            trues.append(yb.cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    # inverse normalize
    preds_inv = preds * std + mean
    trues_inv = trues * std + mean
    metrics = {
        'mse': mse_metric(trues_inv, preds_inv),
        'rmse': rmse_metric(trues_inv, preds_inv),
        'mae': mae_metric(trues_inv, preds_inv),
        'mape': mape_metric(trues_inv, preds_inv)
    }
    return metrics, preds_inv, trues_inv

def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                edge_feats: torch.Tensor, device: str,
                epochs: int, lr: float, mean: float, std: float, ckpt_path: str = "best_model.pt"):
    model.to(device)
    edge_feats = edge_feats.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.MSELoss()
    best_val_rmse = float("inf")
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs}", leave=False)
        for xb, yb in pbar:
            xb = xb.to(device)
            yb = yb.to(device)
            yhat = model(xb, edge_feats)
            loss = criterion(yhat, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(loss.item())
            pbar.set_postfix({'train_loss': f"{np.mean(losses):.6f}"})
        # validation
        val_metrics, _, _ = evaluate(model, val_loader, edge_feats, device, mean, std)
        val_rmse = val_metrics['rmse']
        print(f"Epoch {ep:03d} TrainLoss={np.mean(losses):.6f} Val_RMSE={val_rmse:.4f}")
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save(model.state_dict(), ckpt_path)
            print(f"  Saved best model -> {ckpt_path}")
    print("Training finished. Best Val RMSE:", best_val_rmse)

# -------------------------
# Main CLI
# -------------------------
def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu"
    print("Device:", device)

    # load dataset
    d = load_pems_npz(args.data)
    full = d['data']
    print("Original data shape:", full.shape)

    # handle 3D input: (T, N, F) -> choose last channel (speed) by default
    if full.ndim == 3:
        full = full[:, :, -1]
        print("Using speed channel only. New shape:", full.shape)

    # adjacency
    adj = d.get('adj', None)
    if adj is None or args.force_build_adj:
        print("Adjacency missing or forced to build. Building adjacency from data (Pearson correlation).")
        adj = build_adj_from_data(full)
    if adj.shape[0] != adj.shape[1] or adj.shape[0] != full.shape[1]:
        # try to handle some shapes
        raise ValueError(f"Adjacency shape {adj.shape} doesn't match node count {full.shape[1]}.")

    edge_feats = build_edge_features(adj)  # N x N x 1

    # splits and normalization
    train_data, val_data, test_data = make_splits(full, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
    mean = float(train_data.mean())
    std = float(train_data.std()) + 1e-8
    train_norm = (train_data - mean) / std
    val_norm = (val_data - mean) / std
    test_norm = (test_data - mean) / std

    # datasets & loaders
    train_ds = SlidingWindowDataset(train_norm, seq_in=args.seq_in, seq_out=args.seq_out)
    val_ds = SlidingWindowDataset(val_norm, seq_in=args.seq_in, seq_out=args.seq_out)
    test_ds = SlidingWindowDataset(test_norm, seq_in=args.seq_in, seq_out=args.seq_out)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False)

    N = full.shape[1]
    print(f"Dataset: nodes={N}, train_samples={len(train_ds)}, val_samples={len(val_ds)}, test_samples={len(test_ds)}")

    model = STGGAN(seq_in=args.seq_in, node_count=N, hidden_dim=args.hidden, gat_out=args.gat_out,
                   heads=args.heads, seq_out=args.seq_out)

    # train
    start = time.time()
    train_model(model, train_loader, val_loader, torch.tensor(edge_feats, dtype=torch.float32),
                device, epochs=args.epochs, lr=args.lr, mean=mean, std=std, ckpt_path=args.checkpoint)
    duration = time.time() - start
    print(f"Training time: {duration/60:.2f} minutes")

    # load best and test
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    test_metrics, preds, trues = evaluate(model, test_loader, torch.tensor(edge_feats, dtype=torch.float32), device, mean, std)

    print("\nTest metrics:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.6f}")

    # save outputs
    out_dir = os.path.splitext(os.path.basename(args.data))[0] + "_results"
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "preds.npy"), preds)
    np.save(os.path.join(out_dir, "trues.npy"), trues)
    print("Saved preds/trues to", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to PEMS04.npz or PEMS08.npz")
    parser.add_argument("--seq_in", type=int, default=12)
    parser.add_argument("--seq_out", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--gat_out", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_cuda", action="store_true", help="disable cuda usage")
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    parser.add_argument("--force_build_adj", action="store_true", help="force building adjacency from data")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    args = parser.parse_args()
    main(args)
