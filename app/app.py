# run this with : uvicorn app:app --host 0.0.0.0 --port 8000
# see docs at: http://localhost:8000/docs
# Example Request Body

# {
#   "data": [
#     [55, 60, 65],
#     [56, 61, 66],
#     [57, 62, 67],
#     [58, 63, 68],
#     [59, 64, 69],
#     [60, 65, 70],
#     [61, 66, 71],
#     [62, 67, 72],
#     [63, 68, 73],
#     [64, 69, 74],
#     [65, 70, 75],
#     [66, 71, 76]
#   ]
# }

import sys
import os
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

# 👇 Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ✅ Now we can import from parent
from run_stggan_pems import STGGAN, build_adj_from_data, build_edge_features

# ----------- FastAPI setup -----------
app = FastAPI(title="STGGAN Traffic Speed Predictor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or specify ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],  # <== VERY IMPORTANT
    allow_headers=["*"],  # <== VERY IMPORTANT
)
# ----------- Load trained model -----------
seq_in = 12
seq_out = 1
hidden = 64
gat_out = 32
heads = 4
N = 307  # adjust to match your dataset

device = "cuda" if torch.cuda.is_available() else "cpu"
model = STGGAN(seq_in, N, hidden_dim=hidden, gat_out=gat_out, heads=heads, seq_out=seq_out)
model.load_state_dict(torch.load("../best_model.pt", map_location=device))  # <- relative path to model
model.to(device)
model.eval()

mean, std = 60.0, 15.0  # use your dataset’s normalization values

# ----------- Input schema -----------
class TrafficInput(BaseModel):
    data: list  # 2D list shape (12, N)

@app.post("/predict")
def predict_speed(input_data: TrafficInput):
    seq_in_data = np.array(input_data.data, dtype=np.float32)

    # normalize
    seq_norm = (seq_in_data - mean) / std

    # build adjacency dynamically
    adj = build_adj_from_data(seq_in_data)
    edge_feats = build_edge_features(adj)
    edge_feats_t = torch.tensor(edge_feats, dtype=torch.float32).to(device)

    # model inference
    x_tensor = torch.tensor(seq_norm, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        y_pred = model(x_tensor, edge_feats_t).cpu().numpy().squeeze()

    y_pred_speed = y_pred * std + mean
    return {"predicted_speed": y_pred_speed.tolist()}
