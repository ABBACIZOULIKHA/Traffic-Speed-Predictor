

🚦 Traffic Speed Prediction
A deep learning project that predicts future traffic speeds across multiple road sensors using a Spatio-Temporal Graph Neural Network architecture.
The model captures both temporal patterns (how traffic changes over time) and spatial relationships (how connected roads affect each other).


🚗 Dataset:

We used the PEMS04 dataset from the Caltrans Performance Measurement System.

Each dataset contains:

Thousands of time steps

Around 300–400 traffic sensors (nodes)

Features: flow, occupancy, and speed (we use only speed)

Example data shape:
(16992, 307, 3)  → (time_steps, sensors, features)

🧠 Model Architecture

Our model combines temporal and spatial learning components:

| Component              | Description                                                  |
| ---------------------- | ------------------------------------------------------------ |
| **GRUGating**          | Learns temporal patterns for each sensor independently       |
| **EdgeGATLayer**       | Learns spatial relationships between sensors using attention |
| **Readout + Residual** | Predicts next-step traffic speed with stability              |

Model Input/Output:

Input: 12 past time steps (seq_in = 12)

Output: 1 future time step (seq_out = 1)

Loss: Mean Squared Error (MSE)

⚙️ Methodology

Data Preparation:

Load .npz dataset (PEMS04)

Extract speed feature and normalize data

Split into train (70%), validation (10%), test (20%)

Create sliding windows: 12 past → 1 future

Adjacency Matrix:

Built using Pearson correlation between sensors

Represents connectivity in the traffic graph

Model Training:

Train model with Adam optimizer

Loss: MSE

Evaluate using RMSE, MAE, and MAPE metrics

Evaluation:

Predict on test data

Save predictions and real values for comparison

🚀 Train the model:
python run_stggan_pems.py --data PEMS04.npz --seq_in 12 --seq_out 1 --epochs 80 --batch 64


🌐 Run the web app:
Backend (FastAPI): --------------------------------------
uvicorn main:app --reload


Frontend (React): -------------------------------------------
cd FrontEnd
npm install
npm start


Technologies Used: ------------------------------------

Python 3.10+

PyTorch

NumPy, Pandas

FastAPI

React.js, Plotly.js

TQDM

Uvicorn
