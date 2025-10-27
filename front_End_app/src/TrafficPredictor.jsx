import React, { useState } from "react";
import Plot from "react-plotly.js";

const API_URL = "http://127.0.0.1:8000/predict";

export default function TrafficPredictor() {
  const seq_in = 12;
  const N = 3;
  const [data, setData] = useState(
    Array.from({ length: seq_in }, () =>
      Array.from({ length: N }, () => 60 + Math.random() * 20)
    )
  );
  const [prediction, setPrediction] = useState([]);
  const [loading, setLoading] = useState(false);

  const updateValue = (t, n, val) => {
    const newData = data.map((row) => [...row]);
    newData[t][n] = val;
    setData(newData);
    setPrediction([]);
  };

  const handlePredict = async () => {
    setLoading(true);
    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data }),
      });
      const result = await response.json();
      setPrediction(result.predicted_speed);
    } catch (err) {
      alert("Prediction failed. Please ensure your FastAPI backend is running.");
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const traces = data[0].map((_, nodeIdx) => ({
    x: Array.from({ length: seq_in }, (_, i) => i + 1),
    y: data.map((row) => row[nodeIdx]),
    mode: "lines+markers",
    name: `Sensor ${nodeIdx + 1}`,
    line: {
      width: 3,
      shape: "spline",
      color: ["#0066ff", "#00b894", "#fdcb6e"][nodeIdx % 3],
    },
    marker: { size: 6 },
  }));

  if (prediction.length > 0) {
    prediction.forEach((pred, nodeIdx) => {
      traces.push({
        x: [seq_in + 1],
        y: [pred],
        mode: "markers+text",
        text: ["Prediction"],
        textposition: "top center",
        name: `Predicted Sensor ${nodeIdx + 1}`,
        marker: { color: "#d63031", size: 11, symbol: "circle" },
      });
    });
  }

  return (
    <div
      style={{
        fontFamily: "'Inter', sans-serif",
        background: "linear-gradient(180deg, #f9fbff 0%, #eef3f9 100%)",
        minHeight: "100vh",
        padding: "40px 0",
      }}
    >
      <div
        style={{
          maxWidth: "1100px",
          margin: "auto",
          background: "white",
          borderRadius: "14px",
          boxShadow: "0 8px 20px rgba(0,0,0,0.08)",
          padding: "40px 50px",
        }}
      >
        <header style={{ marginBottom: "40px" }}>
          <h1
            style={{
              fontWeight: 700,
              fontSize: "28px",
              marginBottom: "5px",
              color: "#003366",
            }}
          >
           Traffic Speed Predictor
          </h1>
          <p style={{ color: "#555", fontSize: "16px", margin: 0 }}>
            A predictive dashboard that estimates next-step traffic speeds using
            Spatio-Temporal Graph Neural Networks.
          </p>
        </header>

        <section
          style={{
            background: "#f6f9fc",
            borderRadius: "10px",
            padding: "15px 25px",
            marginBottom: "25px",
            borderLeft: "5px solid #0066ff",
          }}
        >
          <h3 style={{ color: "#003366" }}>How it Works</h3>
          <p style={{ color: "#444", lineHeight: 1.6 }}>
            This dashboard simulates 12 recent time steps of traffic speed data
            from several road sensors. You can manually adjust the past data and
            predict the next traffic condition. The model behind it combines
            Graph Attention Networks (for spatial relations) and GRUs (for
            temporal dynamics).
          </p>
        </section>

        <Plot
          data={traces}
          layout={{
            title: {
              text: "Traffic Speeds over Time",
              font: { size: 18, color: "#222" },
            },
            xaxis: {
              title: "Time Step",
              dtick: 1,
              gridcolor: "#eee",
              zeroline: false,
            },
            yaxis: {
              title: "Speed (km/h)",
              range: [0, 120],
              gridcolor: "#eee",
              zeroline: false,
            },
            paper_bgcolor: "white",
            plot_bgcolor: "white",
            hovermode: "closest",
            margin: { t: 60, r: 20, l: 60, b: 60 },
            showlegend: true,
            legend: { orientation: "h", y: -0.25 },
          }}
          config={{ displayModeBar: false }}
          style={{ height: "450px" }}
          onClick={(e) => {
            const point = e.points[0];
            const newVal = prompt(
              `Enter new speed for Sensor ${point.curveNumber + 1}, Time ${point.x}:`,
              point.y
            );
            if (newVal !== null && !isNaN(parseFloat(newVal))) {
              updateValue(point.x - 1, point.curveNumber, parseFloat(newVal));
            }
          }}
        />

        {/* --- Editable Table --- */}
        <section style={{ marginTop: "40px" }}>
          <h3 style={{ color: "#003366" }}>Data Editor</h3>
          <p style={{ color: "#666" }}>
            You can also modify speeds directly in this table.
          </p>

          <div
            style={{
              overflowX: "auto",
              borderRadius: "10px",
              border: "1px solid #e5e5e5",
              boxShadow: "0 3px 8px rgba(0,0,0,0.05)",
            }}
          >
            <table
              style={{
                borderCollapse: "collapse",
                width: "100%",
                fontSize: "14px",
              }}
            >
              <thead style={{ background: "#0066ff", color: "white" }}>
                <tr>
                  <th style={{ padding: "10px" }}>Time Step</th>
                  {Array.from({ length: N }, (_, n) => (
                    <th key={n} style={{ padding: "10px" }}>
                      Sensor {n + 1}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.map((row, t) => (
                  <tr
                    key={t}
                    style={{
                      background: t % 2 ? "#f9fbff" : "#ffffff",
                      transition: "background 0.3s",
                    }}
                  >
                    <td
                      style={{
                        textAlign: "center",
                        padding: "8px",
                        fontWeight: 500,
                        color: "#333",
                      }}
                    >
                      {t + 1}
                    </td>
                    {row.map((val, n) => (
                      <td
                        key={n}
                        onClick={() => {
                          const newVal = prompt(
                            `Enter new value for Sensor ${n + 1} at Time ${t + 1}:`,
                            val
                          );
                          if (newVal !== null && !isNaN(parseFloat(newVal))) {
                            updateValue(t, n, parseFloat(newVal));
                          }
                        }}
                        style={{
                          textAlign: "center",
                          padding: "8px",
                          color: "#0066ff",
                          fontWeight: 600,
                          cursor: "pointer",
                        }}
                      >
                        {val.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* --- Predict Button --- */}
        <div style={{ textAlign: "center", marginTop: "35px" }}>
          <button
            onClick={handlePredict}
            disabled={loading}
            style={{
              background: loading
                ? "linear-gradient(90deg, #ccc, #aaa)"
                : "linear-gradient(90deg, #0066ff, #00b894)",
              border: "none",
              color: "white",
              padding: "12px 35px",
              fontSize: "16px",
              borderRadius: "8px",
              fontWeight: 600,
              cursor: loading ? "not-allowed" : "pointer",
              boxShadow: "0 4px 12px rgba(0,102,255,0.3)",
              transition: "all 0.3s ease",
            }}
          >
            {loading ? "Predicting..." : "Run Prediction"}
          </button>
        </div>

        {/* --- Results --- */}
        {prediction.length > 0 && (
          <section
            style={{
              marginTop: "45px",
              padding: "25px 30px",
              borderRadius: "10px",
              background: "linear-gradient(180deg, #f8fff8 0%, #e9fbea 100%)",
              boxShadow: "0 3px 10px rgba(0,0,0,0.05)",
            }}
          >
            <h3 style={{ color: "#006600", marginBottom: "10px" }}>
              Prediction Results
            </h3>
            <p style={{ color: "#444", lineHeight: 1.6 }}>
              The model predicts the traffic speed for the next time step as
              follows:
            </p>
            <ul style={{ listStyle: "none", padding: 0 }}>
              {prediction.map((v, i) => (
                <li
                  key={i}
                  style={{
                    padding: "6px 0",
                    borderBottom: "1px solid #e0e0e0",
                    color: "#003366",
                    fontWeight: 600,
                  }}
                >
                  Sensor {i + 1}: {v.toFixed(2)} km/h
                </li>
              ))}
            </ul>
          </section>
        )}

        {/* --- Explanation Footer --- */}
        <footer
          style={{
            marginTop: "60px",
            borderTop: "1px solid #ddd",
            paddingTop: "20px",
            color: "#666",
            fontSize: "14px",
          }}
        >
          <p>
            This visualization demonstrates how Spatio-Temporal Graph Neural
            Networks can model both spatial (road network) and temporal
            (time-series) dependencies to predict traffic dynamics.
          </p>
        </footer>
      </div>
    </div>
  );
}
