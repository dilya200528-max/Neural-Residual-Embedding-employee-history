# V5 ONNX export package

The supplied best_model.pth is the final V5 model. It was loaded into the reconstructed
V5 architecture and its state_dict keys matched strictly. No retraining is required.

## Important
- V5 output is target / 0.1 (NOT log1p). Postprocessing multiplies by 0.1.
- FIO is used only as a temporary history-group key; it is not a neural-network input.
  A stable unique personnel ID is preferable. Input data must contain FIO or a unique
  Табельный номер and actual target values for prior months.
- Historical aggregates are cached in SQLite (`database/history.db`); a snapshot must
  exist for the predicted month (`python -m src.database --build-cache YYYY-MM`).
- ONNX opset 17, dynamic batch, equivalence, batch-size and latency checks are run by
  `python -m src.export_onnx`.
- Quantization is not applied; therefore there is no quantized model size.

## Install / run (Python 3.12)
```powershell
python -m pip install torch numpy pandas scikit-learn onnx onnxruntime
python -m src.train
python -m src.export_onnx --model models/neural_network_real_data/best_model.pth --output models/neural_network_real_data/v5_employee_history.onnx --opset 17 --warmup 50 --runs 1000
```
