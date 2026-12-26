"""Экспорт V5 в ONNX (opset>=17), эквивалентность, batch и latency."""
from __future__ import annotations
import argparse, json, time, platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.model import load_v5_checkpoint, count_parameters

class ExportWrapper(nn.Module):
    def __init__(self, model): super().__init__(); self.model=model
    def forward(self, x_num, x_cat): return self.model(x_num, x_cat)

def percentile_ms(session, feeds, warmup, runs):
    for _ in range(warmup): session.run(["prediction_scaled"], feeds)
    times=[]
    for _ in range(runs):
        t=time.perf_counter(); session.run(["prediction_scaled"], feeds)
        times.append((time.perf_counter()-t)*1000)
    return {"warmup_runs":warmup,"measured_runs":runs,
            "p50_ms_per_batch":float(np.percentile(times,50)),
            "p95_ms_per_batch":float(np.percentile(times,95)),
            "p99_ms_per_batch":float(np.percentile(times,99))}

def export(model_path, onnx_path, opset=17, runs=1000, warmup=50):
    if opset < 17: raise ValueError("opset должен быть не ниже 17.")
    try:
        import onnx, onnxruntime as ort
    except ImportError as e:
        raise ImportError("Установите: pip install onnx onnxruntime") from e
    model, ck = load_v5_checkpoint(model_path, "cpu")
    model.eval(); wrapper=ExportWrapper(model).eval()
    hp=ck["config"]["hyperparameters"]
    sizes=ck["category_sizes"]
    rng=np.random.default_rng(42)
    b=16
    x_num=torch.from_numpy(rng.normal(size=(b,len(ck["numeric_features"]))).astype("float32"))
    x_cat=np.column_stack([rng.integers(0,int(sizes[c]),size=b) for c in ck["categorical_features"]]).astype("int64")
    x_cat=torch.from_numpy(x_cat)
    out=Path(onnx_path); out.parent.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(wrapper,(x_num,x_cat),str(out),opset_version=opset,
          input_names=["x_num","x_cat"],output_names=["prediction_scaled"],
          dynamic_axes={"x_num":{0:"batch_size"},"x_cat":{0:"batch_size"},
                        "prediction_scaled":{0:"batch_size"}},
          do_constant_folding=True,dynamo=False)
    graph=onnx.load(str(out)); onnx.checker.check_model(graph)
    actual_opset=max(x.version for x in graph.opset_import if x.domain in ("","ai.onnx"))
    if actual_opset < 17: raise RuntimeError(f"Фактический opset {actual_opset} < 17")
    so=ort.SessionOptions()
    cpu=ort.InferenceSession(str(out),sess_options=so,providers=["CPUExecutionProvider"])
    feeds={"x_num":x_num.numpy(),"x_cat":x_cat.numpy()}
    with torch.no_grad(): pt=wrapper(x_num,x_cat).numpy()
    pred=cpu.run(["prediction_scaled"],feeds)[0]
    max_abs=float(np.max(np.abs(pt-pred)))
    if max_abs > 1e-3: raise RuntimeError(f"Эквивалентность не пройдена: max_abs={max_abs:.8g} > 1e-3")
    batch_checks=[]
    for bs in [1,2,8,16,32,128]:
        nnx=np.zeros((bs,len(ck["numeric_features"])),dtype=np.float32)
        cc=np.column_stack([rng.integers(0,int(sizes[c]),size=bs) for c in ck["categorical_features"]]).astype(np.int64)
        batch_feed={"x_num":nnx,"x_cat":cc}
        yy=cpu.run(["prediction_scaled"],batch_feed)[0]
        with torch.no_grad():
            pt_batch=wrapper(torch.from_numpy(nnx),torch.from_numpy(cc)).numpy()
        batch_error=float(np.max(np.abs(pt_batch-yy)))
        if yy.shape != (bs,1) or batch_error > 1e-3:
            raise RuntimeError(f"Проверка batch={bs} не пройдена: shape={yy.shape}, max_abs={batch_error:.8g}")
        batch_checks.append({"batch_size":bs,"output_shape":list(yy.shape),
                             "max_absolute_error":batch_error,"passed":True})
    cpu_latency=percentile_ms(cpu,feeds,warmup,runs)
    providers=ort.get_available_providers()
    gpu_latency=None; gpu_status="not_available"
    if "CUDAExecutionProvider" in providers:
        try:
            gpu=ort.InferenceSession(str(out),providers=["CUDAExecutionProvider","CPUExecutionProvider"])
            gpu_latency=percentile_ms(gpu,feeds,warmup,runs); gpu_status="measured"
        except Exception as e: gpu_status=f"unavailable: {type(e).__name__}: {e}"
    target_scale=float(ck["config"].get("target_scale",0.1))
    metadata={
      "model_name":"V5 Neural Residual Embedding + employee history",
      "architecture":"V5NeuralRegressor with employee-history features",
      "opset":int(actual_opset),
      "inputs":[{"name":"x_num","dtype":"float32","shape":["batch",len(ck["numeric_features"])],
                 "features":ck["numeric_features"]},
                {"name":"x_cat","dtype":"int64","shape":["batch",len(ck["categorical_features"])],
                 "features":ck["categorical_features"]}],
      "outputs":[{"name":"prediction_scaled","dtype":"float32","shape":["batch",1],
                  "meaning":"predicted target divided by target_scale"}],
      "preprocessing":{"numeric_transform":"log1p for all numeric features except Месяц; fitted SimpleImputer; fitted RobustScaler quantile_range=(10,90)",
                       "categorical_transform":"category_maps; unknown categories mapped to 0",
                       "employee_history":"prior months only; all-history and trailing 3 months; temporary normalized FIO key (or supplied unique personnel ID)"},
      "postprocessing":{"target_scale":target_scale,"prediction_hours":"maximum(prediction_scaled * target_scale, 0)"},
      "dynamic_batch":True,"quantization":{"applied":False},
      "parameter_count":count_parameters(model),
      "metrics_test":ck["config"].get("metrics_test",{}),
      "test_protocol":ck["config"].get("test_protocol",""),
      "identity_caveat":ck["config"].get("identity_caveat",""),
      "personal_data_saved":False
    }
    meta_path=out.with_name("model_metadata.json")
    meta_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    report={"model_path":str(out),"opset":actual_opset,"max_absolute_error":max_abs,
      "equivalence_threshold":1e-3,"equivalence_passed":max_abs<=1e-3,
      "dynamic_batch_checks":batch_checks,"providers_available":providers,
      "cpu_latency":cpu_latency,"gpu_status":gpu_status,"gpu_latency":gpu_latency,
      "model_size_bytes":out.stat().st_size,"quantized":False,
      "parameter_count":count_parameters(model),"metadata_path":str(meta_path),
      "torch_version":torch.__version__,"onnx_version":onnx.__version__,
      "onnxruntime_version":ort.__version__,"python_version":platform.python_version()}
    report_path=out.with_name("onnx_validation_report.json")
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="models/neural_network_real_data/best_model.pth")
    p.add_argument("--output",default="models/neural_network_real_data/v5_employee_history.onnx")
    p.add_argument("--opset",type=int,default=17)
    p.add_argument("--runs",type=int,default=1000)
    p.add_argument("--warmup",type=int,default=50)
    a=p.parse_args()
    export(a.model,a.output,a.opset,a.runs,a.warmup)
if __name__=="__main__": main()
