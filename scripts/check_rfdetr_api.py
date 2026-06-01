"""Probe the actually-installed rfdetr API + GPU, write findings to a file we can read."""
import inspect
import json

out = {}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        out["device"] = torch.cuda.get_device_name(0)
        x = torch.rand(2048, 2048, device="cuda")
        out["gpu_matmul_ok"] = bool((x @ x).sum().item() > 0)
except Exception as e:
    out["torch_err"] = repr(e)

try:
    import rfdetr
    out["rfdetr_classes"] = sorted(n for n in dir(rfdetr) if n.startswith("RFDETR"))
except Exception as e:
    out["rfdetr_err"] = repr(e)

try:
    from rfdetr import RFDETRSmall
    out["train_sig"] = str(inspect.signature(RFDETRSmall.train))
    out["predict_sig"] = str(inspect.signature(RFDETRSmall.predict))
except Exception as e:
    out["sig_err"] = repr(e)

try:
    from rfdetr.config import TrainConfig
    out["train_fields"] = list(TrainConfig.model_fields.keys())
except Exception as e:
    out["traincfg_err"] = repr(e)

with open("_api.json", "w") as f:
    json.dump(out, f, indent=2)
print("wrote _api.json")
