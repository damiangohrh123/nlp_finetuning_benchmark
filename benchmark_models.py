#!/usr/bin/env python3
from pathlib import Path
import json, time, argparse, statistics
import torch, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support, confusion_matrix

def load_jsonl(path):
    rows=[]
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            rows.append((obj.get("text",""), int(obj.get("label",0))))
    return rows

def get_temperature(model_dir):
    p = Path(model_dir) / "temperature.pt"
    if p.exists():
        try:
            return float(torch.load(str(p), map_location="cpu").get("temperature",1.0))
        except Exception:
            return 1.0
    return 1.0

def infer_probs(model, tokenizer, texts, device, temperature=1.0, batch_size=32, max_len=256):
    model.to(device).eval()
    probs=[]
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc = tokenizer(batch, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
            enc = {k:v.to(device) for k,v in enc.items()}
            out = model(**enc)
            logits = out.logits
            scaled = logits / temperature
            p = torch.softmax(scaled, dim=-1)[:,1].cpu().numpy()
            probs.extend(p.tolist())
    return np.array(probs)

def eval_on_test(model_dir, rows, device, batch_size):
    texts = [t for t,_ in rows]
    labels = np.array([l for _,l in rows])
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    temp = get_temperature(model_dir)
    probs = infer_probs(model, tokenizer, texts, device, temperature=temp, batch_size=batch_size)
    # metrics
    try:
        auc = float(roc_auc_score(labels, probs))
    except Exception:
        auc = None
    preds = (probs >= 0.5).astype(int)
    acc = float(accuracy_score(labels, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    cm = confusion_matrix(labels, preds).tolist()  # [[TN, FP], [FN, TP]]
    return dict(auc=auc, acc=acc, prec=float(prec), rec=float(rec), f1=float(f1), confmat=cm, temp=float(temp))

def bench_latency(model_dir, device, batch_size, n_samples):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    # prepare sample texts (repeat a short text if n_samples small)
    sample = "This is a test sentence for latency measurement."
    texts = [sample]*n_samples
    # warmup
    for _ in range(5):
        enc = tokenizer(texts[:batch_size], truncation=True, padding=True, return_tensors="pt")
        enc = {k:v.to(device) for k,v in enc.items()}
        with torch.no_grad(): _ = model(**enc)
    # optional GPU peak memory for a single forward
    gpu_peak = None
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        enc = tokenizer(texts[:batch_size], truncation=True, padding=True, return_tensors="pt")
        enc = {k:v.to(device) for k,v in enc.items()}
        with torch.no_grad(): _ = model(**enc)
        torch.cuda.synchronize()
        gpu_peak = int(torch.cuda.max_memory_allocated(device) / (1024**2))
    # timed run
    t0 = time.time()
    total = 0
    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            batch = texts[i:i+batch_size]
            enc = tokenizer(batch, truncation=True, padding=True, return_tensors="pt")
            enc = {k:v.to(device) for k,v in enc.items()}
            _ = model(**enc)
            total += len(batch)
    torch.cuda.synchronize() if device.startswith("cuda") and torch.cuda.is_available() else None
    elapsed = time.time() - t0
    throughput = total/elapsed if elapsed>0 else None
    avg_latency_ms = (elapsed/total*1000) if total>0 else None
    return dict(n_samples=total, batch_size=batch_size, elapsed_s=float(elapsed), throughput_s=throughput, avg_latency_ms=avg_latency_ms, gpu_peak_mb=gpu_peak)

def model_disk_size_mb(model_dir):
    total=0
    for p in Path(model_dir).rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except Exception:
                pass
    return int(total / (1024**2))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["results_distilbert_model","results_electra_model","results_roberta_model"])
    p.add_argument("--test", default="combined_dataset/test.jsonl")
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--n_latency", type=int, default=512, help="samples for latency benchmark")
    p.add_argument("--out", default="benchmark_results.json")
    args = p.parse_args()

    rows = load_jsonl(args.test)
    if not rows:
        raise SystemExit("Test file empty or not found: " + args.test)

    results = {}
    for m in args.models:
        print("Benchmarking:", m)
        res_eval = eval_on_test(m, rows, args.device, args.batch_size)
        res_lat = bench_latency(m, args.device, args.batch_size, args.n_latency)
        size_mb = model_disk_size_mb(m)
        results[m] = {"eval": res_eval, "latency": res_lat, "disk_mb": size_mb}
        print(f"  eval: AUC={res_eval['auc']:.4f} Acc={res_eval['acc']:.4f} F1={res_eval['f1']:.4f}  temp={res_eval['temp']:.4f}")
        print(f"  confmat: {res_eval['confmat']}")
        print(f"  latency: {res_lat['throughput_s']:.1f} samples/s  avg_latency={res_lat['avg_latency_ms']:.2f} ms  gpu_peak_mb={res_lat.get('gpu_peak_mb')}")
        print(f"  disk size: {size_mb} MB\n")

    Path(args.out).write_text(json.dumps(results, indent=2))
    print("Saved report to", args.out)

if __name__=="__main__":
    main()