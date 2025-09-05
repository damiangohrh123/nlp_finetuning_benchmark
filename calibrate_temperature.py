from pathlib import Path
import json, argparse, random
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def load_calib(path):
    rows=[]
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            rows.append((obj.get("text",""), int(obj.get("label",0))))
    return rows

def logits_for_rows(model, tokenizer, rows, device, batch_size=32, max_len=256):
    model.to(device).eval()
    logits_list=[]; labels=[]
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i+batch_size]
            texts = [t for t,_ in batch]
            labs  = [l for _,l in batch]
            enc = tokenizer(texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
            enc = {k:v.to(device) for k,v in enc.items()}
            out = model(**enc)
            logits_list.append(out.logits.detach().cpu())
            labels.extend(labs)
    return torch.cat(logits_list, dim=0), torch.tensor(labels, dtype=torch.long)

def fit_temperature(logits, labels, device, max_iter=200):
    temperature = torch.nn.Parameter(torch.ones(1, device=device))
    optimizer = torch.optim.LBFGS([temperature], lr=0.1, max_iter=max_iter)
    nll = torch.nn.CrossEntropyLoss()
    logits = logits.to(device); labels = labels.to(device)
    def closure():
        optimizer.zero_grad()
        loss = nll(logits / temperature.expand_as(logits), labels)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(temperature.detach().cpu().item())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--calib", default="combined_dataset/calibration.jsonl")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    rows = load_calib(args.calib)
    if not rows:
        raise SystemExit("Calibration file empty or not found: " + args.calib)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    logits, labels = logits_for_rows(model, tokenizer, rows, args.device)
    temp = fit_temperature(logits, labels, args.device)
    outpath = Path(args.out or Path(args.model)/"temperature.pt")
    outpath.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"temperature": temp}, outpath)
    print("Saved temperature:", temp, "->", outpath)

if __name__=="__main__":
    main()