from pathlib import Path
import json
import random
import shutil
import argparse

ROOT = Path.cwd()
UNCOMB = ROOT / "uncombined_datasets"
OUT_DIR = ROOT / "combined_dataset"

def iter_jsonl(p):
    with p.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line=line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue

def norm_text(s):
    return " ".join(s.strip().split()).strip()

def gather_uncombined():
    items = []
    # walk jsonl files under uncombined_datasets (skip daily_dialog handling here)
    for p in sorted(UNCOMB.rglob("*.jsonl")):
        # skip the daily_dialog file (we'll handle it separately)
        if "daily_dialog" in str(p).lower():
            continue
        for obj in iter_jsonl(p):
            txt = obj.get("text") or obj.get("statement") or obj.get("content") or obj.get("review") or ""
            if not txt:
                continue
            lab = obj.get("label", obj.get("is_deceptive", obj.get("deceptive", None)))
            if lab is None:
                # treat unlabeled as negative by default
                lab = 0
            try:
                lab = int(lab)
            except Exception:
                lab = 1 if str(lab).strip().lower() in ("1","true","deceptive","fake") else 0
            items.append({"text": str(txt), "label": int(lab)})
    return items

def include_daily_dialog(items, n_daily, seed):
    dd_path = UNCOMB / "daily_dialog_dataset" / "daily_dialog.jsonl"
    if not dd_path.exists() or n_daily <= 0:
        return items, 0
    dd_utts = []
    for obj in iter_jsonl(dd_path):
        t = obj.get("text")
        if not t:
            continue
        dd_utts.append(norm_text(str(t)))
    # remove any already present
    existing = set(norm_text(it["text"]).lower() for it in items)
    candidates = [u for u in dd_utts if u.lower() not in existing]
    if not candidates:
        return items, 0
    random.seed(seed)
    n = min(n_daily, len(candidates))
    sampled = random.sample(candidates, n)
    for s in sampled:
        items.append({"text": s, "label": 0})
    return items, n

def include_conv_positives(items):
    p = UNCOMB / "conv_positives.jsonl"
    added = 0
    if not p.exists():
        return items, added
    for obj in iter_jsonl(p):
        txt = obj.get("text")
        if not txt: continue
        lab = obj.get("label", 1)
        try:
            lab = int(lab)
        except:
            lab = 1
        items.append({"text": str(txt), "label": int(lab)})
        added += 1
    return items, added

def dedupe_and_split(all_items, test_frac, seed):
    seen = set()
    kept = []
    for it in all_items:
        n = norm_text(it["text"]).lower()
        if n in seen: 
            continue
        seen.add(n)
        kept.append({"text": norm_text(it["text"]), "label": int(it["label"])})
    random.seed(seed)
    random.shuffle(kept)
    N = len(kept)
    n_test = max(1, int(N * test_frac))
    test = kept[:n_test]
    train = kept[n_test:]
    return train, test, N

def write_jsonl(items, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps({"text": it["text"], "label": int(it["label"])}, ensure_ascii=False) + "\n")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_daily", type=int, default=15000, help="number of DailyDialog negatives to include")
    p.add_argument("--test_frac", type=float, default=0.1, help="fraction for test split")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    # remove combined_dataset if exists (no backup)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Gathering uncombined datasets...")
    items = gather_uncombined()
    print(f"Base items gathered: {len(items):,}")

    items, added_conv_pos = include_conv_positives(items)
    if added_conv_pos:
        print(f"Included {added_conv_pos} conversational positives from uncombined_datasets/conv_positives.jsonl")

    items, added = include_daily_dialog(items, args.n_daily, args.seed)
    if added:
        print(f"Sampled and included {added} DailyDialog negatives")

    train, test, total = dedupe_and_split(items, args.test_frac, args.seed)
    write_jsonl(train, OUT_DIR / "train.jsonl")
    write_jsonl(test, OUT_DIR / "test.jsonl")

    pos = sum(1 for x in train+test if int(x["label"])==1)
    neg = sum(1 for x in train+test if int(x["label"])==0)
    print(f"Rebuilt combined_dataset: total={total:,} train={len(train):,} test={len(test):,}")
    print(f"Positives={pos:,} Negatives={neg:,} pos_rate={pos/total:.4f}")

if __name__ == "__main__":
    main()