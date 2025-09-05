from pathlib import Path
import json
import torch
from torch.nn import CrossEntropyLoss
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)

class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if labels is None:
            # fallback to model loss
            return (outputs.loss, outputs) if return_outputs else outputs.loss
        loss_fct = CrossEntropyLoss(weight=self.class_weights.to(self.args.device)) if self.class_weights is not None else CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

def compute_class_weights(train_file):
    counts = [0, 0]
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            lab = int(obj.get("label", 0))
            counts[lab] += 1
    total = counts[0] + counts[1]
    if counts[0] == 0 or counts[1] == 0:
        # degenerate -> uniform
        return torch.tensor([1.0, 1.0], dtype=torch.float32)
    w0 = total / (2.0 * counts[0])
    w1 = total / (2.0 * counts[1])
    return torch.tensor([w0, w1], dtype=torch.float32)

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--train", default="combined_dataset/train.jsonl")
    p.add_argument("--test", default="combined_dataset/test.jsonl")
    p.add_argument("--output", default="results_distilbert_model")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_len", type=int, default=256)
    args = p.parse_args()

    train_path = Path(args.train)
    test_path = Path(args.test)
    if not train_path.exists():
        raise SystemExit(f"Train file not found: {train_path}")

    # dataset
    data_files = {}
    data_files["train"] = str(train_path)
    if test_path.exists():
        data_files["test"] = str(test_path)
    ds = load_dataset("json", data_files=data_files)

    # tokenizer / model
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)

    def preprocess(ex):
        txt = ex.get("text") or ex.get("statement") or ""
        return tokenizer(txt, truncation=True, max_length=args.max_len)

    ds = ds.map(lambda x: preprocess(x), batched=False)
    ds = ds.map(lambda x: {"labels": x.get("label", 0)}, batched=False)

    data_collator = DataCollatorWithPadding(tokenizer)

    # class weights
    class_weights = compute_class_weights(str(train_path))
    print("class_weights:", class_weights.tolist())

    # build TrainingArguments in a way compatible with older transformers versions
    ta_kwargs = dict(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        learning_rate=args.lr,
        logging_steps=100,
        load_best_model_at_end=False,
        fp16=torch.cuda.is_available(),
    )
    training_args = TrainingArguments(**ta_kwargs)

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"] if "test" in ds else None,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)

if __name__ == "__main__":
    main()
