import os, numpy as np
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)
import evaluate
import torch

# ---- konfig (ändra om du vill) ----
MODEL_NAME = os.getenv("MODEL_NAME", "prajjwal1/bert-tiny")  # snabb CPU-modell
TRAIN_SPLIT = os.getenv("TRAIN_SPLIT", "train[:1000]")   # ~1000 rader
EVAL_SPLIT  = os.getenv("EVAL_SPLIT",  "test[:500]")
MAX_LEN     = int(os.getenv("MAX_LEN", "64"))
EPOCHS      = int(os.getenv("EPOCHS",  "1"))
BATCH_SIZE  = int(os.getenv("BATCH_SIZE", "8"))
OUT_DIR     = os.getenv("OUT_DIR", "./outputs/model")

def main():
    print(">>> Using torch version:", torch.__version__)
    print(">>> Loading dataset…")

    #TRAIN_SPLIT = os.getenv("TRAIN_SPLIT", "train[:1000]")   # ~1000 rader
    #EVAL_SPLIT  = os.getenv("EVAL_SPLIT",  "test[:500]")

    train_ds = load_dataset("fancyzhx/yelp_polarity", split=TRAIN_SPLIT)
    eval_ds  = load_dataset("fancyzhx/yelp_polarity", split=EVAL_SPLIT)

    print(">>> Loading tokenizer & model:", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=MAX_LEN)

    print(">>> Tokenizing…")
    train_ds = train_ds.map(tok, batched=True).remove_columns(["text"]).rename_column("label","labels")
    eval_ds  = eval_ds.map(tok, batched=True).remove_columns(["text"]).rename_column("label","labels")
    train_ds.set_format(type="torch")
    eval_ds.set_format(type="torch")

    metric = evaluate.load("accuracy")
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return metric.compute(predictions=preds, references=labels)

    args = TrainingArguments(
        output_dir="./results",
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        evaluation_strategy="epoch",
        logging_steps=1,
        report_to=[],
        disable_tqdm=False
    )

    print(">>> Starting training on CPU…")
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    print(">>> Final evaluation…")
    print(trainer.evaluate())

    print(">>> Saving model to:", OUT_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(">>> Done.")

if __name__ == "__main__":
    main()
