import os
import socket
import numpy as np
import torch
import torch.distributed as dist
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import evaluate

# -----------------------------
# Env / defaults
# -----------------------------
MODEL_NAME = os.getenv("MODEL_NAME", "prajjwal1/bert-tiny")
DATASET_ID = os.getenv("DATASET_ID", "fancyzhx/yelp_polarity")  # byt om du vill
TRAIN_SPLIT = os.getenv("TRAIN_SPLIT", "train[:1000]")
EVAL_SPLIT  = os.getenv("EVAL_SPLIT",  "test[:500]")

MAX_LEN   = int(os.getenv("MAX_LEN", "64"))
EPOCHS    = int(os.getenv("EPOCHS", "1"))
BATCH_T   = int(os.getenv("BATCH_SIZE", "8"))
SEED      = int(os.getenv("SEED", "42"))

# CPU/IO tuning
OMP_THREADS   = int(os.getenv("OMP_NUM_THREADS", str(max(1, os.cpu_count() // 2))))
TORCH_THREADS = int(os.getenv("TORCH_NUM_THREADS", str(max(1, os.cpu_count() // 2))))
NUM_WORKERS   = int(os.getenv("DATALOADER_WORKERS", "2"))

# Output (gör unik dir per pod/host, så parallella körningar inte krockar)
BASE_OUT = os.getenv("OUT_DIR", "/outputs/model")
POD_TAG  = os.getenv("POD_NAME", socket.gethostname())
OUT_DIR  = os.path.join(BASE_OUT, POD_TAG)

def is_dist():
    return dist.is_available() and dist.is_initialized()

def is_main_process():
    if not is_dist():
        return True
    return dist.get_rank() == 0

def main():
    # ---- CPU trådpolicy ----
    os.environ["OMP_NUM_THREADS"] = str(OMP_THREADS)
    torch.set_num_threads(TORCH_THREADS)

    print(f">>> Using torch version: {torch.__version__}")
    print(f">>> Threads: OMP={OMP_THREADS}, TORCH={TORCH_THREADS}, dataloader_workers={NUM_WORKERS}")
    print(f">>> Output dir: {OUT_DIR}")

    # ---- Data ----
    print(">>> Loading dataset…")
    train_ds = load_dataset(DATASET_ID, split=TRAIN_SPLIT)
    eval_ds  = load_dataset(DATASET_ID, split=EVAL_SPLIT)

    # ---- Model/Tokenizer ----
    print(f">>> Loading tokenizer & model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    def tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
        )

    print(">>> Tokenizing…")
    train_ds = train_ds.map(tok, batched=True).remove_columns(["text"]).rename_column("label", "labels")
    eval_ds  = eval_ds.map(tok, batched=True).remove_columns(["text"]).rename_column("label", "labels")
    train_ds.set_format(type="torch")
    eval_ds.set_format(type="torch")

    # ---- Metrics ----
    metric = evaluate.load("accuracy")
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return metric.compute(predictions=preds, references=labels)

    # ---- Training args ----
    args = TrainingArguments(
        output_dir="./results",
        per_device_train_batch_size=BATCH_T,
        per_device_eval_batch_size=BATCH_T,
        dataloader_num_workers=NUM_WORKERS,
        num_train_epochs=EPOCHS,
        evaluation_strategy="epoch",
        logging_steps=10,
        seed=SEED,
        report_to=[],                # inga externa loggers
        disable_tqdm=False,
        ddp_find_unused_parameters=False,  # harmless även i single-proc
    )

    print(">>> Starting training… (distributed:", is_dist(), ")")
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    print(">>> Final evaluation…")
    eval_res = trainer.evaluate()
    if is_main_process():
        print(eval_res)

    # ---- Save only on rank 0 ----
    if is_main_process():
        print(">>> Saving model to:", OUT_DIR)
        os.makedirs(OUT_DIR, exist_ok=True)
        model.save_pretrained(OUT_DIR)
        tokenizer.save_pretrained(OUT_DIR)
        print(">>> Done.")
    else:
        print(">>> Non-main rank: skipping save()")

if __name__ == "__main__":
    main()
