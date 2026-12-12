"""Epoch recovery for the local VGG launcher. Each committed directory is complete."""
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

import tensorflow as tf


def _publish(source, target):
    tmp = target.with_suffix(target.suffix + ".partial")
    shutil.copyfile(source, tmp)
    os.replace(tmp, target)


class EpochRecovery(tf.keras.callbacks.Callback):
    def __init__(self, model, best_path, log_path, steps, patience, config):
        super().__init__()
        self.set_model(model)
        self.best_path = Path(best_path)
        self.log_path = Path(log_path)
        self.root = self.best_path.parent / (self.log_path.stem + "_resume")
        self.root.mkdir(exist_ok=True)
        self.patience = patience
        self.config = config
        self.history = []
        self.checkpoint = tf.train.Checkpoint(model=model, optimizer=model.optimizer)
        saved = sorted(self.root.glob("epoch-[0-9]*"))
        if saved:
            previous = saved[-1]
            state = json.loads((previous / "state.json").read_text())
            if state["config"] != config:
                raise ValueError("Incompatible training settings for " + str(previous))
            self.history = state["history"]
            opt = getattr(model.optimizer, "inner_optimizer", model.optimizer)
            opt.build(model.trainable_variables)
            self.checkpoint.read(str(previous / "train")).assert_consumed()
            _publish(previous / "best.weights.h5", self.best_path)
            _publish(previous / "history.csv", self.log_path)
            print(f"[Resume] Restored epoch {len(self.history)}, optimizer step "
                  f"{int(model.optimizer.iterations.numpy())}.")
        elif self.best_path.exists() or (self.log_path.exists() and self.log_path.stat().st_size):
            # The original trainer only saved improving epochs, without optimizer slots.
            with self.log_path.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            if not rows or any(int(r["epoch"]) != i for i, r in enumerate(rows)):
                raise ValueError("Cannot match legacy weights to a continuous epoch log.")
            best = max(range(len(rows)), key=lambda i: float(rows[i]["val_accuracy"]))
            model.load_weights(str(self.best_path))
            self.history = rows[:best + 1]
            model.optimizer.iterations.assign(len(self.history) * steps)
            print(f"[Resume] Legacy best epoch {len(self.history)}. AdamW moments reset.")
        self.initial_epoch = len(self.history)
        values = [float(row["val_accuracy"]) for row in self.history]
        self.best = max(values, default=float("-inf"))
        self.wait = len(values) - 1 - values.index(self.best) if values else 0

    def on_epoch_end(self, epoch, logs=None):
        if epoch != len(self.history):
            raise RuntimeError("Unexpected epoch number during recovery")
        score = float(logs["val_accuracy"])
        improved = score > self.best
        self.wait = 0 if improved else self.wait + 1
        if improved:
            self.best = score
        self.history.append({"epoch": epoch, **{k: float(v) for k, v in logs.items()}})
        stage = Path(tempfile.mkdtemp(prefix="pending-", dir=self.root))
        self.checkpoint.write(str(stage / "train"))
        if improved:
            self.model.save_weights(str(stage / "best.weights.h5"))
        else:
            shutil.copyfile(self.best_path, stage / "best.weights.h5")
        with (stage / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.history[0].keys())
            writer.writeheader()
            writer.writerows(self.history)
        (stage / "state.json").write_text(json.dumps(
            {"config": self.config, "history": self.history}, allow_nan=False))
        # Interrupted writes stay under pending-* and cannot replace the last good epoch.
        dest = self.root / f"epoch-{epoch + 1:06d}"
        stage.rename(dest)
        if improved:
            _publish(dest / "best.weights.h5", self.best_path)
        _publish(dest / "history.csv", self.log_path)
        for old in sorted(self.root.glob("epoch-[0-9]*"))[:-2]:
            shutil.rmtree(old, ignore_errors=True)
        print(f"\n[Resume] Saved epoch {epoch + 1}, best val_accuracy={self.best:.5f}")
        if not improved and self.wait >= self.patience:
            self.model.stop_training = True
            print(f"Early stopping at epoch {epoch + 1}")
