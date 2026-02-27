"""
train.py
--------
Entry-point for training the skin cancer classification model.

Usage:
    python src/train.py \
        --data_dir  data/ \
        --output_dir outputs/ \
        --model_dir  models/ \
        --epochs     50 \
        --batch_size 32 \
        --lr         1e-4 \
        --use_focal  \
        --seed       42
"""

import os
import sys
import argparse

# Ensure project root is on path when running as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import get_datasets
from src.model       import build_model, unfreeze_model
from src.utils       import set_seed, ensure_dirs, get_callbacks, print_gpu_info
from src.evaluate    import run_evaluation


# ─────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train EfficientNetB0 for Skin Cancer Classification"
    )
    parser.add_argument("--data_dir",   type=str, default="data",
                        help="Root data dir with benign/ and malignant/ sub-folders")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Directory to save plots and evaluation results")
    parser.add_argument("--model_dir",  type=str, default="models",
                        help="Directory to save trained model and logs")
    parser.add_argument("--epochs",     type=int, default=50,
                        help="Maximum number of training epochs (default: 50)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Mini-batch size (default: 32)")
    parser.add_argument("--lr",         type=float, default=1e-4,
                        help="Initial Adam learning rate (default: 1e-4)")
    parser.add_argument("--use_focal",  action="store_true",
                        help="Use Focal Loss instead of Binary Cross-Entropy")
    parser.add_argument("--fine_tune",  action="store_true",
                        help="Unfreeze base after warm-up and fine-tune")
    parser.add_argument("--fine_tune_epochs", type=int, default=20,
                        help="Additional epochs for fine-tuning (default: 20)")
    parser.add_argument("--seed",       type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--dropout1",   type=float, default=0.5)
    parser.add_argument("--dropout2",   type=float, default=0.3)
    return parser.parse_args()


# ─────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────
def main():
    args = parse_args()

    # ── Setup ───────────────────────────────
    set_seed(args.seed)
    print_gpu_info()
    ensure_dirs(args.output_dir, args.model_dir)

    # ── Data ────────────────────────────────
    print("\n[Train] Loading datasets ...")
    train_ds, val_ds, test_ds, class_weights, (test_paths, test_labels) = \
        get_datasets(args.data_dir, batch_size=args.batch_size, seed=args.seed)

    # ── Model ───────────────────────────────
    print("\n[Train] Building model ...")
    model = build_model(
        img_size=224,
        dropout_1=args.dropout1,
        dropout_2=args.dropout2,
        use_focal=args.use_focal,
        learning_rate=args.lr,
        freeze_base=True,
    )
    model.summary(line_length=90)

    # ── Paths ───────────────────────────────
    best_model_path = os.path.join(args.model_dir, "best_model.h5")
    csv_log_path    = os.path.join(args.model_dir, "training_log.csv")

    callbacks = get_callbacks(
        model_save_path=best_model_path,
        csv_log_path=csv_log_path,
        patience=7,
    )

    # ── Phase 1: Warm-up (frozen backbone) ──
    print(f"\n[Train] Phase 1: Warm-up training for up to {args.epochs} epochs ...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Phase 2: Fine-tuning (optional) ─────
    if args.fine_tune:
        print(f"\n[Train] Phase 2: Fine-tuning for up to {args.fine_tune_epochs} epochs ...")
        model = unfreeze_model(model, learning_rate=args.lr / 10)

        ft_model_path = os.path.join(args.model_dir, "best_model_finetuned.h5")
        ft_csv_path   = os.path.join(args.model_dir, "finetuning_log.csv")
        ft_callbacks  = get_callbacks(
            model_save_path=ft_model_path,
            csv_log_path=ft_csv_path,
            patience=7,
        )

        history_ft = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            class_weight=class_weights,
            callbacks=ft_callbacks,
            verbose=1,
        )
        best_model_path = ft_model_path
        # Merge histories for a continuous plot
        for key in history.history:
            history.history[key].extend(history_ft.history.get(key, []))

    # ── Evaluation ──────────────────────────
    print("\n[Train] Loading best model for evaluation ...")
    # Rebuild model and load best weights
    best_model = build_model(
        img_size=224,
        dropout_1=args.dropout1,
        dropout_2=args.dropout2,
        use_focal=args.use_focal,
        learning_rate=args.lr,
        freeze_base=False,  # Unfreeze for evaluation
    )
    best_model.load_weights(best_model_path)

    run_evaluation(
        model=best_model,
        test_ds=test_ds,
        test_labels=test_labels,
        history=history,
        output_dir=args.output_dir,
        class_names=["Benign", "Malignant"],
    )

    print(f"\n[Train] Training complete. Outputs saved to '{args.output_dir}/'")


if __name__ == "__main__":
    main()
