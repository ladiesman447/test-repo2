from neuralop.models import FNO
from neuralop.training import Trainer
from neuralop.losses.data_losses import LpLoss

from helper_functions.utils import FNO_Dataset ## EDIT
from torch.utils.data import DataLoader
import torch
import time
import json
from pathlib import Path
import argparse

"""
Phase 3: training loop for the FNO model.

Usage:
    py -m src.neural_op2.train_fno_test --epochs 100 --batch_size 32
"""

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    train_ds = FNO_Dataset(data_dir / "train_data.npz") 
    val_ds = FNO_Dataset(data_dir / "val_data.npz")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True) 
    print(len(train_loader))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    cfg = {
        "in_channels": 1,
        "out_channels": 1,
        "hidden_channels": args.hidden,
        "n_modes": (args.modes, args.modes),
        "n_layers": args.n_layers,
    }

    model = FNO(**cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, args.epochs // 4), gamma=0.5
    )

    history = {"train_loss": [], "val_loss": [], "epoch_time": []}
    best_val_loss = float("inf")

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        model=model,
        n_epochs=args.epochs,
        device=device,
        wandb_log=True,
        log_output=False,
        eval_interval=args.log_every,
        verbose=True,
    )
    
    #f1,_ = next(iter(train_loader))
    l2_loss = LpLoss(d=2, p=2, reduction="sum")#*f1.shape[0] ?
    eval_losses = {"l2": l2_loss}
    
    t0 = time.time()
    out_train = trainer.train(
        train_loader=train_loader,
        test_loaders={"val": val_loader},
        optimizer=optimizer,
        scheduler=scheduler,
        training_loss=l2_loss,
        eval_losses=eval_losses,
        regularizer=None,
        save_best="val_l2",
        save_dir=ckpt_dir,
    )
    out_eval = trainer.evaluate(
        loss_dict=eval_losses,
        data_loader=val_loader,
        log_prefix="val",
    )
    epoch_time = time.time() - t0
    ### implement history tracking with save_every parameter
    # history["train_loss"].append(out_train["train_error"])
    # history["val_loss"].append(out_eval["_l2"])
    # history["epoch_time"].append(epoch_time)

    print(f"Best model state saved to: {ckpt_dir} as best_model_state_dict.pt"
          f"\nCorresponding metadata saved to: {ckpt_dir / 'best_model_metadata.pkl'}")

    print("training loss:", out_train)
    print("validation loss:", out_eval)
    
    print(f"Total training time: {epoch_time:.1f}s")

    print("\n\nCompleted.")

    return None

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--modes", type=int, default=12)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--log_every", type=int, default=5)
    return p.parse_args()


if __name__ == "__main__":
    args = get_args()
    train(args)
