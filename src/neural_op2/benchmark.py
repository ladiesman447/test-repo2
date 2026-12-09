import numpy as np
import torch
import matplotlib.pyplot as plt
import time

from neuralop.models import FNO
from src.neural_op2.data_gathering import solve_poisson
from src.neural_op2.pinn import train_PINN, train_HardConstrainedPINN, evaluate_pinn_on_grid
from helper_functions.utils import np_relative_l2_error, relative_l2_error
import argparse
from pathlib import Path
import pickle

#DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

def benchmark_classical_solver(F_test, U_test, grid_size):
    errors = []
    times = []
    
    for i in range(F_test.shape[0]):
        f = F_test[i]
        u_true = U_test[i]

        start_time = time.time()
        u_pred = solve_poisson(f, grid_size)
        end_time = time.time() - start_time

        times.append(end_time)

        errors.append(np_relative_l2_error(u_pred, u_true))

    return np.array(errors), np.array(times)

def benchmark_PINN(F_test, U_test, grid_size, n_pinn, n_iters, device):
    errors = []
    times = []

    for i in range(n_pinn):
        f_grid = torch.from_numpy(F_test[i]).float()
        u_true = torch.from_numpy(U_test[i]).float()

        model, training_time = train_PINN(f_grid, n_iters=n_iters, device=device)

        times.append(training_time)

        u_pred = evaluate_pinn_on_grid(model, grid_size, device)
        errors.append(np_relative_l2_error(u_pred, u_true))

    return np.array(errors), np.array(times)

def benchmark_HardConstrainedPINN(F_test, U_test, grid_size, n_pinn, n_iters, device):
    errors = []
    times = []

    for i in range(n_pinn):
        f_grid = torch.from_numpy(F_test[i]).float()
        u_true = torch.from_numpy(U_test[i]).float()

        model, training_time = train_HardConstrainedPINN(f_grid, n_iters=n_iters, device=device)

        times.append(training_time)

        u_pred = evaluate_pinn_on_grid(model, grid_size, device)
        errors.append(np_relative_l2_error(u_pred, u_true))

    return np.array(errors), np.array(times)

def load_fno(ckpt_path, device):
    model = FNO.from_checkpoint(save_folder = f'{ckpt_path}', save_name='best_model', map_location=device)#.to(device)
    model.eval()
    # appears to work c:
    # ckpt = torch.load(ckpt_path, map_location=device)
    # cfg = ckpt["config"]
    # model = FNO(cfg).to(device)
    # model.load_state_dict(ckpt["model_state_dict"])
    # model.eval()
    return model

def benchmark_FNO(model, F_test, U_test, device):
    errors = []
    times = []

    f = torch.from_numpy(F_test[0]).float().to(device)
    print(f"Input shape: {f.shape}")
    u_true = torch.from_numpy(U_test[0]).float().to(device)
    print(f"Ground truth shape: {u_true.shape}")


    start_time = time.time()
    with torch.no_grad():
        u_pred = model(f)
    end_time = time.time() - start_time

    times.append(end_time / F_test.shape[0])  # average time per sample

    errors.append(relative_l2_error(u_pred.cpu(), u_true.cpu()))
    return np.array(errors), np.array(times)

def make_crossover_plot(fno_train_time, fno_per_sample_time, classical_time_avg,
                         pinn_time_avg, out_path, max_problems=200):
    n = np.arange(1, max_problems + 1)

    classical_cum = classical_time_avg * n
    pinn_cum = pinn_time_avg * n
    fno_cum = fno_train_time + fno_per_sample_time * n

    plt.figure(figsize=(7, 5))
    plt.plot(n, classical_cum, label="Classical FD solver", linewidth=2)
    plt.plot(n, pinn_cum, label="PINN (retrained per instance)", linewidth=2)
    plt.plot(n, fno_cum, label="FNO (one-time train + fast inference)", linewidth=2)
    plt.xlabel("Number of problems solved")
    plt.ylabel("Cumulative wall-clock time (s, log scale)")
    plt.title("Amortized cost: FNO vs. classical solver vs. PINN")
    plt.legend()
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved crossover plot to {out_path}")

    crossover_classical = fno_train_time / max(classical_time_avg - fno_per_sample_time, 1e-12)
    crossover_pinn = fno_train_time / max(pinn_time_avg - fno_per_sample_time, 1e-12)
    print(f"Estimated break-even point vs. classical solver: ~{crossover_classical:.0f} problems")
    print(f"Estimated break-even point vs. PINN: ~{crossover_pinn:.1f} problems")


def main(args):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}\n")
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    test_data = np.load(data_dir / "test_data.npz")
    F_test, U_test = test_data["f"], test_data["u"]
    grid_size = F_test.shape[-1]

    print(f"Loaded {F_test.shape[0]} test problems at {grid_size}x{grid_size}.\n")

    print("Benchmarking classical FD solver...")
    classical_times, classical_errors = benchmark_classical_solver(F_test, U_test, grid_size)
    print(f"  mean time/instance: {classical_times.mean():.4e}s | mean rel-L2: {classical_errors.mean():.4e}\n")

    print("Loading trained FNO and benchmarking...")
    fno_ckpt = Path(args.ckpt_dir) #/ "best_model_state_dict.pt"
    print(fno_ckpt)
    if not fno_ckpt.exists():
        raise FileNotFoundError(f"No checkpoint at {fno_ckpt}. Run 'python -m src.train_fno' first.")

    fno_train_time = 0.0
    metadata_path = Path(args.ckpt_dir) / "best_model_metadata.pkl"
    print(metadata_path)
    # Z:\Python projects\Github\neural_op2\checkpoints\best_model_metadata.pkl
    if metadata_path.exists():
        with open(metadata_path, "rb") as fh:
            #print(fh.read(5))
            metadata = torch.load(fh, map_location=device, weights_only=False) # this works
            #print(metadata)
            # fix "_pickle.UnpicklingError: persistent IDs in protocol 0 must be ASCII strings" error
        #print(metadata)
    #     fno_train_time = metadata.get("training_time", 0.0)

    fno_model = load_fno(fno_ckpt, device)
    fno_per_sample_time, fno_errors = benchmark_FNO(fno_model, F_test, U_test, device)
    print(f"  training time (one-time): {fno_train_time:.1f}s")
    print(f"  mean time/instance (inference only): {fno_per_sample_time:.4e}s | mean rel-L2: {fno_errors.mean():.4e}\n")

    # print(f"Benchmarking PINN baseline on {args.n_pinn} instances (this is the slow part)...")
    # pinn_times, pinn_errors = benchmark_pinn(F_test, U_test, grid_size, args.n_pinn, args.pinn_iters, device)
    # print(f"  mean time/instance: {pinn_times.mean():.4e}s | mean rel-L2: {pinn_errors.mean():.4e}\n")

    # print("=" * 60)
    # print(f"{'Method':<20}{'Mean rel-L2':<15}{'Mean time/instance':<20}")
    # print("=" * 60)
    # print(f"{'Classical FD':<20}{classical_errors.mean():<15.4e}{classical_times.mean():<20.4e}")
    # print(f"{'PINN (per-instance)':<20}{pinn_errors.mean():<15.4e}{pinn_times.mean():<20.4e}")
    # print(f"{'FNO (amortized)':<20}{fno_errors.mean():<15.4e}{fno_per_sample_time:<20.4e}")
    # print("=" * 60)

    # make_crossover_plot(
    #     fno_train_time, fno_per_sample_time,
    #     classical_times.mean(), pinn_times.mean(),
    #     out_path=results_dir / "crossover_plot.png",
    #     max_problems=args.max_problems,
    # )

    # np.savez(
    #     results_dir / "benchmark_results.npz",
    #     classical_times=classical_times, classical_errors=classical_errors,
    #     fno_per_sample_time=fno_per_sample_time, fno_errors=fno_errors, fno_train_time=fno_train_time,
    #     pinn_times=pinn_times, pinn_errors=pinn_errors,
    # )
    # print(f"Saved raw results to {results_dir / 'benchmark_results.npz'}")

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints")
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--n_pinn", type=int, default=15,
                    help="Number of test instances to run the (slow) PINN baseline on")
    p.add_argument("--pinn_iters", type=int, default=2000)
    p.add_argument("--max_problems", type=int, default=200,
                    help="X-axis range for the crossover plot")
    return p.parse_args()


if __name__ == "__main__":
    args = get_args()
    main(args)