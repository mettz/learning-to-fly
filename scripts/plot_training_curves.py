#!/usr/bin/env python3
import argparse
import h5py
import matplotlib.pyplot as plt

def main(path):
    with h5py.File(path, "r") as f:
        steps = f["step"][()]
        returns_mean = f["returns_mean"][()]
        returns_std = f["returns_std"][()]
        ep_len_mean = f["episode_length_mean"][()]
        ep_len_std = f["episode_length_std"][()]

    # Plot returns with error band
    plt.figure(figsize=(8,5))
    plt.plot(steps, returns_mean, label="Returns mean")
    plt.fill_between(
        steps,
        returns_mean - returns_std,
        returns_mean + returns_std,
        alpha=0.3,
        label="Returns std"
    )
    plt.xlabel("Step")
    plt.ylabel("Return")
    plt.title("Learning Curve (Returns)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Plot episode lengths with error band
    plt.figure(figsize=(8,5))
    plt.plot(steps, ep_len_mean, label="Episode length mean")
    plt.fill_between(
        steps,
        ep_len_mean - ep_len_std,
        ep_len_mean + ep_len_std,
        alpha=0.3,
        label="Episode length std"
    )
    plt.xlabel("Step")
    plt.ylabel("Episode Length")
    plt.title("Learning Curve (Episode Length)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot learning curves from an HDF5 file")
    parser.add_argument("path", help="Path to the .h5 file")
    args = parser.parse_args()
    main(args.path)