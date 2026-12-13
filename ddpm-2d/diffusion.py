from config import CONFIG
from schedule import extract, NoiseSchedule
from data import build_datasets
import torch
from typing import Optional
import os
import matplotlib.pyplot as plt


def q_sample(n_schedule: NoiseSchedule, x0: torch.Tensor, t:
              torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
    
    if noise is None: 
        noise = torch.randn_like(x0)

    x_shape = x0.shape
    sqrt_alpha_bar_t = extract(n_schedule.sqrt_alpha_bars, t, x_shape)
    sqrt_one_minus_alpha_bar_t = extract(n_schedule.sqrt_one_minus_alpha_bars, t, x_shape)
    x_t = sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise
    return x_t

def _test_q_sample():


    schedule = NoiseSchedule(CONFIG)
    x0 = torch.tensor(
        [
        [0.5, -1.0],
        [1.2, 0.3],
        [-0.8, 0.9]
        ]
        , dtype = torch.float32
    )

    t = torch.tensor([0, 299, 999], dtype = torch.long)
    noise = torch.tensor(
        [
            [0.2, 0.1],
            [-0.5, 1.0],
            [1.1, -0.4]
        ]
        , dtype = torch.float32
    )

    x_t = q_sample(schedule, x0, t, noise)
    print(f" Expected ~ [[0.502, -0.999], [0.367, 0.966], [1.095, -0.394]]\n, got" 
          f" {x_t}, if near, test passed")

    
def _test_plot():

    schedule = NoiseSchedule(CONFIG)

    dataset_dict = build_datasets(CONFIG)
    x0 = dataset_dict["train"]
    n = x0.shape[0]

    timesteps = [0, 49, 149, 299, 599, 999]
    fig, axes = plt.subplots(1, len(timesteps), figsize=(3 * len(timesteps), 3))

    for ax, time in zip(axes, timesteps):

        t = torch.full((n,), time, dtype = torch.long)
        x_t = q_sample(schedule, x0, t)

        mean, std = x_t.mean(dim=0), x_t.std(dim=0)
        print(f"t={time + 1:4d}  mean={mean.numpy().round(3)}  std={std.numpy().round(3)}")
        ax.scatter(x_t[:, 0], x_t[:, 1], s=1, alpha=0.5)
        ax.set_title(f"t = {time + 1}")
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    
    os.makedirs("outputs", exist_ok=True)
    fig.savefig("outputs/forward.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("saved outputs/forward.png")


if __name__ == "__main__":
    _test_q_sample()
    _test_plot()
    
    
