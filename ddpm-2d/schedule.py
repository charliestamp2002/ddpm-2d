from config import CONFIG
import torch

class NoiseSchedule:

    def __init__(self, cfg):
        T = cfg["schedule"]["T"]
        beta_start = cfg["schedule"]["beta_start"]
        beta_end  = cfg["schedule"]["beta_end"]

        self.betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.alpha_bars_prev = torch.cat(torch.tensor([1.0]), self.alpha_bars)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)

        




