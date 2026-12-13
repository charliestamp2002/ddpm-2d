from config import CONFIG
import torch

def extract(values: torch.Tensor, t: torch.Tensor, x_shape: tuple): 
        "Selecting index values according to t, and "
        "then reshaping them to (B, 1) as opposed to "
        "just (B,)"
        
        
        assert t.dtype == torch.long, (
                f"Wrong t dtype, got {t.dtype}, need long"
        )
        assert t.numel() > 0, "t cannot be empty"
        assert t.ndim == 1, f"Expected number of dimensions for t to be 1, got {t.ndim}"
        assert t.min() >= 0 and t.max() < values.size(0), "t contains out-of-bounds indices"
        assert x_shape[0] == t.size(0), f"Batch size mismatch: x_shape[0]={x_shape[0]}, t.size(0)={t.size(0)}"

        values_selected = values[t]
        shape = (x_shape[0],) + (1,) * (len(x_shape) - 1)
        values_selected = values_selected.reshape(shape)
        return values_selected

# TESTS

def _test_extract_singledim():
     
     
     values = torch.tensor(
          [1,2,3,4]  
     )
     print(values.size())

     t = torch.tensor(
          [0,2], dtype = torch.long
     )
     print(t.size())


     x_shape = (2,)

     values_selected = extract(values, t, x_shape)
     
     print(values_selected)

def _test_extract_multidim():
     
    values = torch.tensor(
          [1,2,3,4]  
     )
    x_values = torch.empty((3, 3, 4, 4), dtype=torch.float32).uniform_(-1.0, 1.0)
    t = torch.tensor(
         [0,2,1], dtype = torch.long
    )
    x_shape = (3,3,4,4)
    values_selected = extract(values, t, x_values.shape)
    assert values_selected.shape == (3, 1, 1, 1)
    print(values_selected)
    print(values_selected.shape)




class NoiseSchedule:

    def __init__(self, cfg):
        T = cfg["schedule"]["T"]
        beta_start = cfg["schedule"]["beta_start"]
        beta_end  = cfg["schedule"]["beta_end"]
        schedule_type = cfg["schedule"]["type"]

        self.T = T

        self.betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float32)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.alpha_bars_prev = torch.cat(
            (torch.tensor([1.0], dtype=torch.float64), self.alpha_bars[:-1])
        )
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1 - self.alpha_bars)
        self.sqrt_recip_alphas = 1 / torch.sqrt(self.alphas)
        self.eps_coefs = self.betas / self.sqrt_one_minus_alpha_bars
        self.posterior_variance = ((1 - self.alpha_bars_prev) / (1 - self.alpha_bars)) * self.betas


        self._tensor_names = [
            "betas", "alphas", "alpha_bars", "alpha_bars_prev",
            "sqrt_alpha_bars", "sqrt_one_minus_alpha_bars",
            "sqrt_recip_alphas", "eps_coefs", "posterior_variance",
        ]
        for name in self._tensor_names:
             setattr(self, name, getattr(self, name).float())

    def to(self, device): 
        for name in self._tensor_names:
              setattr(self, name, getattr(self, name).to(device))
        return self
    
def _test_schedule_shapes_and_dtypes():
    """Every stored tensor has one float32 entry per timestep."""
    s = NoiseSchedule(CONFIG)
    T = CONFIG["schedule"]["T"]
    for name in s._tensor_names:
        tensor = getattr(s, name)
        assert tensor.shape == (T,), f"{name}: shape {tuple(tensor.shape)}, expected ({T},)"
        assert tensor.dtype == torch.float32, f"{name}: dtype {tensor.dtype}, expected float32"
    print("schedule shapes/dtypes test passed")


def _test_schedule_betas():
    """Betas start and end at the configured values and increase."""
    s = NoiseSchedule(CONFIG)
    assert torch.isclose(s.betas[0], torch.tensor(1e-4)), f"betas[0] = {s.betas[0]}"
    assert torch.isclose(s.betas[-1], torch.tensor(0.02)), f"betas[-1] = {s.betas[-1]}"
    assert (s.betas[1:] > s.betas[:-1]).all(), "betas are not increasing"
    print("schedule betas test passed")


def _test_schedule_alpha_bars():
    """alpha_bars: known values, strictly decreasing, and equal to a loop-computed product."""
    s = NoiseSchedule(CONFIG)
    assert abs(s.alpha_bars[299].item() - 0.39642) < 1e-4, f"alpha_bars[299] = {s.alpha_bars[299]}"
    assert abs(s.alpha_bars[-1].item() - 4.036e-5) < 1e-7, f"alpha_bars[-1] = {s.alpha_bars[-1]}"
    assert (s.alpha_bars[1:] < s.alpha_bars[:-1]).all(), "alpha_bars are not strictly decreasing"

    # independent check: multiply the alphas one at a time
    running, loop_values = 1.0, []
    for a in s.alphas.tolist():
        running *= a
        loop_values.append(running)
    assert torch.allclose(s.alpha_bars, torch.tensor(loop_values), atol=1e-6), "cumprod disagrees with loop"
    print("schedule alpha_bars test passed")


def _test_schedule_alpha_bars_prev():
    """alpha_bars_prev is alpha_bars shifted right by one, with 1.0 in front."""
    s = NoiseSchedule(CONFIG)
    assert s.alpha_bars_prev[0].item() == 1.0, f"alpha_bars_prev[0] = {s.alpha_bars_prev[0]}"
    assert torch.equal(s.alpha_bars_prev[1:], s.alpha_bars[:-1]), "alpha_bars_prev is not a shifted alpha_bars"
    print("schedule alpha_bars_prev test passed")


def _test_schedule_identities():
    """Relationships that must hold at every timestep."""
    s = NoiseSchedule(CONFIG)
    # signal variance + noise variance = 1
    total = s.sqrt_alpha_bars ** 2 + s.sqrt_one_minus_alpha_bars ** 2
    assert torch.allclose(total, torch.ones_like(total), atol=1e-6), "sqrt_alpha_bars^2 + sqrt_one_minus^2 != 1"
    # posterior variance: zero at t=1, never above beta
    assert s.posterior_variance[0].item() == 0.0, f"posterior_variance[0] = {s.posterior_variance[0]}"
    assert (s.posterior_variance <= s.betas).all(), "posterior_variance exceeds betas somewhere"
    # sampling coefficients: one known value each
    assert abs(s.eps_coefs[299].item() - 0.007795) < 1e-6, f"eps_coefs[299] = {s.eps_coefs[299]}"
    assert abs(s.sqrt_recip_alphas[-1].item() - 1.010153) < 1e-5, f"sqrt_recip_alphas[-1] = {s.sqrt_recip_alphas[-1]}"
    print("schedule identities test passed")


def _test_schedule_to_device():
    """to() moves every tensor and returns the schedule itself."""
    s = NoiseSchedule(CONFIG)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    returned = s.to(device)
    assert returned is s, "to() should return self"
    for name in s._tensor_names:
        assert getattr(s, name).device.type == device, f"{name} is on {getattr(s, name).device}"
    print(f"schedule to({device!r}) test passed")

    
    
if __name__ == "__main__":
    _test_extract_singledim()
    _test_extract_multidim()
    _test_schedule_shapes_and_dtypes()
    _test_schedule_betas()
    _test_schedule_alpha_bars()
    _test_schedule_alpha_bars_prev()
    _test_schedule_identities()
    _test_schedule_to_device()
     

        




