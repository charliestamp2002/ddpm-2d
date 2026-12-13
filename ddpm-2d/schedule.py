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

    
    
if __name__ == "__main__":
    _test_extract_singledim()
    _test_extract_multidim()
    
     

        




