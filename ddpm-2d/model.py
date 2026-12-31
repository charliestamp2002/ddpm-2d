
import torch
import math

def sinusoidal_time_embedding(t: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    """Turn a batch of timesteps of shape (B,) into sinusoidal features of shape (B, embedding_dim).

    The first half of each row holds sin(t * frequency), the second half cos(t * frequency),
    with frequencies running from 1 down to about 1/10000.
    """
    assert embedding_dim % 2 == 0, "embedding_dim must be even"
    half = embedding_dim // 2

    frequencies = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )                                                   # (half,)

    angles = t.float().unsqueeze(-1) * frequencies      # (B, 1) * (half,) -> (B, half)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)   # (B, embedding_dim)




if __name__ == "__main__":

    t = torch.tensor(
        [1,100,300,450]
    )


    sinusoidal_time_embedding(t, embedding_dim = 64)

