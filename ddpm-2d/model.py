
import torch
import math

def SinuisodalTimeEmbedding(t: torch.Tensor, embedding_dim: int):
    "Takes timestep vector of shape (B,)"
    "and turns t into a vector of sins and cosines"
    "of shape (B, 64)"

    assert embedding_dim % 2 == 0, "embedding dim must be divisible by 2"
    half = embedding_dim // 2

    frequencies = torch.exp( (-math.log(10000) *
        torch.arange(start = 0, end = half)) // half
        )
    frequencies = frequencies.to(t.device)
    
    print(frequencies)
    print(frequencies.shape)


if __name__ == "__main__":

    t = torch.tensor(
        [1,100,300,450]
    )

    SinuisodalTimeEmbedding(t, embedding_dim = 64)

