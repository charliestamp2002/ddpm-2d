
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import CONFIG


def mk_swiss_roll(n_samples = 1000, noise = 0.1, random_state = None):
    "Generates a 3d swiss roll dataset"
    from sklearn.datasets import make_swiss_roll
    X, t = make_swiss_roll(n_samples=n_samples, noise=noise, random_state=random_state)
    return X, t

def _make_2d_data(x):
    "make data of shape (n,cols)"
    ",where cols > 2, into 2d data by "
    "slicing first and third column (arbitrary) "

    rows, cols = x.shape
    assert cols >= 2
    return x[:,[0,2]]

def fit_standardiser(x):
    "standardises x of shape (rows,cols)"
    "return mean and std of shape in 'out' "
    "array of shape (2, cols)"

    rows, cols = x.shape
    out = []
    for i in range(cols): 
        x_col = x[:, i]
        mu = np.mean(x_col) 
        sigma = np.std(x_col)
        out.append([mu,sigma])

    out = np.array(out)

    return out

def standardise(x: np.ndarray, stats: np.ndarray):
    "Computes (x-mean)/std"

    means = stats[:,0].reshape(1, -1) #one row, however many columns are needed (what -1 is for)
    stds = stats[:,1].reshape(1, -1)

    x_standardised = (x - means) / stds
    
    return x_standardised

def unstandardise(x: np.ndarray, stats: np.ndarray): 
    """Reverses standardisation: x * std + mean"""
    means = stats[:,0].reshape(1, -1) #one row, however many columns are needed (what -1 is for)
    stds = stats[:,1].reshape(1, -1)

    x_unstandardised = x * stds + means

    return x_unstandardised

def build_datasets(cfg):
    if cfg["data"]["dataset"] == "swiss_roll":
        train_data, train_t =  mk_swiss_roll(
                    n_samples = cfg["data"]["n_train"],
                    noise = cfg["data"]["data_noise"],
                    random_state = cfg["data"]["train_seed"]
                    )
       
        test_data, test_t = mk_swiss_roll(
                    n_samples = cfg["data"]["n_test"],
                    noise = cfg["data"]["data_noise"],
                    random_state = cfg["data"]["test_seed"]
                    )

        train_data = _make_2d_data(train_data)
        test_data =  _make_2d_data(test_data)

        train_stats = fit_standardiser(train_data)

        train_data = standardise(train_data, train_stats)
        test_data = standardise(test_data, train_stats)

        train_data = torch.tensor(train_data, dtype = torch.float32)
        test_data = torch.tensor(test_data, dtype = torch.float32)

        build_dict = {
                "train": train_data, 
                "test": test_data,
                "train_stats": train_stats,
                "train_t": train_t,
                "test_t": test_t,
                      }
        
        return build_dict
    
    else: 
        raise ValueError("Unknown Dataset")
    
def make_loader(tensor: torch.Tensor, batch_size: int):
    dataloader = DataLoader(tensor, 
                        batch_size=batch_size, 
                        shuffle=True,
                        drop_last=True)
    return dataloader
    
def infinite_batches(dataloader: DataLoader): 
    """Yields batches indefinitely, reshuffling each time the DataLoader finishes an epoch."""
    while True:
        for batch in dataloader:
            yield batch


# TESTS


def _test_mk_swiss_roll(n_samples, noise, random_state):

    X, t = mk_swiss_roll(n_samples, noise, random_state)
    print("X shape:", X.shape)
    print("t shape:", t.shape)
    print("Sample of X:", X[:5])
    print("Sample of t:", t[:5])
    X_2d = X[:, [0,2]]

    # plot
    plt.figure(figsize=(8, 6))
    plt.scatter(X_2d[:,0], X_2d[:,1], c=t, cmap="viridis", s=10)

    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 3")
    plt.title("2D Swiss Roll Dataset")
    plt.colorbar(label="t value")
    plt.show()

def _test_fit_standardiser():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30],
        [4, 40]
    ])

    result = fit_standardiser(X)

    expected = np.array([
        [2.5, np.std([1, 2, 3, 4])],
        [25, np.std([10, 20, 30, 40])]
    ])

    print("Actual output:\n", result)
    print("Expected output:\n", expected)

    assert np.allclose(result, expected), "Fit Standardiser test failed!"
    print("Fit Standardiser test passed")

def _test_standardise():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30],
        [4, 40]
    ])

    stats = fit_standardiser(X)
    X_standardised = standardise(X, stats)
    

    expected = np.array([
        [-1.34164079, -1.34164079],
        [-0.44721360, -0.44721360],
        [ 0.44721360,  0.44721360],
        [ 1.34164079,  1.34164079]
    ])

    assert np.allclose(X_standardised, expected)
    print("Standardise test passed")

def _test_unstandardise():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30],
        [4, 40]
    ])

    stats = fit_standardiser(X)
    X_standardised = standardise(X, stats)

    X_reconstructed = unstandardise(X_standardised, stats)

    assert np.allclose(X_reconstructed, X)
    print("Unstandardise test passed")

def _check_pipeline(cfg):
    """Sanity checks for the full data pipeline. Raises AssertionError on failure."""
    d = cfg["data"]
    n_train, n_test, bs = d["n_train"], d["n_test"], d["train_batch_size"]

    data = build_datasets(cfg)
    train, test = data["train"], data["test"]

    # 1. Training tensor: exact shape/dtype, standardised to mean 0, std 1
    assert train.shape == (n_train, 2), f"train shape {tuple(train.shape)}"
    assert train.dtype == torch.float32, f"train dtype {train.dtype}"
    train_mean = train.double().mean(dim=0)
    train_std = train.double().std(dim=0, correction=0)  # population std, matches np.std
    assert torch.allclose(train_mean, torch.zeros(2, dtype=torch.float64), atol=1e-5), f"train mean {train_mean}"
    assert torch.allclose(train_std, torch.ones(2, dtype=torch.float64), atol=1e-5), f"train std {train_std}"
    print(f"[1] train OK   shape={tuple(train.shape)}  mean={train_mean.numpy().round(6)}  std={train_std.numpy().round(6)}")

    # 2. Held-out tensor: close to 0/1 but NOT exact (proves it used the training stats)
    assert test.shape == (n_test, 2), f"test shape {tuple(test.shape)}"
    assert test.dtype == torch.float32, f"test dtype {test.dtype}"
    test_mean = test.double().mean(dim=0)
    test_std = test.double().std(dim=0, correction=0)
    assert torch.all(test_mean.abs() < 0.05), f"test mean too far from 0: {test_mean}"
    assert torch.all((test_std - 1).abs() < 0.05), f"test std too far from 1: {test_std}"
    exact = torch.allclose(test_mean, torch.zeros(2, dtype=torch.float64), atol=1e-5) and \
            torch.allclose(test_std, torch.ones(2, dtype=torch.float64), atol=1e-5)
    assert not exact, "test set is exactly standardised: it was probably fitted on its own stats"
    print(f"[2] test OK    shape={tuple(test.shape)}  mean={test_mean.numpy().round(4)}  std={test_std.numpy().round(4)}")

    # 3. Loader: n_train // bs full batches, all the same shape (drop_last works)
    loader = make_loader(train, bs)
    expected_batches = n_train // bs
    assert len(loader) == expected_batches, f"{len(loader)} batches, expected {expected_batches}"
    n_seen = 0
    for batch in loader:
        assert batch.shape == (bs, 2), f"batch shape {tuple(batch.shape)}"
        n_seen += 1
    assert n_seen == expected_batches
    print(f"[3] loader OK  {n_seen} batches of shape ({bs}, 2); {n_train - n_seen * bs} points dropped per epoch")

    # 4. infinite_batches: runs past the end of an epoch and reshuffles
    stream = infinite_batches(loader)
    batches = [next(stream) for _ in range(50)]
    assert all(b.shape == (bs, 2) for b in batches)
    first_epoch2 = expected_batches  # 0-based index of the first batch of epoch 2
    assert not torch.equal(batches[0], batches[first_epoch2]), "epoch 2 starts with the same batch: no reshuffle"
    print(f"[4] infinite OK 50 batches pulled; batch 1 != batch {first_epoch2 + 1} (reshuffled)")

    # 5. Reproducibility: same config -> identical data
    data2 = build_datasets(cfg)
    assert torch.equal(train, data2["train"]) and torch.equal(test, data2["test"]), "build_datasets is not deterministic"
    print("[5] reproducible OK")

    # 6. Plot standardised training data coloured by roll position
    os.makedirs("outputs", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(train[:, 0], train[:, 1], c=data["train_t"], cmap="viridis", s=3)
    ax.set_aspect("equal")
    ax.set_xlabel("x1 (standardised)")
    ax.set_ylabel("x2 (standardised)")
    ax.set_title(f"Swiss roll training set (n={n_train})")
    fig.colorbar(sc, ax=ax, label="position along roll (t)")
    fig.savefig("outputs/data.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[6] saved outputs/data.png")

    print("All data checks passed.")


if __name__ == "__main__":

    n_samples = 1000
    rand_state = 42
    test_noise = 0.1

    TEST = False
    SEPARATE_FUNCS = False
    BUILD_FUNC = True

    if TEST:
         _test_mk_swiss_roll(n_samples, test_noise, rand_state)
         _test_fit_standardiser()
         _test_standardise()
         _test_unstandardise()
    else: 
        pass


    if SEPARATE_FUNCS: 
        X, t = mk_swiss_roll(n_samples = n_samples,
                            noise = test_noise,
                            random_state = rand_state)
        
        X_2d = _make_2d_data(X)
        stats = fit_standardiser(X_2d)
        X_2d_standardised = standardise(X_2d, stats)
        X_2d_reconstructed = unstandardise(X_2d_standardised, stats)

    if BUILD_FUNC: 
        dataset_dict = build_datasets(CONFIG)
        train_data = dataset_dict["train"]
        train_loader = make_loader(train_data, CONFIG["data"]["train_batch_size"])
        _check_pipeline(CONFIG)






    



    
