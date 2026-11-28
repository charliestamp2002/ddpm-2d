import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import CONFIG


def mk_swiss_roll(n_samples = 1000, noise = 0.1, random_state = None):
    "Generates a 2d swiss roll dataset"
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
        theta = np.std(x_col)
        out.append([mu,theta])

    out = np.array(out)
    print(out.shape)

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
        
        return train_data, test_data
    
def make_loader(tensor, batch_size):
    dataloader = DataLoader(tensor, 
                        batch_size=batch_size, 
                        shuffle=True)
    return dataloader
    

    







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
    X_standardised = standardise(X)

    X_reconstructed = unstandardise(X_standardised, stats)

    assert np.allclose(X_reconstructed, X)
    print("Unstandardise test passed")







    

    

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
        X_2d_standardised = standardise(X_2d)
        X_2d_reconstructed = unstandardise(X_2d_standardised, stats)

    if BUILD_FUNC: 
        train_data, test_data = build_datasets(CONFIG)
        train_loader = make_loader(train_data, CONFIG["data"]["train_batch_size"])
        for i in train_loader:
            print(i)






    



    
