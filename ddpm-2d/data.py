import matplotlib.pyplot as plt
import numpy as np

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
    "return mean and std of shape in out "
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

def standardise(x: np.ndarray):
    "Computes (x-mean)/std"
    stats = fit_standardiser(x)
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

    X_standardised = standardise(X)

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

    TEST = True

    if TEST:
         _test_mk_swiss_roll(n_samples, test_noise, rand_state)
         _test_fit_standardiser()
         _test_standardise()
         _test_unstandardise()
    else: 
        pass



    X, t = mk_swiss_roll(n_samples = n_samples,
                        noise = test_noise,
                        random_state = rand_state)
    
    X_2d = _make_2d_data(X)
    stats = fit_standardiser(X_2d)
    X_2d_standardised = standardise(X_2d)
    X_2d_reconstructed = unstandardise(X_2d_standardised, stats)

    



    
