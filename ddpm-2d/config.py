CONFIG = {
    "data": {
      "dataset": "swiss_roll",
      "n_train": 10000,
      "n_test": 2000,
      "data_noise": 0.1,
      "train_seed": 0,
      "test_seed": 1,
      "train_batch_size": 512
    },

    "schedule": {
        "T": 1000,
        "beta_start":1e-4,
        "beta_end": 0.02,
        "schedule": "linear"
    }




    

}