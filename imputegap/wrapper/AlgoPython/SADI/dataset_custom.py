from torch.utils.data import DataLoader, Dataset
import numpy as np
import imputegap.tools.utils as utils_imp

class DatasetCustom(Dataset):
    def __init__(self, datatype, mode="train", seq_len=16, tr_ratio=0.7, ts_m=None, use_index_list=None, missing_ratio=0.1, sliding_windows=1, seed=1, features=1, normalize=True, mean=None, std=None, verbose=True):

        self.seq_len = seq_len
        self.missing_ratio = missing_ratio

        # Handle missing from the dataset by applying a secondary mask
        # Using default value 0 or value -999 did not seem to make a difference for the nan_to_num function
        self.observed_values = np.array(ts_m, dtype=np.float32)
        self.observed_masks = ~np.isnan(self.observed_values)
        self.observed_values = np.nan_to_num(self.observed_values)
            
        # Generate artificial ground truth masks
        rng = np.random.default_rng(seed)
        flat_mask = self.observed_masks.copy().flatten()
        obs_indices = np.where(flat_mask)[0]
        miss_indices = rng.choice(obs_indices, int(len(obs_indices) * self.missing_ratio), replace=False)
        flat_mask[miss_indices] = False
        self.gt_masks = flat_mask.reshape(self.observed_masks.shape)
        self.eval_masks = self.observed_masks & (~self.gt_masks)

        # Truncate into sliding windows (Shape: Num_Windows, seq_len, num_features)
        self.observed_values = utils_imp.window_truncation(self.observed_values, seq_len=self.seq_len, stride=sliding_windows, info=mode+" |", verbose=verbose)
        self.observed_masks = utils_imp.window_truncation(self.observed_masks, seq_len=self.seq_len, stride=sliding_windows, info=mode+" |", verbose=verbose)
        self.gt_masks = utils_imp.window_truncation(self.gt_masks, seq_len=self.seq_len, stride=sliding_windows, info=mode+" |", verbose=verbose)
        self.eval_masks = utils_imp.window_truncation(self.eval_masks, seq_len=self.seq_len, stride=sliding_windows, info=mode+" |", verbose=verbose)
        if verbose:
            print("\n")

        if normalize:
            tmp_values = self.observed_values.reshape(-1, features)
            tmp_masks = self.observed_masks.reshape(-1, features)
            if mean is None or std is None:
                mean = np.zeros(features, dtype=np.float32)
                std = np.ones(features, dtype=np.float32)
                for k in range(features):
                    c_data = tmp_values[:, k][tmp_masks[:, k] == 1]
                    if len(c_data) > 0:
                        mean[k] = c_data.mean()
                        s_val = c_data.std()
                        std[k] = s_val if s_val > 0 else 1.0
            self.mean = mean
            self.std = std
            self.observed_values = ((self.observed_values - self.mean) / self.std) * self.observed_masks


        ts_r, val_r = utils_imp.sets_splitter_based_on_training(tr_ratio, verbose=False)
        total_length = len(self.observed_values) # This is now total number of windows!

        self.test_length = round(total_length * ts_r)
        self.valid_length = round(total_length * val_r)

        # 4. Set split index lists based on windows
        if mode == 'train': 
            start = 0
            end = total_length - self.valid_length - self.test_length
            self.use_index_list = np.arange(start, max(start, end))
        elif mode == 'valid': 
            start = total_length - self.valid_length - self.test_length
            end = total_length - self.test_length
            self.use_index_list = np.arange(start, max(start, end))
        elif mode == 'test': 
            start = total_length - self.test_length
            end = total_length
            self.use_index_list = np.arange(start, max(start, end))
        else:
            self.use_index_list = np.arange(total_length)

    def __getitem__(self, index):
        # `idx` is the position in use_index_list; `window_idx` is the actual window index
        window_idx = self.use_index_list[index]

        s = {
            "observed_data": self.observed_values[window_idx],
            "observed_mask": self.observed_masks[window_idx],
            "gt_mask": self.gt_masks[window_idx],
            'timepoints': np.arange(self.seq_len) * 1.0,
            'feature_id': np.arange(self.observed_values.shape[2]) * 1.0,
            "index": window_idx,
        }

        return s

    def __len__(self):
        return len(self.use_index_list)


def get_dataloader(datatype=None, device=None, batch_size=8, seq_len=36, ts_m=None, tr_ratio=0.7, missing_ratio=0.1, shuffle=True, normalize=True, sliding_windows=1, features=None, num_workers=0, seed=1, verbose=True):
    
    dataset = DatasetCustom(datatype, mode='train', seq_len=seq_len, ts_m=ts_m, tr_ratio=tr_ratio, missing_ratio=missing_ratio, sliding_windows=sliding_windows, seed=seed, features=features, normalize=normalize, verbose=verbose)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    mean = getattr(dataset, "mean", None)
    std = getattr(dataset, "std", None)

    imputegap_dataset = DatasetCustom(datatype, mode='imputegap', seq_len=seq_len, ts_m=ts_m, tr_ratio=1, missing_ratio=missing_ratio, sliding_windows=sliding_windows, seed=seed, features=features, normalize=normalize, mean=mean, std=std, verbose=verbose)
    imputegap_loader = DataLoader(imputegap_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    valid_dataset = DatasetCustom(datatype, mode='valid', seq_len=seq_len, ts_m=ts_m, tr_ratio=tr_ratio, missing_ratio=missing_ratio, sliding_windows=sliding_windows, seed=seed, features=features, normalize=normalize, mean=mean, std=std, verbose=verbose)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    test_dataset = DatasetCustom(datatype, mode='test', seq_len=seq_len, ts_m=ts_m, tr_ratio=tr_ratio, missing_ratio=missing_ratio, sliding_windows=sliding_windows, seed=seed, features=features, normalize=normalize, mean=mean, std=std, verbose=verbose)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, valid_loader, test_loader, imputegap_loader, mean, std