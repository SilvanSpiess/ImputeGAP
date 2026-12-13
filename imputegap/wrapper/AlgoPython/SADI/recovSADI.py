import os
import yaml
import torch
import numpy as np
from tqdm import tqdm

from imputegap.wrapper.AlgoPython.SADI.config.base import config_dict_sadi
from imputegap.wrapper.AlgoPython.SADI.sadi_wrapper import SADI_Custom
from imputegap.wrapper.AlgoPython.SADI.utils import train, evaluate_imputation
from imputegap.wrapper.AlgoPython.SADI.exe_agaid import exe_agaid_dataset
from imputegap.wrapper.AlgoPython.SADI.dataset_agaid import get_dataloader

import imputegap.tools.utils as utils_imp

def handle_parser(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='SADI')
    parser.add_argument("--config", type=str, default="base.yaml")
    parser.add_argument('--device', default='', help='Device for Execution')
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--testmissingratio", type=float, default=0.1)
    parser.add_argument("--nsample", type=int, default=50)
    args, _unknown = parser.parse_known_args(argv)
    return args

def recovSADI(ts_m, seq_len=-1, batch_size=-1, epochs=-1, num_workers=0, nsamples=100, sliding_windows=1, target_strategy="mix", shuffle=True, normalize=True, tr_ratio=0.7, seed=42, verbose=False, deep_verbose=False, replicat=False):
    '''
    Here comes the big logic with dataloader, train and eval
    '''

    # Replicate performance from the SADI Repo. 
    # Only writes evaluation metrics and does not provide imputed data
    # In the exe file provided by the repository
    if replicat:
        exe_agaid_dataset()
        return ts_m

    # Turns shape (X,) to (X,1)
    ts_m = np.asarray(ts_m)
    if ts_m.ndim == 1:
        ts_m = ts_m.reshape(-1, 1)

    data_m = np.copy(ts_m)
    recov = np.copy(ts_m)
    m_mask = np.isnan(ts_m)

    multivariate, seq_len, batch_size, sliding_windows, error = utils_imp.compute_variables_saitslike(incomp_data=ts_m, seq_len=seq_len, batch_size=batch_size, sliding_windows=sliding_windows, tr_ratio=tr_ratio, verbose=verbose)

    if error:
        return ts_m
    
    args = handle_parser()
    args.seq_len = seq_len
    args.features = ts_m.shape[1]
    args.num_workers = num_workers
    args.nsamples = nsamples
    
    # Device selection supporting CUDA, Apple MPS, and CPU
    args.device = torch.device(
        'cuda' if torch.cuda.is_available() 
        else 'mps' if torch.backends.mps.is_available() 
        else 'cpu'
    )

    if verbose:
        print(f"(IMPUTATION) SADI\n\tMatrix: {ts_m.shape[0]}, {ts_m.shape[1]}\n\tseq_len: {args.seq_len}\n\tbatch_size: {batch_size}\n\tepochs: {epochs}\n\tdevice: {args.device}\n")

    # Asset folder for saving checkpoints
    here = os.path.dirname(os.path.abspath(__file__))
    foldername = os.path.join(here, "imputegap_assets/models/sadi/")
    os.makedirs(foldername, exist_ok=True)
    filename = "model_sadi.pth"

    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "config/" + args.config)
    with open(path, "r") as f:
        config = yaml.safe_load(f)


    if epochs != -1:
        config["model"]["epochs"] = epochs
    config["model"]["n_feature"] = args.features
    config["model"]["d_time"] = args.seq_len


    from imputegap.wrapper.AlgoPython.SADI.dataset_custom import get_dataloader  # Import your custom dataloader module
    train_loader, valid_loader, test_loader, imputegap_loader, mean, std = get_dataloader(
        datatype='custom', device=args.device, batch_size=batch_size, seq_len=seq_len, 
        ts_m=data_m, tr_ratio=tr_ratio, missing_ratio=0.1, sliding_windows=sliding_windows, 
        shuffle=shuffle, normalize=normalize, seed=seed, features=args.features, verbose=verbose
    )

    model = SADI_Custom(config=config, device=args.device, target_dim=args.features).to(args.device)
    
    train(
        model=model,
        config=config["train"],
        train_loader=train_loader, 
        valid_loader=valid_loader,
        valid_epoch_interval=10, 
        foldername=foldername,
        filename=filename,
        data_type="custom",
        verbose=verbose,
        deep_verbose=deep_verbose
    )

    print("Training done, starting evaluation")

    # test_loader
    _, test_metrics = evaluate_imputation(model=model, test_loader=test_loader, nsample=args.nsamples, mean=mean, std=std, normalize=True, n_timestamps=ts_m.shape, sliding_windows=sliding_windows, multivariate=multivariate, verbose=verbose, deep_verbose=deep_verbose)
    if verbose: print(test_metrics)
    # imputegap_loader
    recov, _ = evaluate_imputation(model=model, test_loader=imputegap_loader, nsample=args.nsamples, mean=mean, std=std, normalize=True, n_timestamps=ts_m.shape, sliding_windows=sliding_windows, multivariate=multivariate, verbose=verbose, deep_verbose=deep_verbose)
    
    if isinstance(recov, torch.Tensor):
        recov = recov.detach().cpu().numpy()
    recov = np.asarray(recov)

    recov = np.where(m_mask, recov, ts_m)

    return recov

    '''
    model.eval()
    imputed_matrix = np.copy(data_m)

    sum_matrix = np.zeros_like(data_m, dtype=float)
    count_matrix = np.zeros_like(data_m, dtype=float)

    print(f"Starting no grad loop, Total batches in imputegap_loader: {len(imputegap_loader)}")

    with torch.no_grad():
        for batch_idx, batch in enumerate(imputegap_loader):
            #print(f"Processing batch ({batch_idx+1} / {len(imputegap_loader)}") # +1 for intuitive counting (starting at batch 1)
            print(f"\rProcessing batch ({batch_idx+1} / {len(imputegap_loader)}", end="", flush=True)
            # Move batch to device
            batch_dev = {
                "observed_data": batch["observed_data"].to(args.device),
                "observed_mask": batch["observed_mask"].to(args.device),
                "gt_mask": batch["gt_mask"].to(args.device)
            }
            
            # SADI evaluate returns: samples, observed_data, target_mask, observed_mask
            samples, _, _, _ = model.evaluate(batch_dev, n_samples=nsamples)
            
            # samples shape: (B, nsample, K, L) -> take mean across samples -> (B, K, L)
            mean_samples = samples.mean(dim=1) 
            # Permute to (B, L, K)
            mean_samples = mean_samples.permute(0, 2, 1).cpu().numpy()
            
            # Reconstruct back into the full timeline using window indices
            indices = batch["index"].numpy() if "index" in batch else range(len(mean_samples))
            for i, start_idx in enumerate(indices):
                end_idx = start_idx + seq_len
                sum_matrix[start_idx:end_idx, :] += mean_samples[i]
                count_matrix[start_idx:end_idx, :] += 1.0

    # Avoid division by zero for unvisited indices
    count_matrix[count_matrix == 0] = 1.0
    reconstructed_full = sum_matrix / count_matrix

    # Fill missing points in the original data matrix
    recov[m_mask] = reconstructed_full[m_mask]
    
    return recov
    '''
