import os
import sys
import math
import torch
import json
import numpy as np
from tqdm import tqdm
from torch.optim import Adam
from json import JSONEncoder
import matplotlib.pyplot as plt
import imputegap.tools.utils as utils_imp
from imputegap.wrapper.AlgoPython.SADI.dataset_agaid import get_testloader_agaid

device = torch.device(
    'cuda' if torch.cuda.is_available() 
    else 'mps' if torch.backends.mps.is_available() 
    else 'cpu'
)

np.set_printoptions(threshold=sys.maxsize)
torch.set_printoptions(threshold=torch.inf)


def get_num_params(model):
    """
    Calculate the total number of trainable parameters in a given PyTorch model.

    Args:
        model (torch.nn.Module): The PyTorch model for which to calculate the number of parameters.

    Returns:
        int: The total number of trainable parameters in the model.
    
    Example:
        model = MyModel()
        total_params = get_num_params(model)
        print(f"Total trainable parameters: {total_params}")
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train(model, config, train_loader, valid_loader=None, valid_epoch_interval=5, foldername="", filename="", is_saits=False, data_type="", pbm_start=-1, verbose=False, deep_verbose=False):
    """
    Train a PyTorch model using a specified training configuration and dataset.

    Args:
        model (torch.nn.Module): The PyTorch model to be trained.
        config (dict): Configuration dictionary containing training parameters such as the number of epochs and learning rate.
        train_loader (DataLoader): DataLoader for the training dataset.
        valid_loader (DataLoader, optional): DataLoader for the validation dataset. Defaults to None.
        valid_epoch_interval (int, optional): Interval (in epochs) at which the model is validated. Defaults to 5.
        foldername (str, optional): Directory where model checkpoints and plots will be saved. Defaults to "".
        filename (str, optional): Name of the file to save the trained model. Defaults to "".
        is_saits (bool, optional): Flag to indicate if the model is a SAITS variant, influencing the learning rate scheduler. Defaults to False.
        data_type (str, optional): Type of dataset used, which may influence specific training behaviors. Defaults to "".
        pbm_start (float, optional): The proportion of epochs after which partial blackout mode (PBM) is activated. If -1, PBM is not used. Defaults to -1.

    Returns:
        None

    Description:
    The `train` function trains a PyTorch model using a specified training configuration and dataset. It supports different learning rate scheduling strategies based on the model type and dataset. The training process includes logging of training and validation losses, saving model checkpoints, and generating loss plots.

    - The function initializes an optimizer (`Adam`) and a learning rate scheduler (`MultiStepLR`), with the schedule depending on the dataset and model type.
    - It iterates through the specified number of epochs, computing and backpropagating the loss for each batch in the training dataset.
    - If partial blackout mode (PBM) is activated (controlled by `pbm_start`), the model is trained with this mode after the specified proportion of epochs.
    - The model is periodically validated based on the `valid_epoch_interval` parameter, and the best model is saved to the specified directory.
    - After training is complete, the function generates a plot of the training loss over epochs and saves it to the specified directory.

    The function is highly customizable, allowing for various training strategies, including random missing scenarios and partial blackout training, making it suitable for different types of time-series imputation tasks.
    """
    optimizer = Adam(model.parameters(), lr=config["lr"], weight_decay=1e-6)
    if foldername != "":
        output_path = foldername + f"/{filename if len(filename) != 0 else 'model_sadi.pth'}"

    p1 = int(0.75 * config["epochs"])
    p2 = int(0.9 * config["epochs"])
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[p1, p2], gamma=0.1
    )
    losses_y = []
    epoch_pbm_starts = int(config['epochs'] * pbm_start)
    model.train()
    for epoch_no in range(config["epochs"]):
        avg_loss = 0
        with tqdm(train_loader, mininterval=5.0, maxinterval=50.0) as it:
            for batch_no, train_batch in enumerate(it, start=1):
                optimizer.zero_grad()
                if pbm_start != -1 and epoch_no > epoch_pbm_starts:
                    loss = model(train_batch, pbm=True)
                else:
                    loss = model(train_batch)
                loss.backward()
                avg_loss += loss.item()
                optimizer.step()
                # lr_scheduler.step()
                if deep_verbose:
                    it.set_postfix(
                        ordered_dict={
                            "avg_epoch_loss": avg_loss / batch_no,
                            "epoch": epoch_no,
                        },
                        refresh=False,
                    )
            losses_y.append(avg_loss / batch_no)
            lr_scheduler.step()
            
        if valid_loader is not None and (epoch_no + 1) % valid_epoch_interval == 0:
            model.eval()
            avg_loss_valid = 0
            with torch.no_grad():
                with tqdm(valid_loader, mininterval=5.0, maxinterval=50.0) as it:
                    for batch_no, valid_batch in enumerate(it, start=1):
                        loss = model(valid_batch, is_train=0)
                        avg_loss_valid += loss.item()
                        if deep_verbose:
                            it.set_postfix(
                                ordered_dict={
                                    "valid_avg_epoch_loss": avg_loss_valid / batch_no,
                                    "epoch": epoch_no,
                                },
                                refresh=False,
                            )
            if filename != "":
                torch.save(model.state_dict(), output_path)
            model.train()
            if verbose:
                print("Avg loss ", avg_loss_valid / batch_no, " at epoch ", epoch_no+1) # +1 just os epoch counting doesn't start at 0

    if filename != "":
        torch.save(model.state_dict(), output_path)
    x = np.arange(len(losses_y))
    folder = f"{foldername}/plots"
    if not os.path.isdir(folder):
        os.makedirs(folder)
    plt.figure(figsize=(16,9))
    plt.plot(x,losses_y, label='Training Loss')
    plt.title(f"Training Losses for {data_type}")
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(f"{folder}/{data_type}_{'pbm' if pbm_start != -1 else 'random'}.png", dpi=300)
    plt.tight_layout()
    plt.close()


def quantile_loss(target, forecast, q: float, eval_points) -> float:
    """
    Calculate the quantile loss for a given quantile `q`.

    The quantile loss is used to evaluate the accuracy of probabilistic forecasts, particularly in the context of the CRPS calculation.
    It computes the weighted absolute difference between the forecasted values and the actual target values, adjusted for the specified quantile.

    Args:
        target (torch.Tensor): The ground truth values.
        forecast (torch.Tensor): The predicted forecast values.
        q (float): The quantile to be used in the loss calculation (e.g., 0.05, 0.5).
        eval_points (torch.Tensor): A mask or indicator tensor specifying the points in the target to be evaluated.

    Returns:
        float: The computed quantile loss.
    """
    return 2 * torch.sum(
        torch.abs((forecast - target) * eval_points * ((target <= forecast) * 1.0 - q))
    )


def calc_denominator(target, eval_points):
    """
    Calculate the denominator for the CRPS calculation.

    This denominator is the sum of the absolute values of the target, masked by `eval_points`.
    It serves as a normalization factor in the CRPS calculation to ensure the score is properly scaled.

    Args:
        target (torch.Tensor): The ground truth values.
        eval_points (torch.Tensor): A mask or indicator tensor specifying the points in the target to be evaluated.

    Returns:
        torch.Tensor: The calculated denominator for the CRPS.
    """
    return torch.sum(torch.abs(target * eval_points))


def calc_quantile_CRPS(target, forecast, eval_points, mean_scaler, scaler):
    """
    Calculate the Continuous Ranked Probability Score (CRPS) using quantile losses.

    The CRPS is a measure of the accuracy of probabilistic forecasts. This function calculates the CRPS by averaging
    quantile losses across a range of quantiles (0.05 to 0.95). The target and forecast values are first rescaled
    using the provided mean and standard scalers.

    Args:
        target (torch.Tensor): The ground truth values.
        forecast (torch.Tensor): The predicted forecast values.
        eval_points (torch.Tensor): A mask or indicator tensor specifying the points in the target to be evaluated.
        mean_scaler (torch.Tensor): The mean scaler used to rescale the data.
        scaler (torch.Tensor): The standard scaler used to rescale the data.

    Returns:
        float: The calculated CRPS score.
    """
    target = target * scaler + mean_scaler
    forecast = forecast * scaler + mean_scaler

    quantiles = np.arange(0.05, 1.0, 0.05)
    denom = calc_denominator(target, eval_points)
    CRPS = 0
    for i in range(len(quantiles)):
        q_pred = []
        for j in range(len(forecast)):
            q_pred.append(torch.quantile(forecast[j : j + 1], quantiles[i], dim=1))
        q_pred = torch.cat(q_pred, 0)
        q_loss = quantile_loss(target, q_pred, quantiles[i], eval_points)
        CRPS += q_loss / denom
    return CRPS.item() / len(quantiles)

    
def evaluate_imputation_agaid(model, mse_folder, dataset_name='', batch_size=16, trials=1, length=-1, random_trial=False, forecasting=False, missing_ratio=0.01, test_indices=None, data=False, noise=False, filename=None, n_steps=366, pattern=None, mean=None, std=None, partial_bm_config=None, unnormalize=False, verbose=False, deep_verbose=False):  
    """
    Evaluate the performance of various imputation models across different datasets and scenarios.

    Args:
        models (dict): A dictionary containing the models to evaluate, with keys as model names (e.g., 'CSDI', 'SADI') and values as the respective model objects.
        mse_folder (str): Path to the directory where the evaluation results (MSE, MAE, CRPS) will be saved.
        dataset_name (str, optional): The name of the dataset to use for evaluation. Determines the data loader and configuration. Defaults to ''.
        batch_size (int, optional): Batch size for evaluation. Defaults to 16.
        trials (int, optional): Number of trials to run for evaluation. Each trial may use different random seeds or data lengths. Defaults to 3.
        length (int or tuple, optional): Length of the sequence to be used in evaluation. Can be a single integer or a tuple specifying a range. Defaults to -1.
        random_trial (bool, optional): If True, evaluates on random missing scenario. Defaults to False.
        forecasting (bool, optional): If True, evaluates models in a forecasting scenario instead of imputation. Defaults to False.
        missing_ratio (float, optional): The ratio of missing data in the dataset. Defaults to 0.01.
        test_indices (list, optional): Specific indices to evaluate within the dataset. Defaults to None.
        data (bool, optional): If True, saves the imputed data for further analysis. Defaults to False.
        noise (bool, optional): If True, introduces noise into the dataset for evaluation. Defaults to False.
        filename (str, optional): Filename for loading specific datasets or saving results. Defaults to None.
        n_steps (int, optional): Number of steps in the time series, e.g., days in a year for daily data. Defaults to 366.
        pattern (dict, optional): Specifies the pattern of missing data, if applicable. Defaults to None.
        mean (float or ndarray, optional): Mean value(s) for data normalization, if applicable. Defaults to None.
        std (float or ndarray, optional): Standard deviation value(s) for data normalization, if applicable. Defaults to None.
        partial_bm_config (dict, optional): Configuration for partial blackout mode (PBM), defining features or intervals for PBM. Defaults to None.
        unnormalize (bool, optional): If True, unnormalizes the data back to its original scale after imputation. Defaults to False.

    Returns:
        None

    Description:
    The `evaluate_imputation_all` function evaluates the performance of various time-series imputation models (e.g., CSDI, SADI, SAITS, KNN, MICE, BRITS) across different datasets and scenarios, including forecasting and imputation under partial blackout conditions. The function supports multiple trials to account for variability and randomness in data handling.

    The evaluation metrics include Mean Squared Error (MSE), Mean Absolute Error (MAE), and Continuous Ranked Probability Score (CRPS). The function calculates these metrics over the specified trials and saves the results to the provided directory (`mse_folder`). Additionally, it supports saving the imputed data for further analysis.

    The function is highly configurable, allowing for different datasets, data lengths, randomization, and even noisy data to be tested. It ensures that the models are evaluated fairly by unnormalizing the data when required and applying various data patterns (e.g., missing data scenarios).

    Finally, the results of the evaluations are saved in JSON format for each trial, making it easy to analyze and compare model performance.
    """
    nsample = 50
    model.eval()

    results_trials_mse = {'sadi': {}}
    results_trials_mae = {'sadi': {}}
    results_mse = {'sadi': 0, 'sadi_median': 0, 'sadi_mean_med': 0}
    results_mae = {'sadi': 0}
    results_crps = {'sadi_trials': {}, 'sadi': 0, 'sadi_mean_med': 0}
    results_data = {}
    
    if forecasting and not data and isinstance(length, tuple):
        range_len = (length[0], length[1])
    else:
        range_len = None
    if data:
        trials = 1
    s = 10
    for trial in range(trials):
        if forecasting and not data and range_len is not None:
            length = np.random.randint(low=range_len[0], high=range_len[1] + 1)
        
        if dataset_name == 'agaid':
            test_loader = get_testloader_agaid(seed=(s + trial), length=length, missing_ratio=missing_ratio, random_trial=random_trial, forecastig=forecasting, batch_size=batch_size, test_idx=test_indices, mean=mean, std=std, pattern=pattern, partial_bm_config=partial_bm_config)
        else:
            # TODO
            test_loader = get_testloader_synth(n_steps=100, n_features=3, batch_size=batch_size, num_seasons=16, seed=(s + trial), length=length, missing_ratio=missing_ratio, random_trial=random_trial, forecasting=forecasting, v2='v1', noise=noise, mean=mean, std=std, partial_bm_config=partial_bm_config)

        sadi_rmse_avg = 0
        sadi_median_avg = 0
        sadi_mean_med_avg = 0
        sadi_mae_avg = 0
        sadi_crps_avg = 0
        total_batch = 0

        d_tdqm = not verbose
        with tqdm(test_loader, mininterval=5.0, maxinterval=50.0, disable=d_tdqm) as it:
            for j, test_batch in enumerate(it, start=1):
                
                samples_sadi, c_target, eval_points, observed_points = model.evaluate(test_batch, nsample)

                c_target = c_target.permute(0, 2, 1)  # (B,L,K)
                eval_points = eval_points.permute(0, 2, 1)
                observed_points = observed_points.permute(0, 2, 1)

                samples_sadi = samples_sadi.permute(0, 1, 3, 2)
                samples_sadi_median = samples_sadi.median(dim=1)
                samples_sadi_mean = samples_sadi.mean(dim=1)
                samples_sadi_mean_med = torch.mean(torch.stack([samples_sadi_median.values, samples_sadi_mean], dim=1), dim=1)

                if unnormalize:
                    train_mean = torch.tensor(mean, dtype=torch.float32, device=device)
                    train_std = torch.tensor(std, dtype=torch.float32, device=device)

                    samples_sadi_mean = (samples_sadi_mean * train_std) + train_mean
                    c_target = (c_target * train_std) + train_mean  
                
                if data:
                    s = samples_sadi
                    for idx in range(s.shape[1]):
                        samples_sadi[0, idx] = (samples_sadi[0, idx] * train_std) + train_mean
                    results_data[j] = {
                        'target mask': eval_points[0, :, :].cpu().numpy(),
                        'target': c_target[0, :, :].cpu().numpy(),
                        'observed_mask': test_batch['observed_mask'][0, :, :].cpu().numpy()
                    }
                    results_data[j]['sadi_mean'] = samples_sadi_mean[0, :, :].cpu().numpy()
                    results_data[j]['sadi_samples'] = samples_sadi[0].cpu().numpy()
                    results_data[j]['sadi_median'] = samples_sadi_median.values[0, :, :].cpu().numpy()

                rmse_sadi = ((samples_sadi_mean - c_target) * eval_points) ** 2
                rmse_sadi = rmse_sadi.sum().item() / eval_points.sum().item()
                sadi_rmse_avg += rmse_sadi

                mse_sadi_median = ((samples_sadi_median.values - c_target) * eval_points) ** 2
                mse_sadi_median = mse_sadi_median.sum().item() / eval_points.sum().item()
                sadi_median_avg += mse_sadi_median

                mse_sadi_mean_med = ((samples_sadi_mean_med - c_target) * eval_points) ** 2
                mse_sadi_mean_med = mse_sadi_mean_med.sum().item() / eval_points.sum().item()
                sadi_mean_med_avg += mse_sadi_mean_med

                mae_sadi = torch.abs((samples_sadi_mean - c_target) * eval_points)
                mae_sadi = mae_sadi.sum().item() / eval_points.sum().item()
                sadi_mae_avg += mae_sadi

                sadi_crps = calc_quantile_CRPS(c_target, samples_sadi, eval_points, 0, 1)
                sadi_crps_avg += sadi_crps

                total_batch += 1
                
        if not data:
            results_trials_mse['sadi'][trial] = sadi_rmse_avg / total_batch
            results_mse['sadi'] += sadi_rmse_avg / total_batch
            results_mse['sadi_median'] += sadi_median_avg / total_batch
            results_mse['sadi_mean_med'] += sadi_mean_med_avg / total_batch
            results_trials_mae['sadi'][trial] = sadi_mae_avg / total_batch
            results_mae['sadi'] += sadi_mae_avg / total_batch
            results_crps['sadi_trials'][trial] = sadi_crps_avg / total_batch
            results_crps['sadi'] += sadi_crps_avg / total_batch
    
    if not os.path.isdir(mse_folder):
        os.makedirs(mse_folder)
    
    if not data:
        results_mse['sadi'] /= trials
        results_mse['sadi_median'] /= trials
        results_mse['sadi_mean_med'] /= trials

        z = 1.96
        sadi_trials = -1
        sadi_crps_ci = -1
        
        sadi_trials = [results_trials_mse['sadi'][i] for i in results_trials_mse['sadi'].keys()]
        sadi_trials = (z * np.std(sadi_trials)) / math.sqrt(len(sadi_trials))
        sadi_crps_ci = [results_crps['sadi_trials'][i] for i in results_crps['sadi_trials'].keys()]
        sadi_crps_ci = (z * np.std(sadi_crps_ci)) / math.sqrt(len(sadi_crps_ci))

        print(f"MSE loss:\n\tSADI: {results_mse['sadi']} ({sadi_trials})")

        results_mae['sadi'] /= trials
        results_crps['sadi'] /= trials 

        print(f"CRPS:\n\t\SADI: {results_crps['sadi']} ({sadi_crps_ci})")

        fp = open(f"{mse_folder}/mse-trials-random-{random_trial}-forecasting-{forecasting}-blackout-{not (random_trial or forecasting)}_l_{length}_miss_{missing_ratio}_pbm_{-1 if partial_bm_config is None else partial_bm_config['features']}.json", "w")
        json.dump(results_trials_mse, fp=fp, indent=4)
        fp.close()

        fp = open(f"{mse_folder}/mae-trials-random-{random_trial}-forecasting-{forecasting}-blackout-{not (random_trial or forecasting)}_l_{length}_miss_{missing_ratio}_pbm_{-1 if partial_bm_config is None else partial_bm_config['features']}.json", "w")
        json.dump(results_trials_mae, fp=fp, indent=4)
        fp.close()

        fp = open(f"{mse_folder}/mse-random-{random_trial}-forecasting-{forecasting}-blackout-{not (random_trial or forecasting)}_l_{length}_miss_{missing_ratio}_pbm_{-1 if partial_bm_config is None else partial_bm_config['features']}.json", "w")
        json.dump(results_mse, fp=fp, indent=4)
        fp.close()

        fp = open(f"{mse_folder}/mae-random-{random_trial}-forecasting-{forecasting}-blackout-{not (random_trial or forecasting)}_l_{length}_miss_{missing_ratio}_pbm_{-1 if partial_bm_config is None else partial_bm_config['features']}.json", "w")
        json.dump(results_mae, fp=fp, indent=4)
        fp.close()
        
        fp = open(f"{mse_folder}/crps-random-{random_trial}-forecasting-{forecasting}-blackout-{not (random_trial or forecasting)}_l_{length}_miss_{missing_ratio}_pbm_{-1 if partial_bm_config is None else partial_bm_config['features']}.json", "w")
        json.dump(results_crps, fp=fp, indent=4)
        fp.close()
    else:
        fp = open(f"{mse_folder}/data-random-{random_trial}-forecasting-{forecasting}-blackout-{not (random_trial or forecasting)}_l_{length}_miss_{missing_ratio}_pbm_{-1 if partial_bm_config is None else partial_bm_config['features']}.json", "w")
        json.dump(results_data, fp=fp, indent=4, cls=NumpyArrayEncoder)
        fp.close()

def evaluate_imputation(model, test_loader, nsample=50, normalize=True, mean=None, std=None, n_timestamps=None, sliding_windows=1, multivariate=False, verbose=False, deep_verbose=False):  
    """
    Evaluate the performance of various imputation models across different datasets and scenarios.

    Args:
        models (dict): A dictionary containing the models to evaluate, with keys as model names (e.g., 'CSDI', 'SADI') and values as the respective model objects.
        mse_folder (str): Path to the directory where the evaluation results (MSE, MAE, CRPS) will be saved.
        dataset_name (str, optional): The name of the dataset to use for evaluation. Determines the data loader and configuration. Defaults to ''.
        unnormalize (bool, optional): If True, unnormalizes the data back to its original scale after imputation. Defaults to False.

    Returns:
        None

    Description:
    The `evaluate_imputation_all` function evaluates the performance of various time-series imputation models (e.g., CSDI, SADI, SAITS, KNN, MICE, BRITS) across different datasets and scenarios, including forecasting and imputation under partial blackout conditions. The function supports multiple trials to account for variability and randomness in data handling.

    The evaluation metrics include Mean Squared Error (MSE), Mean Absolute Error (MAE), and Continuous Ranked Probability Score (CRPS). The function calculates these metrics over the specified trials and saves the results to the provided directory (`mse_folder`). Additionally, it supports saving the imputed data for further analysis.

    The function is highly configurable, allowing for different datasets, data lengths, randomization, and even noisy data to be tested. It ensures that the models are evaluated fairly by unnormalizing the data when required and applying various data patterns (e.g., missing data scenarios).

    Finally, the results of the evaluations are saved in JSON format for each trial, making it easy to analyze and compare model performance.
    """
    model.eval()

    device = next(model.parameters()).device

    sadi_rmse_avg = 0
    sadi_median_avg = 0
    sadi_mean_med_avg = 0
    sadi_mae_avg = 0
    sadi_crps_avg = 0
    total_batch = 0
    imputed_batches = []

    d_tdqm = not verbose
    with torch.no_grad():
        with tqdm(test_loader, mininterval=5.0, maxinterval=50.0, disable=d_tdqm) as it:
            for test_batch in it:
                
                samples_sadi, c_target, eval_points, observed_points = model.evaluate(test_batch, nsample)

                c_target = c_target.permute(0, 2, 1)  # (B,L,K)
                eval_points = eval_points.permute(0, 2, 1)
                observed_points = observed_points.permute(0, 2, 1)

                samples_sadi = samples_sadi.permute(0, 1, 3, 2)
                samples_sadi_median = samples_sadi.median(dim=1)
                samples_sadi_mean = samples_sadi.mean(dim=1)
                samples_sadi_mean_med = torch.mean(torch.stack([samples_sadi_median.values, samples_sadi_mean], dim=1), dim=1)

                if normalize and mean is not None and std is not None:
                    train_mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
                    train_std = torch.as_tensor(std, dtype=torch.float32, device=device)

                    samples_sadi_mean = (samples_sadi_mean * train_std) + train_mean
                    samples_sadi_median_vals = (samples_sadi_median.values * train_std) + train_mean
                    samples_sadi_mean_med = (samples_sadi_mean_med * train_std) + train_mean
                    c_target = (c_target * train_std) + train_mean
                    samples_sadi = (samples_sadi * train_std) + train_mean
                else:
                    samples_sadi_median_vals = samples_sadi_median.values

                imputed_batches.append(samples_sadi_mean.detach().cpu().numpy())

                denom = eval_points.sum().item()
                if denom > 0:
                    rmse_sadi = (((samples_sadi_mean - c_target) * eval_points) ** 2).sum().item() / denom
                    sadi_rmse_avg += rmse_sadi

                    mse_sadi_median = (((samples_sadi_median_vals - c_target) * eval_points) ** 2).sum().item() / denom
                    sadi_median_avg += mse_sadi_median

                    mse_sadi_mean_med = (((samples_sadi_mean_med - c_target) * eval_points) ** 2).sum().item() / denom
                    sadi_mean_med_avg += mse_sadi_mean_med

                    mae_sadi = (torch.abs((samples_sadi_mean - c_target) * eval_points)).sum().item() / denom
                    sadi_mae_avg += mae_sadi

                    sadi_crps = calc_quantile_CRPS(c_target, samples_sadi, eval_points, 0, 1)
                    sadi_crps_avg += sadi_crps

                total_batch += 1
            
    denom_batches = max(total_batch, 1)
    metrics = {
        "mse": sadi_rmse_avg / denom_batches,
        "rmse": float(np.sqrt(sadi_rmse_avg / denom_batches)),
        "mse_median": sadi_median_avg / denom_batches,
        "mse_mean_med": sadi_mean_med_avg / denom_batches,
        "mae": sadi_mae_avg / denom_batches,
        "crps": sadi_crps_avg / denom_batches,
    }

    r = np.concatenate(imputed_batches, axis=0) if imputed_batches else np.empty((0,))

    if n_timestamps is not None and len(r) > 0:
        nbr_timestamps = n_timestamps[0] if isinstance(n_timestamps, (list, tuple, np.ndarray)) else n_timestamps
        if multivariate:
            imputed_series = utils_imp.dataset_reverse_dimensionality(
                matrix=r, expected_n=nbr_timestamps, verbose=verbose
            )
        else:
            imputed_series = utils_imp.reconstruction_window_based(
                preds=r,
                nbr_timestamps=nbr_timestamps,
                sliding_windows=sliding_windows,
                verbose=verbose,
                deep_verbose=False,
            )
    else:
        imputed_series = r

    return imputed_series, metrics


def clip_pattern_mask(mask):
    mask = np.where(mask < 0, 0, mask)
    mask = np.where(mask > 1, 1, mask)
    return np.round(mask)


class NumpyArrayEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return JSONEncoder.default(self, obj)
