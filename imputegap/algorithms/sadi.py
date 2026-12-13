import time

from imputegap.wrapper.AlgoPython.SADI.recovSADI import recovSADI

def sadi(incomp_data, seq_len=-1, batch_size=-1, epochs=-1, sliding_windows=1, target_strategy="mix", nsamples=100, tr_ratio=0.9, seed=42, logs=True, verbose=True, deep_verbose=False, replicat=False):
    """
    Impute NaN values with the mean value of the time series.

    Parameters
    ----------
    incomp_data : numpy.ndarray
        The input time series with contamination (missing values represented as NaNs).
    params : dict, optional
        Optional parameters for the algorithm. If None, the minimum value from the contamination is used (default is None).

    Returns
    -------
    numpy.ndarray
        The imputed matrix where NaN values have been replaced with the mean value from the time series.

    Notes
    -----
    This function finds the non-NaN value in the time series and replaces all NaN values with this mean value.
    It is a simple imputation technique for filling missing data points in a dataset.

    Example
    -------
        >>> incomp_data = np.array([[5, 2, np.nan], [3, np.nan, 6]])
        >>> recov_data = mean_impute(incomp_data)
        >>> print(recov_data)
        array([[5., 2., 4.],
               [3., 4., 6.]])

    """

    start_time = time.time()  # Record start time

    recov_data = recovSADI(ts_m=incomp_data, seq_len=seq_len, batch_size=batch_size, epochs=epochs, sliding_windows=sliding_windows, target_strategy=target_strategy, nsamples=nsamples, tr_ratio=tr_ratio, seed=seed, verbose=verbose, deep_verbose=deep_verbose, replicat=replicat)

    end_time = time.time()

    if logs and verbose:
        print(f"\n> logs: imputation sadi - Execution Time: {(end_time - start_time):.4f} seconds\n")

    return recov_data
