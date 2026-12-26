import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error as mse


def evaluate(loader, model, uncertainty, device):
    """Run a response path and collect predictions required for training/export."""

    model.eval()
    model.to(device)
    conditions, predictions, targets, predictions_de, targets_de, log_variances = [], [], [], [], [], []
    for batch in loader:
        batch.to(device)
        conditions.extend(batch.pert)
        with torch.no_grad():
            output = model(batch)
            if uncertainty:
                prediction, log_variance = output
                log_variances.extend(log_variance.cpu())
            else:
                prediction = output
        target = batch.y
        predictions.extend(prediction.cpu())
        targets.extend(target.cpu())
        for index, de_index in enumerate(batch.de_idx):
            predictions_de.append(prediction[index, de_index])
            targets_de.append(target[index, de_index])

    result = {
        "pert_cat": np.asarray(conditions),
        "pred": torch.stack(predictions).detach().cpu().numpy(),
        "truth": torch.stack(targets).detach().cpu().numpy(),
        "pred_de": torch.stack(predictions_de).detach().cpu().numpy(),
        "truth_de": torch.stack(targets_de).detach().cpu().numpy(),
    }
    if uncertainty:
        result["logvar"] = torch.stack(log_variances).detach().cpu().numpy()
    return result


def _pearson(left, right):
    value = pearsonr(left, right)[0]
    return 0.0 if np.isnan(value) else float(value)


def compute_metrics(results):
    """Compute the internal GEARS metrics used for checkpoint selection."""

    aggregate = {"mse": [], "pearson": [], "mse_de": [], "pearson_de": []}
    by_condition = {}
    for condition in np.unique(results["pert_cat"]):
        indices = np.where(results["pert_cat"] == condition)[0]
        prediction = results["pred"][indices].mean(0)
        target = results["truth"][indices].mean(0)
        current = {"mse": mse(prediction, target), "pearson": _pearson(prediction, target)}
        if condition == "ctrl":
            current.update({"mse_de": 0.0, "pearson_de": 0.0})
        else:
            prediction_de = results["pred_de"][indices].mean(0)
            target_de = results["truth_de"][indices].mean(0)
            current.update(
                {"mse_de": mse(prediction_de, target_de), "pearson_de": _pearson(prediction_de, target_de)}
            )
            aggregate["mse_de"].append(current["mse_de"])
            aggregate["pearson_de"].append(current["pearson_de"])
        aggregate["mse"].append(current["mse"])
        aggregate["pearson"].append(current["pearson"])
        by_condition[condition] = current
    return {key: float(np.mean(values)) if values else 0.0 for key, values in aggregate.items()}, by_condition
