"""Score the common rows overall and by asset, time of day and train-defined regime."""

from intraday_vol.evaluation.metrics import regression_metrics


def evaluate_predictions(pred, epsilon, floor, reference_epsilon):
    def metrics(part):
        variances = {
            c.removeprefix("variance_"): part[c].to_numpy()
            for c in part
            if c.startswith("variance_")
        }
        return {
            **regression_metrics(
                part.rv,
                part.pred,
                part.baseline,
                part.mean_benchmark,
                epsilon,
                floor,
                variances,
                reference_epsilon,
            ),
            "historical_baseline_coverage": float(part.baseline_observed.mean()),
        }

    yield {"group": "overall", "level": "all", **metrics(pred)}
    for field in ("asset", "time_block", "regime"):
        for name, part in pred.groupby(field, observed=True):
            yield {"group": field, "level": str(name), **metrics(part)}
