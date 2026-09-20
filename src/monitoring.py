import json
import threading
from collections import defaultdict
from datetime import UTC, datetime

from src.config import PROJECT_ROOT, load_config


class MetricsTracker:
    """Thread-safe runtime metrics tracker and prediction logger for Olist delivery prediction service."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        """Reset all in-memory counters to baseline state."""
        with getattr(self, "_lock", threading.Lock()):
            self.requests_total: int = 0
            self.requests_successful: int = 0
            self.requests_errors: int = 0
            self.validation_errors: int = 0
            self.prediction_errors: int = 0

            self.latencies: list[float] = []
            self.last_latency_ms: float = 0.0

            self.predictions_total: int = 0
            self.class_0_count: int = 0
            self.class_1_count: int = 0
            self.probability_sum: float = 0.0

            # Hourly buckets: key "YYYY-MM-DD-HH" -> {"class_0": N, "class_1": N}
            self.hourly_predictions: dict[str, dict[str, int]] = defaultdict(
                lambda: {"class_0": 0, "class_1": 0}
            )

    def record_request(
        self, success: bool, latency_ms: float, error_type: str | None = None
    ) -> None:
        """Record an incoming HTTP request outcome and duration."""
        with self._lock:
            self.requests_total += 1
            self.last_latency_ms = round(float(latency_ms), 2)
            self.latencies.append(self.last_latency_ms)

            if success:
                self.requests_successful += 1
            else:
                self.requests_errors += 1
                if error_type == "validation":
                    self.validation_errors += 1
                elif error_type == "server_error":
                    self.prediction_errors += 1

    def record_prediction(
        self,
        prediction: int,
        probability: float,
        latency_ms: float,
        order_data: dict | None = None,
    ) -> None:
        """Record prediction result, update class distribution, and append to JSONL log."""
        config = load_config()
        model_version = str(config.get("model", {}).get("version", "unknown"))

        pred_int = int(prediction)
        prob_float = round(float(probability), 4)
        lat_float = round(float(latency_ms), 2)
        now_utc = datetime.now(UTC)
        hour_key = now_utc.strftime("%Y-%m-%d-%H")

        with self._lock:
            self.predictions_total += 1
            if pred_int == 1:
                self.class_1_count += 1
                self.hourly_predictions[hour_key]["class_1"] += 1
            else:
                self.class_0_count += 1
                self.hourly_predictions[hour_key]["class_0"] += 1

            self.probability_sum += prob_float

        # Persist structured prediction record
        record = {
            "timestamp": now_utc.isoformat(),
            "model_version": model_version,
            "prediction": pred_int,
            "probability": prob_float,
            "latency_ms": lat_float,
        }

        # Include minimal non-PII order metadata for downstream ground-truth joins
        if order_data and isinstance(order_data, dict):
            for field in [
                "customer_zip_code_prefix",
                "order_purchase_timestamp",
                "order_estimated_delivery_date",
            ]:
                if field in order_data:
                    val = order_data[field]
                    if isinstance(val, datetime):
                        record[field] = val.isoformat()
                    else:
                        record[field] = val

        self._write_prediction_log(record)

    def _write_prediction_log(self, record: dict) -> None:
        """Append a JSON record to the configured predictions log file."""
        config = load_config()
        monitoring_cfg = config.get("monitoring", {})
        log_rel_path = monitoring_cfg.get(
            "prediction_log_file", "logs/predictions.jsonl"
        )
        log_file = PROJECT_ROOT / log_rel_path

        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except Exception:
            pass

    def get_metrics(self) -> dict:
        """Compute current service metrics, prediction distribution, drift, and alert statuses."""
        config = load_config()
        monitoring_cfg = config.get("monitoring", {})
        model_version = str(config.get("model", {}).get("version", "unknown"))

        # Thresholds
        latency_warning_ms = float(monitoring_cfg.get("latency_warning_ms", 500.0))
        error_rate_warning = float(monitoring_cfg.get("error_rate_warning", 0.05))
        drift_threshold = float(
            monitoring_cfg.get("prediction_distribution_drift_threshold", 0.15)
        )
        min_preds_drift = int(monitoring_cfg.get("min_predictions_for_drift", 10))

        ref_dist = monitoring_cfg.get("reference_distribution", {})
        ref_class_1_ratio = float(ref_dist.get("class_1_ratio", 0.066))

        with self._lock:
            req_total = self.requests_total
            req_succ = self.requests_successful
            req_err = self.requests_errors
            val_err = self.validation_errors
            pred_err = self.prediction_errors

            error_rate = round(req_err / req_total, 4) if req_total > 0 else 0.0

            last_lat = self.last_latency_ms
            if self.latencies:
                avg_lat = round(sum(self.latencies) / len(self.latencies), 2)
                max_lat = round(max(self.latencies), 2)
            else:
                avg_lat = 0.0
                max_lat = 0.0

            preds_total = self.predictions_total
            c0 = self.class_0_count
            c1 = self.class_1_count

            if preds_total > 0:
                c0_ratio = round(c0 / preds_total, 4)
                c1_ratio = round(c1 / preds_total, 4)
                avg_prob = round(self.probability_sum / preds_total, 4)
            else:
                c0_ratio = 0.0
                c1_ratio = 0.0
                avg_prob = 0.0

            # Hourly distribution copy
            hourly_copy = {k: dict(v) for k, v in self.hourly_predictions.items()}

        # Drift calculation (difference between current class_1 ratio and baseline reference)
        if preds_total >= min_preds_drift:
            drift_score = round(abs(c1_ratio - ref_class_1_ratio), 4)
            drift_status = "warning" if drift_score > drift_threshold else "normal"
        else:
            drift_score = 0.0
            drift_status = "normal"

        # Alert evaluation
        # Require at least 5 requests before triggering high error rate to avoid false alarm on single test failure
        high_error_alert = (error_rate > error_rate_warning) and (req_total >= 5)
        high_latency_alert = avg_lat > latency_warning_ms
        drift_alert = drift_status == "warning"

        return {
            "requests": {
                "total": req_total,
                "successful": req_succ,
                "errors": req_err,
                "error_rate": error_rate,
                "validation_errors": val_err,
                "prediction_errors": pred_err,
            },
            "latency": {
                "last_ms": last_lat,
                "average_ms": avg_lat,
                "max_ms": max_lat,
            },
            "predictions": {
                "total": preds_total,
                "class_0": c0,
                "class_1": c1,
                "class_0_ratio": c0_ratio,
                "class_1_ratio": c1_ratio,
                "average_probability": avg_prob,
                "distribution_by_hour": hourly_copy,
            },
            "drift": {
                "status": drift_status,
                "score": drift_score,
                "threshold": drift_threshold,
                "reference_class_1_ratio": ref_class_1_ratio,
                "current_class_1_ratio": c1_ratio,
            },
            "alerts": {
                "high_latency": high_latency_alert,
                "high_error_rate": high_error_alert,
                "prediction_distribution_drift": drift_alert,
            },
            "model_version": model_version,
        }


# Singleton instance
metrics_tracker = MetricsTracker()
