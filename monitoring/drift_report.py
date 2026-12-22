"""Compare each batch with the training data.
Run:  .\\venv-monitoring\\Scripts\\python.exe monitoring\\drift_report.py
"""
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

HERE = Path(__file__).resolve().parent
REPORT_DIR = HERE / "reports"
ALERT_SHARE = 0.3   # our rule: alert if 30% or more of the columns drifted


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    reference = pd.read_csv(HERE / "data" / "reference.csv")

    for name in ["normal", "drifted"]:
        current = pd.read_csv(HERE / "data" / f"{name}.csv")
        result = Report([DataDriftPreset()]).run(
            current_data=current, reference_data=reference
        )
        result.save_html(str(REPORT_DIR / f"{name}.html"))

        for metric in result.dict()["metrics"]:
            value = metric["value"]
            if isinstance(value, dict) and "share" in value:
                status = "ALERT" if value["share"] >= ALERT_SHARE else "OK"
                print(f"{name}: {value['count']:.0f} columns drifted "
                      f"({value['share']:.0%}) -> {status}")


if __name__ == "__main__":
    main()