"""Run the whole pipeline: data -> database + SQL -> marketing/retention analysis -> churn model -> A/B test -> dashboard."""
import runpy
from pathlib import Path

HERE = Path(__file__).parent
for step in ["generate_data", "build_db", "analysis", "churn_model", "ab_test", "dashboard"]:
    print(f"\n=== {step} ===")
    runpy.run_path(str(HERE / f"{step}.py"), run_name="__main__")
