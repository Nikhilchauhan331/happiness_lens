"""Create a labelled synthetic bootstrap dataset for activity-outcome modelling.

This is intentionally not real clinical or user data.  Effects are modest and
heterogeneous so the model is only a starting prior until user feedback arrives.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "training" / "activity_training.csv"
OUT = ROOT / "data" / "training" / "activity_outcome_training.csv"
RNG = np.random.default_rng(42)

# Conservative, research-informed priors—not claims of individual benefit.
EFFECT = {"exercise": .32, "outdoor": .26, "friends": .29, "family": .20,
          "music": .16, "hobby": .19, "rest": .14, "studying": .05,
          "classes": .02, "work": -.03, "gaming": .00, "travel": .12}

def main(rows: int = 60000) -> None:
    source = pd.read_csv(SOURCE)
    sample = source.sample(n=min(rows, len(source)), random_state=42).copy().reset_index(drop=True)
    before = RNG.integers(1, 7, len(sample)).astype(float)
    base = sample["actual_activity"].map(EFFECT).fillna(0).to_numpy(float)
    # A difficult starting mood allows more room for recovery; individual
    # variation is deliberately larger than the activity prior.
    change = base + 0.10 * (3.5 - before) + RNG.normal(0, 0.62, len(sample))
    after = np.clip(np.round((before + change) * 2) / 2, 1, 6)
    change = after - before
    duration = np.clip(RNG.normal(35, 16, len(sample)), 5, 120).round(1)
    output = pd.DataFrame({
        "user_id": sample["user_id"], "activity_date": sample["date"],
        "start_time": sample["hour"].map(lambda hour: f"{int(hour):02d}:00"),
        "activity": sample["actual_activity"], "activity_category": sample["actual_activity"],
        "duration_minutes": duration, "mood_before": before, "mood_after": after,
        "mood_change": change, "enjoyment_rating": np.clip(after + RNG.normal(0, .7, len(sample)), 1, 6).round(1),
        "helpfulness_rating": np.clip(3.5 + change + RNG.normal(0, .7, len(sample)), 1, 6).round(1),
        "data_source": "synthetic_research_informed",
    })
    output.to_csv(OUT, index=False)
    print(f"Wrote {len(output)} synthetic rows to {OUT}")

if __name__ == "__main__":
    main()
