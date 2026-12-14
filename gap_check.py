import numpy as np
import pandas as pd
from build_transitions import periods_by_visit

gaps = pd.Series([(s2 - e1).total_seconds() / 3600
                  for p in periods_by_visit.values()
                  for (_, e1), (s2, _) in zip(p, p[1:])])

bins = [0, 0.5, 1, 2, 4, 8, 24, 48, 72, np.inf]
print(pd.cut(gaps, bins).value_counts().sort_index())

n_1_4 = int(((gaps >= 1) & (gaps < 4)).sum())
n_4_48 = int(((gaps >= 4) & (gaps <= 48)).sum())
print(f"\nGaps 1-4 h (extra reintubations if the lower limit were 1 h): {n_1_4}")
print(f"Gaps 4-48 h (reintubations now): {n_4_48}")
print(f"Ratio: {n_1_4 / max(n_4_48, 1):.0%}")
