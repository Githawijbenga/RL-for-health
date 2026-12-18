"""Evaluate the selected CQL model (penalty 8, alpha 0.1) without retraining it.

Run from the project root, next to run_gridsearch.py:
    python run_test.py val     # sanity check: should match the p=8, a=0.1 row of grid_summary.csv
    python run_test.py test    # final evaluation, run once
"""
import sys
from pathlib import Path

import d3rlpy
import numpy as np
import pandas as pd

import CQL_FQE_patient_bootstrap as E
import run_gridsearch as G
from build_transitions import load_split

G.OUT = Path("results/grid_3seeds_val")           # folder with the 3-seed grid search

PENALTY, ALPHA = 8, 0.1
SEEDS = G.SEEDS                                     # same seeds as the grid search
MODEL_PATHS = {s: G.OUT / f"cql_{G.tag(PENALTY, ALPHA)}_seed{s}.d3" for s in SEEDS}
LABELS = ["clinician-BC", "copy-forward", f"CQL p={PENALTY} a={ALPHA}"]


def main(split):
    assert split in ("val", "test")
    out_file = G.OUT / f"final_{split}.csv"
    if split == "test" and out_file.exists():
        sys.exit(f"{out_file} already exists: the test set has been evaluated.")
    missing = [str(p) for p in MODEL_PATHS.values() if not p.exists()]
    if missing:
        sys.exit("Models not found:\n" + "\n".join(missing))

    E.check_patient_disjointness()
    train, norm = load_split("train", penalty=0)        # normalisation from train only
    data, _ = load_split(split, norm, penalty=0)        # evaluation uses the clean reward
    data = E.attach_patient_ids(data, split)
    starts = E.episode_start_indices(data)
    patients = pd.Index(pd.unique(np.asarray(data["pid"])[starts]), name="pid")

    rewards = dict(zip(["vfd", "reint"], G.clean_rewards(train)))
    cubes = {k: np.zeros((len(SEEDS), len(patients), len(LABELS))) for k in rewards}
    val_a = np.asarray(data["a"]).reshape(-1)
    ev = np.asarray(data["reint"]).reshape(-1) == 1
    agree, p_act1, p_act1_ev = [], [], []

    for i, seed in enumerate(SEEDS):
        d3rlpy.seed(seed)
        model = d3rlpy.load_learnable(str(MODEL_PATHS[seed]))

        def cql_actions(obs, m=model):
            return m.predict(np.asarray(obs, dtype=np.float32)).reshape(-1).astype(np.int64)

        _, bc_probs = E.fit_clinician_behavior_policy(train, seed)
        policies = [bc_probs,
                    E.deterministic_policy_probs(E.copy_action),
                    E.deterministic_policy_probs(cql_actions)]
        for kind, reward in rewards.items():
            for j, probs in enumerate(policies):
                q = E.fit_fqe(train, probs, f"{LABELS[j]}-{kind}", seed, rewards=reward)
                cubes[kind][i, :, j] = E.values_by_patient(q, probs, data).reindex(patients).to_numpy()

        pi = cql_actions(data["s"])
        agree.append((pi == val_a).mean())
        p_act1.append(pi.mean())
        if ev.any():
            p_act1_ev.append(pi[ev].mean())

    results = {kind: G.bootstrap(cube) for kind, cube in cubes.items()}

    rows = []
    for j, name in enumerate(LABELS):
        row = {"policy": name}
        for kind, (point, draws) in results.items():
            nd = 2 if kind == "vfd" else 3
            lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
            row[kind] = f"{point[j]:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"
            row[f"CQL minus this ({kind})"] = "" if j == 2 else G.diff_str(point, draws, 2, j, nd)
        rows.append(row)

    table = pd.DataFrame(rows)
    print(f"\n=== {split} | seeds: {SEEDS} | patients: {len(patients)} | reintubation events: {ev.sum()} ===")
    print(table.to_string(index=False))
    print(f"agreement with clinicians: {np.mean(agree):.3f}")
    print(f"p_act1 model / clinicians: {np.mean(p_act1):.3f} / {val_a.mean():.3f}")
    if ev.any():
        print(f"p_act1 on event transitions, model / clinicians: {np.mean(p_act1_ev):.3f} / {val_a[ev].mean():.3f}")
    print("observed discounted clinician return:",
          round(float(E.observed_discounted_clinician_return(data).mean()), 3))
    table.to_csv(out_file, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python run_test.py val|test")
    main(sys.argv[1])