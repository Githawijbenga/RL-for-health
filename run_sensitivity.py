"""Sensitivity analyses for the chosen CQL configuration (penalty 8, alpha 0.1).

One factor at a time is changed relative to the reference:
    action_8h / action_16h   action = ventilated >= 8 h / >= 16 h (reference 12 h)
    reint_72h                reintubation window up to 72 h (reference 48 h)
    reint_min1h / min2h      minimum gap 1 h / 2 h before a new period counts as
                             reintubation (reference 4 h; also changes extubation days)
    state_no_ind             state without missingness indicators (150 -> 54 features)
    anchor_cal               days anchored on calendar days (reference: index_time)

Per variant and seed: clinician-BC is refitted (actions/states change), CQL is trained
on the penalized reward, and all FQE's use the unpenalized VFD reward plus the
reintubation marker, exactly as in run_gridsearch.py.

Put this file next to build_transitions.py and CQL_FQE_patient_bootstrap.py and run:
    .venv/bin/python -u run_sensitivity.py > sens_log.txt 2>&1
    .venv/bin/python -u run_sensitivity.py summary      # only rebuild the table
Each (variant, seed) is saved as soon as it is done, so a restart resumes.
"""
import json
import sys
import time
from pathlib import Path

import d3rlpy
import numpy as np
import pandas as pd

import build_transitions as bt
import CQL_FQE_patient_bootstrap as E

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
QUICK = False             # True = smoke test (few steps, 1 seed, 2 variants)
PENALTY = 8
ALPHA = 0.1
SEEDS = [42, 43, 44]
CQL_STEPS = 50_000
STEPS_PER_EPOCH = 10_000
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261208
OUT = Path("results/sensitivity")

DEFAULTS = dict(action_min_h=12, anchor="index_time", min_gap_h=4, max_gap_h=48, state="full")
VARIANTS = {                                   # order = run order (most important first)
    "reference":    {},
    "action_8h":    dict(action_min_h=8),
    "action_16h":   dict(action_min_h=16),
    "reint_72h":    dict(max_gap_h=72),
    "reint_min1h":  dict(min_gap_h=1),
    "reint_min2h":  dict(min_gap_h=2),
    "state_no_ind": dict(state="no_indicators"),
    "anchor_cal":   dict(anchor="calendar"),
}

if QUICK:
    SEEDS = [42]
    VARIANTS = {k: VARIANTS[k] for k in ("reference", "state_no_ind")}
    CQL_STEPS, STEPS_PER_EPOCH, N_BOOTSTRAP = 1000, 500, 200
    E.FQE_STEPS, E.BC_STEPS, E.STEPS_PER_EPOCH = 1000, 1000, 500
    OUT = Path("results/sensitivity_quick")

OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Data per variant
# ---------------------------------------------------------------------
def load_variant(cfg, split, penalty, norm=None):
    """load_split with the variant's settings; restores nothing, so always set all."""
    bt.ACTION_MIN_H = cfg["action_min_h"]
    bt.ANCHOR = cfg["anchor"]
    data, norm = bt.load_split(split, norm, penalty=penalty,
                               min_gap_h=cfg["min_gap_h"], max_gap_h=cfg["max_gap_h"])
    if cfg["state"] == "no_indicators":
        # state = [Z (k), I (k), N (k), hours/24, t/WINDOW, 4 static]
        d = data["s"].shape[1]
        k = (d - 6) // 3
        keep = np.r_[0:k, 3 * k:d]
        data["s"] = data["s"][:, keep]
        data["s2"] = data["s2"][:, keep]
    return data, norm


# ---------------------------------------------------------------------
# One variant
# ---------------------------------------------------------------------
def run_variant(name, overrides):
    cfg = {**DEFAULTS, **overrides}
    vdir = OUT / name
    vdir.mkdir(exist_ok=True)
    todo = [s for s in SEEDS if not (vdir / f"seed{s}.npz").exists()]
    if not todo:
        print(f"[skip] {name}")
        return

    print(f"\n==================== VARIANT {name} {overrides} ====================")
    train0, norm = load_variant(cfg, "train", 0)
    val, _ = load_variant(cfg, "val", 0, norm)
    val = E.attach_patient_ids(val, "val")
    train_p, _ = load_variant(cfg, "train", PENALTY, norm)
    assert np.array_equal(train_p["a"], train0["a"]), "transitions differ between penalties"

    starts = E.episode_start_indices(val)
    patients = pd.Index(pd.unique(np.asarray(val["pid"])[starts]), name="pid")
    val_a = np.asarray(val["a"]).reshape(-1)
    meta = {
        "observed_clinician_return": float(
            E.observed_discounted_clinician_return(val).reindex(patients).mean()),
        "clinician_p_act1": float(val_a.mean()),
        "state_dim": int(train0["s"].shape[1]),
        "n_val_patients": int(len(patients)),
        "n_reint_val": int(np.sum(val["reint"])),
        "config": cfg,
    }
    (vdir / "meta.json").write_text(json.dumps(meta, indent=2))
    np.save(vdir / "patients.npy", np.asarray(patients))

    r_vfd = np.asarray(train0["r"], dtype=np.float32) * E.REWARD_SCALE
    r_rei = np.asarray(train0["reint"], dtype=np.float32)
    train_ds = E.to_mdp(train_p)

    def fqe_pair(fn, label, seed):
        out = []
        for kind, rew in (("vfd", r_vfd), ("reint", r_rei)):
            q = E.fit_fqe(train0, fn, f"{label}-{kind} [{name}]", seed, rewards=rew)
            out.append(E.values_by_patient(q, fn, val).reindex(patients).to_numpy(np.float64))
        return out

    for seed in todo:
        t0 = time.time()
        print(f"\n##### {name} seed={seed}")
        d3rlpy.seed(seed)

        _, bc_probs = E.fit_clinician_behavior_policy(train0, seed)
        bc_vfd, bc_rei = fqe_pair(bc_probs, "BC", seed)
        bc_agree = float((bc_probs(val["s"]).argmax(1) == val_a).mean())

        d3rlpy.seed(seed)
        model = d3rlpy.algos.DiscreteCQLConfig(
            batch_size=E.BATCH_SIZE_CQL, gamma=E.GAMMA, learning_rate=3e-4,
            alpha=ALPHA, target_update_interval=1000,
        ).create()
        model.fit(train_ds, n_steps=CQL_STEPS, n_steps_per_epoch=STEPS_PER_EPOCH,
                  experiment_name=f"sens_{name}_s{seed}", show_progress=False)

        def cql_actions(obs, m=model):
            return m.predict(np.asarray(obs, dtype=np.float32)).reshape(-1).astype(np.int64)

        cql_probs = E.deterministic_policy_probs(cql_actions)
        cql_vfd, cql_rei = fqe_pair(cql_probs, "CQL", seed)
        pi = cql_actions(val["s"])

        np.savez(vdir / f"seed{seed}.npz",
                 bc_vfd=bc_vfd, bc_reint=bc_rei, cql_vfd=cql_vfd, cql_reint=cql_rei,
                 agree=float((pi == val_a).mean()), p_act1=float(pi.mean()),
                 bc_agree=bc_agree)
        print(f"      klaar in {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------
def boot(cubes):
    """Paired nested bootstrap over seeds and patients. cubes: list of [S, P] arrays."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_s, n_p = cubes[0].shape
    draws = np.empty((N_BOOTSTRAP, len(cubes)))
    for b in range(N_BOOTSTRAP):
        si = rng.integers(0, n_s, size=n_s)
        pi = rng.integers(0, n_p, size=n_p)
        draws[b] = [c[si][:, pi].mean() for c in cubes]
    return draws


def ci(x, nd):
    lo, hi = np.quantile(x, [0.025, 0.975])
    star = "*" if (lo > 0 or hi < 0) else " "
    return f"{x.mean():+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]{star}"


def summarize():
    rows = []
    for name in VARIANTS:
        vdir = OUT / name
        files = [vdir / f"seed{s}.npz" for s in SEEDS]
        if not all(f.exists() for f in files):
            print(f"[incomplete] {name}")
            continue
        meta = json.loads((vdir / "meta.json").read_text())
        z = [np.load(f) for f in files]
        cube = {k: np.array([x[k] for x in z]) for k in ("bc_vfd", "cql_vfd", "bc_reint", "cql_reint")}
        d = boot([cube["bc_vfd"], cube["cql_vfd"], cube["bc_reint"], cube["cql_reint"]])
        rows.append({
            "variant": name,
            "observed": round(meta["observed_clinician_return"], 2),
            "BC VFD": round(float(cube["bc_vfd"].mean()), 2),
            "CQL VFD": round(float(cube["cql_vfd"].mean()), 2),
            "VFD CQL-BC [CI]": ci(d[:, 1] - d[:, 0], 2),
            "BC reint": round(float(cube["bc_reint"].mean()), 3),
            "CQL reint": round(float(cube["cql_reint"].mean()), 3),
            "reint CQL-BC [CI]": ci(d[:, 3] - d[:, 2], 3),
            "agree CQL": round(float(np.mean([float(x["agree"]) for x in z])), 3),
            "agree BC": round(float(np.mean([float(x["bc_agree"]) for x in z])), 3),
            "p_act1 CQL": round(float(np.mean([float(x["p_act1"]) for x in z])), 3),
            "p_act1 artsen": round(meta["clinician_p_act1"], 3),
            "state_dim": meta["state_dim"],
            "n_reint_val": meta["n_reint_val"],
        })

    if not rows:
        print("No complete variants yet.")
        return
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(f"\n=== Sensitivity (penalty={PENALTY}, alpha={ALPHA}, seeds={SEEDS}; "
          "* = 95%-interval sluit 0 uit) ===")
    print(table.to_string(index=False))
    table.to_csv(OUT / "sensitivity_summary.csv", index=False)
    print(f"\nOpgeslagen in {OUT / 'sensitivity_summary.csv'}")
    print("Let op: bij reint_72h/min1h/min2h verandert de definitie van herintubatie zelf, "
          "dus vergelijk daar vooral CQL met BC binnen de variant.")


def main(mode="run"):
    if mode == "run":
        E.check_patient_disjointness()
        for name, overrides in VARIANTS.items():
            run_variant(name, overrides)
    summarize()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run")