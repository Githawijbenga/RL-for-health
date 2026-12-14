"""Grid search over penalty x alpha voor discrete CQL, met FQE en geneste bootstrap.

Eerlijke vergelijking: CQL wordt getraind op data met straf (penalty p), maar
ALLE FQE's gebruiken de zuivere reward (penalty 0) voor VFD en de reint-vlag
voor herintubatie. Zo zijn waarden tussen penalty's en alpha's vergelijkbaar.

clinician-BC en copy-forward hangen niet af van penalty of alpha: die worden
per seed één keer geëvalueerd.

Gebruik:
    python run_grid_search.py            # trainen (hervat automatisch) + samenvatting
    python run_grid_search.py summary    # alleen samenvatting van wat er al staat
Verwijder de resultatenmap als je stappen, gamma of de grid wijzigt.
"""
import sys
import time
from pathlib import Path

import d3rlpy
import numpy as np
import pandas as pd

import CQL_FQE_patient_bootstrap as E
from build_transitions import load_split

# ---------------------------------------------------------------------
# Instellingen
# ---------------------------------------------------------------------
GRID = "coarse"          # "coarse" (6 cellen) of "full" (24 cellen)
QUICK = False            # True = smoke test met 1000 stappen
SEEDS = [42, 43, 44]             # later uitbreiden, bijv. [42, 43, 44]
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261208

GRIDS = {
    "quick":  dict(penalties=[0, 8], alphas=[0.3, 1.0]),
    "coarse": dict(penalties=[0, 8, 28], alphas=[0.1, 1.0]),
    "full":   dict(penalties=[0, 2, 5, 8, 15, 28], alphas=[0.1, 0.3, 1.0, 3.0]),
}

CQL_STEPS = 50_000
STEPS_PER_EPOCH = 10_000
OUT = Path("results/grid_search")

if QUICK:
    GRID = "quick"
    CQL_STEPS, STEPS_PER_EPOCH, N_BOOTSTRAP = 1000, 500, 200
    E.FQE_STEPS, E.BC_STEPS, E.STEPS_PER_EPOCH = 1000, 1000, 500
    OUT = Path("results/grid_search_quick")

PENALTIES = GRIDS[GRID]["penalties"]
ALPHAS = GRIDS[GRID]["alphas"]
OUT.mkdir(parents=True, exist_ok=True)


def tag(p, alpha):
    return f"p{p}_a{alpha}"


# ---------------------------------------------------------------------
# Training en evaluatie
# ---------------------------------------------------------------------
def train_cql(train_ds, alpha):
    model = d3rlpy.algos.DiscreteCQLConfig(
        batch_size=E.BATCH_SIZE_CQL,
        gamma=E.GAMMA,
        learning_rate=3e-4,
        alpha=alpha,
        target_update_interval=1000,
    ).create()
    model.fit(train_ds, n_steps=CQL_STEPS, n_steps_per_epoch=STEPS_PER_EPOCH)
    return model


def clean_rewards(train0):
    """Zuivere rewards, ongeacht penalty: (VFD in dagen, herintubatie-events)."""
    vfd = np.asarray(train0["r"], dtype=np.float32) * E.REWARD_SCALE
    reint = np.asarray(train0["reint"], dtype=np.float32)
    return vfd, reint


def run_baselines(seed, train0, val, patients):
    path = OUT / f"baselines_seed{seed}.npz"
    if path.exists():
        print(f"[skip] baselines seed {seed}")
        return
    d3rlpy.seed(seed)
    _, bc_probs = E.fit_clinician_behavior_policy(train0, seed)
    copy_probs = E.deterministic_policy_probs(E.copy_action)
    r_vfd, r_reint = clean_rewards(train0)

    out = {}
    for name, fn in [("bc", bc_probs), ("copy", copy_probs)]:
        for kind, rew in [("vfd", r_vfd), ("reint", r_reint)]:
            q = E.fit_fqe(train0, fn, f"{name}-{kind}", seed, rewards=rew)
            vals = E.values_by_patient(q, fn, val).reindex(patients)
            out[f"{name}_{kind}"] = vals.to_numpy(dtype=np.float64)
    np.savez(path, **out)


def run_cell(p, alpha, seed, norm, train0, val, patients):
    path = OUT / f"cell_{tag(p, alpha)}_seed{seed}.npz"
    if path.exists():
        print(f"[skip] penalty={p} alpha={alpha} seed={seed}")
        return

    # CQL leert van data MET straf; FQE hieronder gebruikt zuivere rewards.
    train_p, _ = load_split("train", norm, penalty=p)
    assert np.array_equal(train_p["a"], train0["a"]), "transities verschillen tussen penalty's"
    assert train_p["s"].shape == train0["s"].shape

    d3rlpy.seed(seed)
    model = train_cql(E.to_mdp(train_p), alpha)
    model.save(str(OUT / f"cql_{tag(p, alpha)}_seed{seed}.d3"))

    def actions(obs):
        obs = np.asarray(obs, dtype=np.float32)
        return model.predict(obs).reshape(-1).astype(np.int64)

    probs = E.deterministic_policy_probs(actions)
    r_vfd, r_reint = clean_rewards(train0)

    q_vfd = E.fit_fqe(train0, probs, f"CQL-vfd {tag(p, alpha)}", seed, rewards=r_vfd)
    q_reint = E.fit_fqe(train0, probs, f"CQL-reint {tag(p, alpha)}", seed, rewards=r_reint)

    pi = actions(val["s"])
    a = np.asarray(val["a"]).reshape(-1)
    ev = np.asarray(val["reint"]).reshape(-1) == 1
    np.savez(
        path,
        vfd=E.values_by_patient(q_vfd, probs, val).reindex(patients).to_numpy(dtype=np.float64),
        reint=E.values_by_patient(q_reint, probs, val).reindex(patients).to_numpy(dtype=np.float64),
        agree=float((pi == a).mean()),
        p_act1=float(pi.mean()),
        p_act1_events=float(pi[ev].mean()) if ev.any() else np.nan,
        n_events=int(ev.sum()),
    )


# ---------------------------------------------------------------------
# Samenvatting met geneste bootstrap
# ---------------------------------------------------------------------
def load_cubes(patients):
    cells = [(p, a) for p in PENALTIES for a in ALPHAS]
    labels = ["clinician-BC", "copy-forward"] + [f"CQL p={p} a={a}" for p, a in cells]
    shape = (len(SEEDS), len(patients), len(labels))
    cubes = {"vfd": np.full(shape, np.nan), "reint": np.full(shape, np.nan)}

    for si, seed in enumerate(SEEDS):
        b = np.load(OUT / f"baselines_seed{seed}.npz")
        for k in cubes:
            cubes[k][si, :, 0] = b[f"bc_{k}"]
            cubes[k][si, :, 1] = b[f"copy_{k}"]
        for j, (p, a) in enumerate(cells, start=2):
            f = OUT / f"cell_{tag(p, a)}_seed{seed}.npz"
            if f.exists():
                z = np.load(f)
                for k in cubes:
                    cubes[k][si, :, j] = z[k]

    keep = np.flatnonzero(~np.isnan(cubes["vfd"]).any(axis=(0, 1)))
    cubes = {k: v[:, :, keep] for k, v in cubes.items()}
    cells_kept = [cells[j - 2] for j in keep if j >= 2]
    return cubes, [labels[j] for j in keep], cells_kept


def bootstrap(cube):
    """Geneste bootstrap over seeds en patiënten (zelfde trekking voor alle policies)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_seeds, n_pat, k = cube.shape
    draws = np.empty((N_BOOTSTRAP, k))
    for b in range(N_BOOTSTRAP):
        si = rng.integers(0, n_seeds, size=n_seeds)
        pi = rng.integers(0, n_pat, size=n_pat)
        draws[b] = cube[si][:, pi, :].mean(axis=(0, 1))
    return cube.mean(axis=(0, 1)), draws


def diff_str(point, draws, j, ref, nd):
    d = draws[:, j] - draws[:, ref]
    lo, hi = np.quantile(d, [0.025, 0.975])
    star = "*" if (lo > 0 or hi < 0) else " "
    return f"{point[j] - point[ref]:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]{star}"


def summarize(patients, val):
    cubes, labels, cells = load_cubes(patients)
    pt_v, dr_v = bootstrap(cubes["vfd"])
    pt_r, dr_r = bootstrap(cubes["reint"])

    print("\nGeobserveerde gedisconteerde return artsen (val):",
          round(float(E.observed_discounted_clinician_return(val).mean()), 3))

    print("\n=== Baselines (point [95% CI]) ===")
    for j in (0, 1):
        lo, hi = np.quantile(dr_v[:, j], [0.025, 0.975])
        lo_r, hi_r = np.quantile(dr_r[:, j], [0.025, 0.975])
        print(f"{labels[j]:14s} VFD {pt_v[j]:.2f} [{lo:.2f}, {hi:.2f}] | "
              f"reint {pt_r[j]:.3f} [{lo_r:.3f}, {hi_r:.3f}]")

    rows = []
    for pos, (p, a) in enumerate(cells, start=2):
        z = [np.load(OUT / f"cell_{tag(p, a)}_seed{s}.npz") for s in SEEDS]
        rows.append({
            "pen": p,
            "alpha": a,
            "VFD": f"{pt_v[pos]:.2f}",
            "VFD - BC [CI]": diff_str(pt_v, dr_v, pos, 0, 2),
            "VFD - copy [CI]": diff_str(pt_v, dr_v, pos, 1, 2),
            "reint": f"{pt_r[pos]:.3f}",
            "reint - BC [CI]": diff_str(pt_r, dr_r, pos, 0, 3),
            "agree": round(float(np.mean([float(x["agree"]) for x in z])), 3),
            "p_act1": round(float(np.mean([float(x["p_act1"]) for x in z])), 3),
            "p_act1 events": round(float(np.nanmean([float(x["p_act1_events"]) for x in z])), 3),
            "n_events_val": int(z[0]["n_events"]),
        })

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print("\n=== Grid (* = 95%-interval van het verschil sluit 0 uit) ===")
    print(table.to_string(index=False))
    table.to_csv(OUT / "grid_summary.csv", index=False)

    a_val = np.asarray(val["a"]).reshape(-1)
    ev = np.asarray(val["reint"]).reshape(-1) == 1
    print(f"\nReferentie artsen: p_act1 = {a_val.mean():.3f}"
          + (f" | p_act1 op event-transities = {a_val[ev].mean():.3f}" if ev.any() else ""))
    print("Let op: bij lage 'agree' wijkt het model sterk af van de data; "
          "FQE-waarden zijn dan minder betrouwbaar.")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main(mode="run"):
    E.check_patient_disjointness()

    train0, norm = load_split("train", penalty=0)
    val, _ = load_split("val", norm, penalty=0)
    val = E.attach_patient_ids(val, "val")

    starts = E.episode_start_indices(val)
    patients = pd.Index(pd.unique(np.asarray(val["pid"])[starts]), name="pid")
    print(f"grid={GRID} | penalties={PENALTIES} | alphas={ALPHAS} | seeds={SEEDS}")
    print(f"val patiënten: {len(patients)} | events val: {int(np.sum(val['reint']))}")

    if mode == "run":
        total = len(SEEDS) * len(PENALTIES) * len(ALPHAS)
        k = 0
        for seed in SEEDS:
            run_baselines(seed, train0, val, patients)
            for p in PENALTIES:
                for alpha in ALPHAS:
                    k += 1
                    t0 = time.time()
                    print(f"\n##### [{k}/{total}] seed={seed} penalty={p} alpha={alpha}")
                    run_cell(p, alpha, seed, norm, train0, val, patients)
                    print(f"      klaar in {(time.time() - t0) / 60:.1f} min")

    summarize(patients, val)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run")