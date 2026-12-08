import json
from pathlib import Path

import numpy as np
import d3rlpy

import CQL as C
from build_transitions import load_split, WINDOW

PENALTIES = [0, 2, 3, 5, 8]          # in VFD-dagen
OUT = Path("results/penalty_sweep"); OUT.mkdir(parents=True, exist_ok=True)


def make_policy(model):
    def policy(obs):
        return model.predict(np.asarray(obs, dtype=np.float32)).reshape(-1).astype(np.int64)
    return policy


def clean_vfd_reward(data, p):
    """Reward zonder straf, in dagen VFD (zoals REWARD_SCALE in cql.py)."""
    return (data["r"] + p * data["reint"] / WINDOW) * C.REWARD_SCALE


# kopieerregel is onafhankelijk van de penalty: één keer trainen op de zuivere VFD-reward
train0, norm = load_split("train", penalty=0)
val0, _ = load_split("val", norm, penalty=0)
fqe_copy = C.fit_fqe(train0, C.copy_policy, "copy", rewards=clean_vfd_reward(train0, 0))
copy_value = C.estimate_fqe_value(fqe_copy, C.copy_policy, val0)

results = {}
for p in PENALTIES:
    print(f"\n=== penalty {p} ===")
    train, _ = load_split("train", norm, penalty=p)
    val, _ = load_split("val", norm, penalty=p)
    train_ds, val_ds = C.to_mdp(train), C.to_mdp(val)

    d3rlpy.seed(C.SEED)
    model = C.train_cql(train_ds, val_ds)
    model.save(str(OUT / f"cql_pen{p}.d3"))
    policy = make_policy(model)

    fqe_vfd = C.fit_fqe(train, policy, f"VFD p={p}", rewards=clean_vfd_reward(train, p))
    fqe_reint = C.fit_fqe(train, policy, f"reint p={p}", rewards=train["reint"])

    pi = policy(val["s"])
    results[p] = {
        "penalty": p,
        "fqe_vfd": C.estimate_fqe_value(fqe_vfd, policy, val),
        "fqe_reint": C.estimate_fqe_value(fqe_reint, policy, val),
        "fqe_vfd_copy": copy_value,
        "p_act1_model": float(pi.mean()),
        "p_act1_arts": float(val["a"].mean()),
        "agree_arts": float((pi == val["a"]).mean()),
        "events_train": int(train["reint"].sum()),
    }
    (OUT / f"pen{p}.json").write_text(json.dumps(results[p], indent=2))

(OUT / "summary.json").write_text(json.dumps(results, indent=2))
print("\npenalty | fqe_vfd | fqe_reint | p_act1 model/arts | agree")
for p, m in results.items():
    print(f"{p:>7} | {m['fqe_vfd']:.2f} | {m['fqe_reint']:.3f} | "
          f"{m['p_act1_model']:.3f}/{m['p_act1_arts']:.3f} | {m['agree_arts']:.3f}")