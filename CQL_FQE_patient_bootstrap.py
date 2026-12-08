"""Evaluate CQL, a copy-forward policy, and an estimated clinician policy with FQE.

Assumptions:
- build_transitions.load_split returns s, s2, a, r, done, vid, end.
- Each visit is one trajectory, and `static.csv` contains visit_occurrence_id,
  person_id, and split.
- Rewards from load_split are normalized by WINDOW=28; REWARD_SCALE restores
  VFD-day units before applying gamma.
- The clinician policy is approximated by a stochastic behavior-cloning model
  trained on TRAIN only. Its FQE estimate is therefore an estimate for the
  learned approximation of clinician behavior, not the exact hidden policy.

Run a small smoke test first by reducing POLICY_SEEDS, CQL_STEPS, FQE_STEPS,
and BC_STEPS. Do not use TEST for model or hyperparameter selection.
"""

from pathlib import Path

import d3rlpy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_transitions import DIR, load_split

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
REWARD_SCALE = 28.0
GAMMA = 0.99
POLICY_SEEDS = [42, 43]
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261208

CQL_STEPS = 50_000
FQE_STEPS = 50_000
BC_STEPS = 20_000
STEPS_PER_EPOCH = 10_000
BATCH_SIZE_CQL = 512
BATCH_SIZE_FQE = 100
BATCH_SIZE_BC = 512
FQE_LEARNING_RATE = 1e-4
BC_LEARNING_RATE = 3e-4
FQE_TARGET_UPDATE_INTERVAL = 100
RUN_TEST = False

DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------
# Metadata: keep patient IDs and verify that partitions are patient-disjoint
# ---------------------------------------------------------------------
def check_patient_disjointness():
    parts = []
    for name in ["train", "val", "test"]:
        path = Path(DIR) / f"{name}_static.csv"
        static = pd.read_csv(path)
        required = {"visit_occurrence_id", "person_id"}
        missing = required.difference(static.columns)
        if missing:
            raise KeyError(f"{path} is missing columns: {sorted(missing)}")
        part = static[["visit_occurrence_id", "person_id"]].copy()
        part["partition"] = name
        parts.append(part)

    all_static = pd.concat(parts, ignore_index=True)
    if all_static["person_id"].isna().any():
        raise ValueError("Missing person_id values in static tables.")

    n_partitions = all_static.groupby("person_id")["partition"].nunique()
    leaked = n_partitions[n_partitions > 1]
    if len(leaked):
        raise ValueError(
            f"Patient leakage: {len(leaked)} person_id values occur in multiple "
            "partitions. Rebuild the split by person_id before FQE/bootstrap."
        )

    print(
        "Patient-disjoint split check passed | patients by partition:",
        all_static.drop_duplicates("person_id").groupby("partition")["person_id"]
        .nunique().to_dict(),
    )


def attach_patient_ids(data, split_name):
    """Map each transition's visit ID to its patient ID using the static table."""
    static = pd.read_csv(Path(DIR) / f"{split_name}_static.csv")
    visit_to_person = static.set_index(
        static["visit_occurrence_id"].astype(str)
    )["person_id"]

    visit_ids = pd.Series(np.asarray(data["vid"]).astype(str))
    patient_ids = visit_ids.map(visit_to_person)
    if patient_ids.isna().any():
        missing = visit_ids[patient_ids.isna()].unique()[:5].tolist()
        raise ValueError(f"Could not map some visit IDs to person_id: {missing}")

    data["pid"] = patient_ids.to_numpy()
    return data


# ---------------------------------------------------------------------
# d3rlpy dataset and action policies
# ---------------------------------------------------------------------
def to_mdp(data):
    return d3rlpy.dataset.MDPDataset(
        observations=np.asarray(data["s"], dtype=np.float32),
        actions=np.asarray(data["a"], dtype=np.int64),
        rewards=(np.asarray(data["r"], dtype=np.float32) * REWARD_SCALE),
        terminals=np.asarray(data["done"], dtype=bool),
        timeouts=(np.asarray(data["end"], dtype=bool)
                  & ~np.asarray(data["done"], dtype=bool)),
        action_space=d3rlpy.constants.ActionSpace.DISCRETE,
        action_size=2,
    )


def copy_action(obs):
    """Copy-forward policy: continue yesterday's ventilation status."""
    obs = np.asarray(obs, dtype=np.float32)
    # Feature 144 is yesterday/current-day ventilation hours divided by 24;
    # 0.5 corresponds to 12 hours.
    return (obs[:, 144] >= 0.5).astype(np.int64)


def deterministic_policy_probs(action_fn):
    """Wrap an action function as one-hot probabilities for actions 0 and 1."""
    def probs(obs):
        actions = np.asarray(action_fn(obs), dtype=np.int64).reshape(-1)
        out = np.zeros((len(actions), 2), dtype=np.float32)
        out[np.arange(len(actions)), actions] = 1.0
        return out
    return probs


class PolicyNet(nn.Module):
    """Two-action MLP used for behavior cloning and FQE."""
    def __init__(self, state_dim, action_size=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_size),
        )

    def forward(self, x):
        return self.net(x)


def fit_clinician_behavior_policy(train, seed):
    """Fit a stochastic clinician behavior policy on TRAIN transitions only."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    states = np.asarray(train["s"], dtype=np.float32)
    actions = np.asarray(train["a"], dtype=np.int64).reshape(-1)
    if len(states) == 0:
        raise ValueError("No training transitions for clinician behavior cloning.")

    model = PolicyNet(states.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=BC_LEARNING_RATE)
    model.train()

    for step in range(1, BC_STEPS + 1):
        idx = rng.integers(0, len(states), size=BATCH_SIZE_BC)
        x = torch.as_tensor(states[idx], dtype=torch.float32, device=DEVICE)
        y = torch.as_tensor(actions[idx], dtype=torch.long, device=DEVICE)
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % STEPS_PER_EPOCH == 0:
            print(f"BC clinician seed={seed}: step {step}/{BC_STEPS}, loss={loss.item():.4f}")

    model.eval()

    def clinician_probs(obs):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=DEVICE)
        with torch.no_grad():
            p = torch.softmax(model(x), dim=1).cpu().numpy()
        return p.astype(np.float32)

    return model, clinician_probs


# ---------------------------------------------------------------------
# Fitted Q Evaluation
# ---------------------------------------------------------------------
class FQEQNetwork(nn.Module):
    def __init__(self, state_dim, action_size=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_size),
        )

    def forward(self, x):
        return self.net(x)


def validate_probs(probs, n):
    probs = np.asarray(probs, dtype=np.float32)
    if probs.shape != (n, 2):
        raise ValueError(f"Expected policy probabilities of shape {(n, 2)}, got {probs.shape}.")
    if not np.isfinite(probs).all() or (probs < -1e-6).any():
        raise ValueError("Policy returned invalid probabilities.")
    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError("Policy probabilities must sum to 1 for every state.")
    return probs


def fit_fqe(train, policy_probs_fn, label, seed, rewards=None):
    """Train FQE for a fixed stochastic or deterministic policy."""
    required = {"s", "a", "r", "s2", "done"}
    missing = required.difference(train.keys())
    if missing:
        raise KeyError(f"FQE train data missing fields: {sorted(missing)}")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    states = np.asarray(train["s"], dtype=np.float32)
    next_states = np.asarray(train["s2"], dtype=np.float32)
    actions = np.asarray(train["a"], dtype=np.int64).reshape(-1)
    if rewards is None:
        rewards = np.asarray(train["r"], dtype=np.float32).reshape(-1) * REWARD_SCALE
    else:
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
    terminals = np.asarray(train["done"], dtype=np.float32).reshape(-1)
    n = len(states)
    if n == 0:
        raise ValueError("No training transitions for FQE.")

    q = FQEQNetwork(states.shape[1]).to(DEVICE)
    q_target = FQEQNetwork(states.shape[1]).to(DEVICE)
    q_target.load_state_dict(q.state_dict())
    q_target.eval()
    optimizer = torch.optim.Adam(q.parameters(), lr=FQE_LEARNING_RATE)
    loss_fn = nn.MSELoss()

    for step in range(1, FQE_STEPS + 1):
        idx = rng.integers(0, n, size=BATCH_SIZE_FQE)
        s = torch.as_tensor(states[idx], dtype=torch.float32, device=DEVICE)
        a = torch.as_tensor(actions[idx], dtype=torch.long, device=DEVICE)
        r = torch.as_tensor(rewards[idx], dtype=torch.float32, device=DEVICE)
        s2_np = next_states[idx]
        s2 = torch.as_tensor(s2_np, dtype=torch.float32, device=DEVICE)
        done = torch.as_tensor(terminals[idx], dtype=torch.float32, device=DEVICE)

        with torch.no_grad():
            p_np = validate_probs(policy_probs_fn(s2_np), len(idx))
            p = torch.as_tensor(p_np, dtype=torch.float32, device=DEVICE)
            # Stochastic policy target: sum_a pi(a|s') Q_target(s', a).
            q_next = (q_target(s2) * p).sum(dim=1)
            target = r + GAMMA * (1.0 - done) * q_next

        q_sa = q(s).gather(1, a[:, None]).squeeze(1)
        loss = loss_fn(q_sa, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % FQE_TARGET_UPDATE_INTERVAL == 0:
            q_target.load_state_dict(q.state_dict())

        if step % STEPS_PER_EPOCH == 0:
            print(f"FQE {label} seed={seed}: step {step}/{FQE_STEPS}, loss={loss.item():.4f}")

    return q.eval()


# ---------------------------------------------------------------------
# Initial states, patient-level values, and discounted observed benchmark
# ---------------------------------------------------------------------
def episode_start_indices(data):
    """Find first transition in each contiguous visit trajectory."""
    vids = np.asarray(data["vid"]).astype(str)
    if len(vids) == 0:
        raise ValueError("No transitions in evaluation data.")
    starts = np.r_[0, np.flatnonzero(vids[1:] != vids[:-1]) + 1]
    # Ensure each visit appears in only one contiguous block.
    if len(np.unique(vids)) != len(starts):
        raise ValueError("A visit appears in multiple non-contiguous blocks; check ordering.")
    return starts


def values_by_patient(q, policy_probs_fn, data):
    starts = episode_start_indices(data)
    initial_states = np.asarray(data["s"], dtype=np.float32)[starts]
    initial_pids = np.asarray(data["pid"])[starts]
    initial_vids = np.asarray(data["vid"])[starts]

    with torch.no_grad():
        x = torch.as_tensor(initial_states, dtype=torch.float32, device=DEVICE)
        q_all = q(x).cpu().numpy()
    probs = validate_probs(policy_probs_fn(initial_states), len(starts))
    values = (q_all * probs).sum(axis=1)

    per_visit = pd.DataFrame({"pid": initial_pids, "vid": initial_vids, "value": values})
    # Equal patient weighting: average a patient's visits before patient bootstrap.
    return per_visit.groupby("pid")["value"].mean()


def observed_discounted_clinician_return(data):
    """Realized discounted return from clinician actions on held-out trajectories."""
    starts = episode_start_indices(data)
    ends = np.r_[starts[1:], len(data["r"])]
    pids = np.asarray(data["pid"])
    rewards = np.asarray(data["r"], dtype=np.float64) * REWARD_SCALE
    pids_at_start = pids[starts]

    returns = []
    for lo, hi in zip(starts, ends):
        r = rewards[lo:hi]
        returns.append(float(np.sum((GAMMA ** np.arange(len(r))) * r)))

    per_visit = pd.DataFrame({"pid": pids_at_start, "return": returns})
    return per_visit.groupby("pid")["return"].mean()


def bootstrap_summary(value_cube, policy_names, patient_ids, n_boot=N_BOOTSTRAP):
    """Nested bootstrap over patient clusters and training/FQE seeds.

    value_cube has shape [n_seeds, n_patients, n_policies]. The same sampled
    patients and seeds are used for all policies, giving paired differences.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_seeds, n_patients, n_policies = value_cube.shape
    if np.isnan(value_cube).any():
        raise ValueError("Missing patient-policy values; cannot bootstrap paired estimates.")

    point = value_cube.mean(axis=(0, 1))
    draws = np.empty((n_boot, n_policies), dtype=np.float64)
    for b in range(n_boot):
        seed_idx = rng.integers(0, n_seeds, size=n_seeds)
        patient_idx = rng.integers(0, n_patients, size=n_patients)
        sample = value_cube[seed_idx][:, patient_idx, :]
        draws[b] = sample.mean(axis=(0, 1))

    print("\nNested bootstrap: point estimate [95% percentile CI]")
    for j, name in enumerate(policy_names):
        lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
        print(f"{name:24s}: {point[j]:.3f} [{lo:.3f}, {hi:.3f}]")

    base_index = policy_names.index("CQL")
    for j, name in enumerate(policy_names):
        if j == base_index:
            continue
        diff_point = point[base_index] - point[j]
        diff_draws = draws[:, base_index] - draws[:, j]
        lo, hi = np.quantile(diff_draws, [0.025, 0.975])
        print(f"CQL - {name:17s}: {diff_point:.3f} [{lo:.3f}, {hi:.3f}]")

    return point, draws


# ---------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------
def main():
    check_patient_disjointness()

    train, norm = load_split("train")
    val, _ = load_split("val", norm)
    train = attach_patient_ids(train, "train")
    val = attach_patient_ids(val, "val")

    train_ds = to_mdp(train)
    val_ds = to_mdp(val)
    print("episodes train/val:", len(train_ds.episodes), len(val_ds.episodes))

    # Fixed held-out initial states and patient IDs shared by every policy.
    val_starts = episode_start_indices(val)
    val_patient_ids = np.asarray(val["pid"])[val_starts]
    unique_patients = pd.Index(pd.unique(val_patient_ids), name="pid")
    policy_names = ["CQL", "copy-forward", "clinician-BC"]
    value_cube = np.full((len(POLICY_SEEDS), len(unique_patients), len(policy_names)), np.nan)

    observed = observed_discounted_clinician_return(val).reindex(unique_patients)
    print("\nObserved clinician discounted return (same gamma/reward scale):")
    print(f"Patient-weighted mean: {observed.mean():.3f}")

    for seed_i, seed in enumerate(POLICY_SEEDS):
        print(f"\n================ POLICY SEED {seed} ================")
        d3rlpy.seed(seed)

        cql = d3rlpy.algos.DiscreteCQLConfig(
            batch_size=BATCH_SIZE_CQL,
            gamma=GAMMA,
            learning_rate=3e-4,
            alpha=1.0,
            target_update_interval=1000,
        ).create()
        cql.fit(
            train_ds,
            n_steps=CQL_STEPS,
            n_steps_per_epoch=STEPS_PER_EPOCH,
        )

        def cql_actions(obs):
            obs = np.asarray(obs, dtype=np.float32)
            return cql.predict(obs).reshape(-1).astype(np.int64)

        cql_probs = deterministic_policy_probs(cql_actions)
        copy_probs = deterministic_policy_probs(copy_action)
        _, clinician_probs = fit_clinician_behavior_policy(train, seed)

        # Report imitation agreement only as a diagnostic, not as an outcome metric.
        val_actions = np.asarray(val["a"], dtype=np.int64).reshape(-1)
        bc_val_pred = np.argmax(clinician_probs(val["s"]), axis=1)
        cql_val_pred = cql_actions(val["s"])
        print("Validation action match | CQL:", round(float((cql_val_pred == val_actions).mean()), 3),
              "| clinician-BC:", round(float((bc_val_pred == val_actions).mean()), 3))

        policies = [cql_probs, copy_probs, clinician_probs]
        for j, (policy_name, probs_fn) in enumerate(zip(policy_names, policies)):
            q = fit_fqe(train, probs_fn, policy_name, seed)
            patient_values = values_by_patient(q, probs_fn, val).reindex(unique_patients)
            if patient_values.isna().any():
                raise ValueError(f"Missing values for some validation patients: {policy_name}")
            value_cube[seed_i, :, j] = patient_values.to_numpy(dtype=np.float64)

    bootstrap_summary(value_cube, policy_names, unique_patients)

    print("\nInterpretation reminders:")
    print("- FQE estimates for clinician-BC are for a learned approximation of clinician behavior.")
    print("- The observed discounted clinician return is a held-out factual benchmark, not a counterfactual estimate for CQL.")
    print("- The test set should remain untouched until the analysis choices are fixed.")


if __name__ == "__main__":
    main()
