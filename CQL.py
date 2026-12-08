import numpy as np
import pandas as pd
import d3rlpy
import torch
import torch.nn as nn

from build_transitions import load_split

SEED = 42
REWARD_SCALE = 28.0      # r is gedeeld door WINDOW; zet dit terug naar dagen VFD
GAMMA = 0.99
N_STEPS = 50_000
STEPS_PER_EPOCH = 10_000
RUN_TEST = False         # zet pas op True als alles vaststaat

# FQE-instellingen: afgestemd op de DiscreteFQE-instellingen uit de eerdere run
FQE_BATCH_SIZE = 100
FQE_LEARNING_RATE = 1e-4
FQE_TARGET_UPDATE_INTERVAL = 100


def to_mdp(d):
    """Transities -> d3rlpy-dataset met episodes (één visit = één episode)."""
    return d3rlpy.dataset.MDPDataset(
        observations=d["s"].astype(np.float32),
        actions=d["a"].astype(np.int64),
        rewards=(d["r"] * REWARD_SCALE).astype(np.float32),
        terminals=d["done"],
        timeouts=d["end"] & ~d["done"],
        action_space=d3rlpy.constants.ActionSpace.DISCRETE,
        action_size=2,
    )


def evaluators(ds):
    ep = ds.episodes
    return {
        "action_match": d3rlpy.metrics.DiscreteActionMatchEvaluator(episodes=ep),
        "td_error": d3rlpy.metrics.TDErrorEvaluator(episodes=ep),
        "initial_value": d3rlpy.metrics.InitialStateValueEstimationEvaluator(episodes=ep),
    }


# CQL-training in een eigen functie, zodat main en de sweep dezelfde
# hyperparameters gebruiken
def train_cql(train_ds, val_ds):
    cql = d3rlpy.algos.DiscreteCQLConfig(
        batch_size=512,
        gamma=GAMMA,
        learning_rate=3e-4,
        alpha=1.0,
        target_update_interval=1000,
    ).create()
    cql.fit(
        train_ds,
        n_steps=N_STEPS,
        n_steps_per_epoch=STEPS_PER_EPOCH,
        evaluators=evaluators(val_ds),
    )
    return cql


def copy_policy(obs):
    """Voorspel dezelfde beademingsstatus als op de huidige dag."""
    obs = np.asarray(obs, dtype=np.float32)
    # Kolom 144 is uren beademing vandaag gedeeld door 24.
    # 0.5 komt dus overeen met 12 uur.
    return (obs[:, 144] >= 0.5).astype(np.int64)


class FQEQNetwork(nn.Module):
    """Klein Q-netwerk voor fitted Q evaluation van discrete acties."""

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


# optionele parameter rewards
def fit_fqe(train, policy_fn, label, rewards=None):
    """Train FQE voor één vaste policy met traintransities.

    policy_fn neemt een NumPy-batch toestanden en geeft actie 0 of 1 terug.
    De target gebruikt steeds de actie die die policy in de volgende toestand kiest.

    rewards: optioneel eigen rewardvector (al geschaald, lengte = aantal transities).
    Standaard wordt train["r"] * REWARD_SCALE gebruikt.
    """
    required = {"s", "a", "r", "s2", "done"}
    missing = required.difference(train.keys())
    if missing:
        raise KeyError(
            f"Voor FQE ontbreken deze velden in load_split('train'): {sorted(missing)}. "
            "De transities moeten ook de volgende toestand s2 bevatten."
        )

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cpu")

    states = np.asarray(train["s"], dtype=np.float32)
    next_states = np.asarray(train["s2"], dtype=np.float32)
    actions = np.asarray(train["a"], dtype=np.int64).reshape(-1)
    # eigen reward of standaard de reward uit de data
    if rewards is None:
        rewards = np.asarray(train["r"], dtype=np.float32).reshape(-1) * REWARD_SCALE
    else:
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
    terminals = np.asarray(train["done"], dtype=np.float32).reshape(-1)

    n = len(states)
    if n == 0:
        raise ValueError("De trainset bevat geen transities voor FQE.")
    if len(rewards) != n:  # NIEUW
        raise ValueError(f"rewards heeft lengte {len(rewards)}, verwacht {n}.")

    q = FQEQNetwork(states.shape[1]).to(device)
    q_target = FQEQNetwork(states.shape[1]).to(device)
    q_target.load_state_dict(q.state_dict())
    q_target.eval()
    optimizer = torch.optim.Adam(q.parameters(), lr=FQE_LEARNING_RATE)
    loss_fn = nn.MSELoss()

    for step in range(1, N_STEPS + 1):
        idx = rng.integers(0, n, size=FQE_BATCH_SIZE)

        s = torch.from_numpy(states[idx]).to(device)
        a = torch.from_numpy(actions[idx]).long().to(device)
        r = torch.from_numpy(rewards[idx]).to(device)
        s2 = torch.from_numpy(next_states[idx]).to(device)
        done = torch.from_numpy(terminals[idx]).to(device)

        # FQE-target voor de opgegeven policy, niet voor de artsenacties.
        with torch.no_grad():
            a2_np = np.asarray(policy_fn(s2.cpu().numpy()), dtype=np.int64).reshape(-1)
            a2 = torch.from_numpy(a2_np).long().to(device)
            q_next = q_target(s2).gather(1, a2[:, None]).squeeze(1)
            target = r + GAMMA * (1.0 - done) * q_next

        q_sa = q(s).gather(1, a[:, None]).squeeze(1)
        loss = loss_fn(q_sa, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % FQE_TARGET_UPDATE_INTERVAL == 0:
            q_target.load_state_dict(q.state_dict())

        if step % STEPS_PER_EPOCH == 0:
            print(f"FQE {label}: step {step}/{N_STEPS}, loss={loss.item():.4f}")

    return q.eval()


def initial_states(data):
    """Haal de eerste toestand van iedere visit uit de samengevoegde transities."""
    ends = np.asarray(data["end"]).reshape(-1).astype(bool)
    terminals = np.asarray(data["done"]).reshape(-1).astype(bool)
    boundaries = ends | terminals
    if len(boundaries) == 0:
        raise ValueError("Geen transities gevonden bij het bepalen van beginstates.")

    # Een visit begint na een eindmarkering óf een terminale transitie.
    starts = np.r_[0, np.flatnonzero(boundaries[:-1]) + 1]
    return np.asarray(data["s"], dtype=np.float32)[starts]


def estimate_fqe_value(q, policy_fn, data):
    """Gemiddelde Q-waarde van de policy op de eerste state van elke visit."""
    starts = initial_states(data)
    actions = np.asarray(policy_fn(starts), dtype=np.int64).reshape(-1)

    with torch.no_grad():
        s = torch.from_numpy(starts).float()
        a = torch.from_numpy(actions).long()
        values = q(s).gather(1, a[:, None]).squeeze(1)

    return float(values.mean().item())


def analyse(name, cql, fqe_cql, fqe_copy, cql_policy, data, ds):
    """Analyseer actiematch en vergelijk FQE-waarden met dezelfde custom FQE."""
    s = data["s"].astype(np.float32)
    a = data["a"].reshape(-1)
    pi = cql.predict(s).reshape(-1).astype(np.int64)

    print(f"\n=== {name} ===")
    print("agree (model = arts):", round(float((pi == a).mean()), 3))

    prev = (data["s"][:, 144] >= 0.5).astype(int)
    print("zelfde als gisteren:", round(float((prev == a).mean()), 3))
    print("p_act1 model / arts:", round(float(pi.mean()), 3), "/", round(float(a.mean()), 3))

    print(pd.crosstab(a, pi, rownames=["arts"], colnames=["model"], normalize=True).round(3))

    day = np.round(data["s"][:, 145] * 28).astype(int)
    disagreement = pi != a
    tab = pd.DataFrame({
        "n": pd.Series(disagreement).groupby(day).size(),
        "afwijking": pd.Series(disagreement).groupby(day).mean().round(2),
    })
    print("afwijking per dag:\n", tab.to_string())

    real = np.mean([ep.compute_return() for ep in ds.episodes])
    cql_value = estimate_fqe_value(fqe_cql, cql_policy, data)
    copy_value = estimate_fqe_value(fqe_copy, copy_policy, data)
    print(f"gerealiseerde VFD arts (ongedisconteerd): {real:.2f}")
    print(
        f"FQE discounted return (gamma={GAMMA}) — "
        f"CQL: {cql_value:.2f} | kopieerregel: {copy_value:.2f}"
    )
    print("Let op: de ongedisconteerde VFD is niet rechtstreeks vergelijkbaar met de FQE-waarden.")


if __name__ == "__main__":
    d3rlpy.seed(SEED)

    train, norm = load_split("train")
    val, _ = load_split("val", norm)
    test, _ = load_split("test", norm)

    train_ds, val_ds, test_ds = to_mdp(train), to_mdp(val), to_mdp(test)
    print("episodes train/val/test:",
          len(train_ds.episodes), len(val_ds.episodes), len(test_ds.episodes))

    # 1. CQL trainen op train, volgen op val
    cql = train_cql(train_ds, val_ds)  # via train_cql()
    cql.save("cql_model.d3")

    def cql_policy(obs):
        obs = np.asarray(obs, dtype=np.float32)
        return cql.predict(obs).reshape(-1).astype(np.int64)

    # 2. Train dezelfde custom FQE-methode apart voor beide policies.
    #    Zo vergelijken we CQL en de kopieerregel op dezelfde manier.
    fqe_cql = fit_fqe(train, cql_policy, "CQL")
    fqe_copy = fit_fqe(train, copy_policy, "kopieerregel")

    # 3. Analyse op validatie
    analyse("val", cql, fqe_cql, fqe_copy, cql_policy, val, val_ds)

    # 4. Test: pas aan het eind
    if RUN_TEST:
        analyse("test", cql, fqe_cql, fqe_copy, cql_policy, test, test_ds)