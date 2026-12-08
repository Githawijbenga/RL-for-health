import numpy as np
import pandas as pd
from pathlib import Path

DIR = Path("data/data_final")
KEYS = ["visit_occurrence_id", "step"]
WINDOW = 28            # dagen
ACTION_MIN_H = 12      # actie = 1 als er die dag minstens 12 uur beademd is
ANCHOR = "index_time"  # of "calendar", zie anchor_check()

# herintubatiestraf (testwaarden, niet klinisch onderbouwd)
REINTUB_PENALTY = 0.0   # in VFD-dagen; 0 = huidige reward
REINTUB_MIN_GAP_H = 4   # kortere onderbreking = registratiegat, geen extubatie
REINTUB_MAX_GAP_H = 48  # nieuwe start binnen dit venster telt als herintubatie


# ---------- beademingsuren per dag ----------
def merge_overlaps(periods):
    out = []
    for s, e in sorted(periods):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def hours_per_day(periods, day0, n):
    h = np.zeros(n)
    for s, e in periods:
        for k in range(n):
            a = day0 + pd.Timedelta(days=k)
            b = a + pd.Timedelta(days=1)
            h[k] += max(0.0, (min(e, b) - max(s, a)).total_seconds() / 3600)
    return h


#
def reintubation_days(periods, day0, min_gap_h, max_gap_h):
    """Dagindex (t.o.v. day0) waarop een nieuwe beademingsperiode start
    na een onderbreking van min_gap_h..max_gap_h uur."""
    days = []
    for (_, prev_end), (start, _) in zip(periods, periods[1:]):
        gap_h = (start - prev_end).total_seconds() / 3600
        if min_gap_h <= gap_h <= max_gap_h:
            days.append(int(np.floor((start - day0) / pd.Timedelta(days=1))))
    return days


dev = pd.read_csv("data/Device_exposure_per_visit.csv")
for c in ["device_exposure_start_datetime", "device_exposure_end_datetime"]:
    dev[c] = pd.to_datetime(dev[c], utc=True)
periods_by_visit = {
    v: merge_overlaps(zip(g["device_exposure_start_datetime"],
                          g["device_exposure_end_datetime"]))
    for v, g in dev.groupby("visit_occurrence_id")
}


# ---------- controle: wanneer begint step 0? ----------
def anchor_check(name="train", col="m_3022875_peep_set_", n_visits=500):
    flags = pd.read_csv(DIR / f"{name}_flag.csv").set_index(KEYS)
    st = pd.read_csv(DIR / f"{name}_static.csv").set_index("visit_occurrence_id")
    st["index_time"] = pd.to_datetime(st["index_time"], utc=True)
    vids = list(flags.index.get_level_values(0).unique())[:n_visits]
    for anchor in ["index_time", "calendar"]:
        ok = []
        for vid in vids:
            if vid not in periods_by_visit or vid not in st.index:
                continue
            t0 = st.loc[vid, "index_time"]
            day0 = t0 if anchor == "index_time" else t0.normalize()
            h = hours_per_day(periods_by_visit[vid], day0, WINDOW)
            f = flags.loc[vid, col]
            f = f[(f.index >= 0) & (f.index < WINDOW)]
            ok += list((f.to_numpy() == 0) == (h[f.index.to_numpy()] > 0))
        print(anchor, round(float(np.mean(ok)), 3))


# ---------- transities bouwen ----------
# penalty/min_gap_h/max_gap_h als argumenten, zodat je varianten kunt draaien
# zonder het bestand aan te passen. None = gebruik de constanten bovenaan.
def load_split(name, norm=None, penalty=None, min_gap_h=None, max_gap_h=None):
    penalty = REINTUB_PENALTY if penalty is None else penalty
    min_gap_h = REINTUB_MIN_GAP_H if min_gap_h is None else min_gap_h
    max_gap_h = REINTUB_MAX_GAP_H if max_gap_h is None else max_gap_h

    steps = pd.read_csv(DIR / f"{name}_steps.csv").set_index(KEYS).sort_index()
    flags = pd.read_csv(DIR / f"{name}_flag.csv").set_index(KEYS).reindex(steps.index)
    st = pd.read_csv(DIR / f"{name}_static.csv")
    st["index_time"] = pd.to_datetime(st["index_time"], utc=True)
    st["death_datetime"] = pd.to_datetime(st["death_datetime"], utc=True)
    st = st.set_index("visit_occurrence_id")

    Xv, F = steps.to_numpy(float), flags.to_numpy()
    if norm is None:                                   # alleen op de trainset
        V = np.where(F == 3, np.nan, Xv)               # n.v.t.-nullen tellen niet mee
        mu, sd = np.nanmean(V, 0), np.nanstd(V, 0)
        norm = dict(mu=np.nan_to_num(mu),
                    sd=np.where((sd == 0) | np.isnan(sd), 1.0, sd))
    Z = np.where(F == 3, 0.0, (Xv - norm["mu"]) / norm["sd"])
    I = ((F == 1) | (F == 2)).astype(np.float32)       # ingevuld
    N = (F == 3).astype(np.float32)                    # niet van toepassing
    feat = pd.DataFrame(np.c_[Z, I, N], index=steps.index)

    out = {k: [] for k in ["s", "a", "r", "s2", "done", "vid", "end", "reint"]}  # NIEUW: reint
    n_vis, skipped = 0, 0
    for vid, g in feat.groupby(level=0):
        if vid not in st.index or vid not in periods_by_visit:
            skipped += 1; continue
        s_ = st.loc[vid]
        if s_["death_before_index"] == 1:
            skipped += 1; continue

        g = g.droplevel(0)
        g = g[(g.index >= 0) & (g.index < WINDOW)]
        last = -1
        while (last + 1) in g.index:                   # aaneengesloten vanaf step 0
            last += 1
        if last < 1:
            skipped += 1; continue
        truncated = g.index.max() > last
        g = g.loc[0:last]

        day0 = s_["index_time"] if ANCHOR == "index_time" else s_["index_time"].normalize()
        h = hours_per_day(periods_by_visit[vid], day0, WINDOW)

        died = None
        if s_["died_in_window"] == 1 and pd.notna(s_["death_datetime"]):
            k = int(np.floor((s_["death_datetime"] - day0) / pd.Timedelta(days=1)))
            died = max(k, 0)
            if died <= last:
                last = died
                g = g.loc[0:last]
        if last < 1:
            skipped += 1; continue

        stat = [s_["age"] / 100, s_["gender_male"], s_["gender_female"], s_["gender_unknown"]]
        X = np.c_[g.to_numpy(float), h[:last + 1] / 24, np.arange(last + 1) / WINDOW,
                  np.tile(stat, (last + 1, 1))]

        r = 1 - h[1:last + 1] / 24                     # deel van dag t+1 zonder beademing
        a = (h[1:last + 1] >= ACTION_MIN_H).astype(int)
        done = np.zeros(last, bool); done[-1] = True
        if died is not None:
            r[-1] = -r[:-1].sum()                      # VFD = 0 bij overlijden
        elif truncated:
            done[-1] = False                           # afgebroken door een gat
        else:
            r[-1] += WINDOW - 1 - last                 # na de visit: levend en vrij aangenomen

        # herintubatiestraf, na de overlijden/truncatie-aanpassingen en vóór r / WINDOW
        reint = np.zeros(last, dtype=np.float32)
        for k in reintubation_days(periods_by_visit[vid], day0, min_gap_h, max_gap_h):
            t = k - 1                                  # r[t] hoort bij dag t+1
            if 0 <= t < last:
                reint[t] = 1.0
        r = r - penalty * reint

        end = np.zeros(last, bool); end[-1] = True     # laatste stap van deze visit

        out["s"].append(X[:-1]); out["s2"].append(X[1:])
        out["a"].append(a); out["r"].append(r / WINDOW); out["done"].append(done)
        out["vid"].append(np.full(last, vid)); out["end"].append(end)
        out["reint"].append(reint)                     # NIEUW

    # (n_vis hieronder blijft gelijk aan je oude versie)
        n_vis += 1

    data = {"s": np.vstack(out["s"]), "s2": np.vstack(out["s2"]),
            "a": np.concatenate(out["a"]), "r": np.concatenate(out["r"]),
            "done": np.concatenate(out["done"]),
            "vid": np.concatenate(out["vid"]), "end": np.concatenate(out["end"]),
            "reint": np.concatenate(out["reint"])}     # NIEUW
    print(f"{name}: {len(data['a']):,} transities uit {n_vis:,} visits | "
          f"overgeslagen: {skipped:,} | actie=1: {data['a'].mean():.1%} | "
          f"state-dim: {data['s'].shape[1]} | "
          f"herintubaties: {int(data['reint'].sum()):,} "
          f"(penalty={penalty}, gap={min_gap_h}-{max_gap_h} u)")   # NIEUW
    return data, norm


if __name__ == "__main__":
    anchor_check()

