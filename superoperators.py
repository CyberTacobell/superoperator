import csv
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

PALETTE = [
    "#2563EB", "#16A34A", "#EA580C", "#7C3AED", "#DC2626",
    "#0891B2", "#CA8A04", "#DB2777", "#4F46E5", "#334155",
]


def cluster(uses):
    target = [u for u in uses if len(u[1]) > 1] or uses
    parent = list(range(len(target)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(target)):
        for j in range(i + 1, len(target)):
            if (target[i][1] & target[j][1]) or abs(target[i][0] - target[j][0]) == 1:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    groups = defaultdict(list)
    for i, u in enumerate(target):
        groups[find(i)].append(u)
    return [max(g, key=lambda x: x[2]) for g in groups.values()]


def load_handlers(csv_path):
    by_fbh = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as fp:
        for r in csv.DictReader(fp):
            if r.get("kind", "handler") != "handler":
                continue
            by_fbh[(r.get("func", "0"), int(r["block"]), r["handler_rva"])].append(r["source_rva"])

    h_by_f = defaultdict(lambda: defaultdict(list))
    f_max_usrc = Counter()
    h_minmax = {}
    for (fn, blk, h), srcs in by_fbh.items():
        us = frozenset(srcs)
        if len(us) > f_max_usrc[fn]:
            f_max_usrc[fn] = len(us)
        h_by_f[h][fn].append((blk, us, len(srcs)))
        s_ints = [int(s, 16) for s in us]
        lo, hi_s = min(s_ints), max(s_ints)
        if h not in h_minmax:
            h_minmax[h] = [lo, hi_s]
        else:
            if lo < h_minmax[h][0]:
                h_minmax[h][0] = lo
            if hi_s > h_minmax[h][1]:
                h_minmax[h][1] = hi_s

    rvas = sorted(int(h, 16) for h in h_by_f)
    next_rva = {r: (rvas[i + 1] if i + 1 < len(rvas) else None) for i, r in enumerate(rvas)}
    all_gaps = [next_rva[r] - r for r in rvas if next_rva[r] is not None]
    med_gap = float(np.median(all_gaps)) if all_gaps else 0.0
    max_us_vals = list(f_max_usrc.values())
    noisy_thr = max(150.0, 3.0 * float(np.percentile(max_us_vals, 98))) if max_us_vals else 150.0
    noisy = {fn for fn, u in f_max_usrc.items() if u >= noisy_thr}

    valid = []
    for h, by_f in sorted(h_by_f.items()):
        hi = int(h, 16)
        lo_s, hi_s = h_minmax[h]
        nxt = next_rva[hi]
        if lo_s < hi or (nxt is not None and hi_s >= nxt):
            continue
        if med_gap > 0 and lo_s == hi_s and (lo_s - hi) > med_gap:
            continue
        non_single = {fn for fn, fus in by_f.items() if any(u[2] > 1 or fn in noisy for u in fus)}
        if non_single and all(fn in noisy for fn in non_single) and len(non_single) >= 2:
            continue
        span_u = [u for fn, fus in by_f.items() if fn not in noisy for u in fus] or [
            u for fus in by_f.values() for u in fus
        ]
        span = max(int(s, 16) for u in span_u for s in u[1]) - hi
        gap = (nxt - hi) if nxt is not None else None
        valid.append((h, by_f, gap, span))

    max_span = max((v[3] for v in valid), default=1)
    xs, ys, ks, clean_lists = [], [], [], []
    for _, by_f, gap, span in valid:
        sz = gap if (gap is not None and gap <= max_span * 1.15) else span
        dedup, seen = [], set()
        for fn, fus in by_f.items():
            for u in cluster(fus):
                if len(u[1]) >= 2:
                    if u[1] in seen:
                        continue
                    seen.add(u[1])
                dedup.append((fn, u[1], u[2]))
        nf = len(by_f)
        seen_f = set()
        for _, fus in sorted(by_f.items()):
            fs = frozenset().union(*(u[1] for u in fus))
            if len(fs) >= 2:
                if fs in seen_f:
                    nf -= 1
                else:
                    seen_f.add(fs)
        nn = [u for u in dedup if u[0] not in noisy] or dedup
        clean = [u for u in nn if u[2] == len(u[1])]
        med_s = float(np.median([len(u[1]) for u in nn]))
        med_c = float(np.median([len(u[1]) for u in clean])) if clean else med_s
        xs.append(max(1.0, med_c))
        ys.append(max(0.1, sz / 1024.0))
        ks.append(max(1, nf))
        clean_lists.append([len(u[1]) for u in (clean or nn)])

    return np.array(xs), np.array(ys), np.array(ks, dtype=int), clean_lists


def infer_classes(xs, ys, ks, clean_lists, max_k=16):
    n = len(xs)
    lx = np.log(np.maximum(xs, 1.0))
    ly = np.log(np.maximum(ys, 0.1))
    k_max = int(ks.max())
    c_limit = max(int(k_max * 1.6) + 5, 4)

    log_comb = np.full((c_limit + 1, k_max + 1), -1e9)
    for c in range(1, c_limit + 1):
        for kv in range(1, min(c, k_max) + 1):
            log_comb[c, kv] = math.lgamma(c + 1) - math.lgamma(kv + 1) - math.lgamma(c - kv + 1)

    p_grid = np.linspace(0.05, 0.995, 100)
    log_p = np.log(p_grid)
    log_1mp = np.log(1.0 - p_grid)
    ks_idx = np.arange(1, k_max + 1)

    def zt_log_pmf(c_val, p_val):
        out = np.full(n, -12.0)
        mask = ks <= c_val
        if c_val == 1:
            out[mask] = 0.0
            return out
        kv = ks[mask]
        denom = math.log(max(1.0 - (1.0 - p_val) ** c_val, 1e-15))
        out[mask] = log_comb[c_val, kv] + kv * math.log(p_val) + (c_val - kv) * math.log(1.0 - p_val) - denom
        return out

    def fit_cp(w, p_floor):
        w_eff = np.where(w >= 0.35, w, 0.0)
        if w_eff.sum() < 1.0:
            w_eff = w
        hist = np.bincount(ks, weights=w_eff, minlength=k_max + 1)
        nz = np.where(hist >= 0.5)[0]
        k_hi = int(nz[-1]) if len(nz) else 1
        c_hi = min(c_limit, max(k_hi + 4, int(k_hi * 1.4)))
        pm = p_grid >= p_floor
        pg, lp, l1p = p_grid[pm], log_p[pm], log_1mp[pm]

        best_ll, best_c, best_p = -1e18, 1, 0.995
        for c_val in range(1, c_hi + 1):
            over_w = float(hist[c_val + 1 :].sum()) if c_val < k_max else 0.0
            if c_val == 1:
                ll = -12.0 * over_w
                if ll > best_ll:
                    best_ll, best_c, best_p = ll, 1, 0.995
                continue
            vk = ks_idx[: min(c_val, k_max)]
            wk = hist[1 : min(c_val, k_max) + 1]
            sw = float(wk.sum())
            if sw < 1e-9:
                continue
            log_d = np.log(np.maximum(1.0 - (1.0 - pg) ** c_val, 1e-15))
            lls = (
                float(np.dot(wk, log_comb[c_val, 1 : len(vk) + 1]))
                + float(np.dot(wk, vk)) * lp
                + float(np.dot(wk, c_val - vk)) * l1p
                - sw * log_d
                - 12.0 * over_w
                - 0.5 * math.log(max(sw, 2.0))
            )
            idx = int(np.argmax(lls))
            if lls[idx] > best_ll:
                best_ll, best_c, best_p = float(lls[idx]), c_val, float(pg[idx])
        return best_c, best_p

    def make_inits(k_cnt, prev_best):
        if k_cnt == 1:
            return [np.zeros(n, dtype=int)]
        inits = []
        gx = np.linspace(float(np.percentile(lx, 1)), float(np.percentile(lx, 99)), k_cnt)
        inits.append(np.argmin(np.abs(lx[:, None] - gx[None, :]), axis=1))
        gy = np.linspace(float(np.percentile(ly, 1)), float(np.percentile(ly, 99)), k_cnt)
        inits.append(np.argmin(np.abs(ly[:, None] - gy[None, :]), axis=1))
        diag = (ly - ly.mean()) / max(float(ly.std()), 1e-6) - (lx - lx.mean()) / max(float(lx.std()), 1e-6)
        gd = np.linspace(float(np.percentile(diag, 1)), float(np.percentile(diag, 99)), k_cnt)
        inits.append(np.argmin(np.abs(diag[:, None] - gd[None, :]), axis=1))
        if prev_best is not None:
            pl = prev_best["labels"]
            pk = prev_best["k"]
            for c in range(pk):
                idx = np.where(pl == c)[0]
                if len(idx) < 6:
                    continue
                med_y = float(np.median(ly[idx]))
                a = pl.copy()
                a[idx[ly[idx] < med_y]] = pk
                if (a == pk).sum() >= 3 and (a == c).sum() >= 3:
                    inits.append(a)
        return inits

    def fit_em(k_cnt, init_assign):
        resp = np.full((n, k_cnt), 0.05 / max(k_cnt - 1, 1))
        resp[np.arange(n), init_assign] = 0.95 if k_cnt > 1 else 1.0
        mu_x, sd_x = np.zeros(k_cnt), np.full(k_cnt, 0.40)
        mu_y, sd_y = np.zeros(k_cnt), np.full(k_cnt, 0.25)
        cs, ps = np.ones(k_cnt, dtype=int), np.full(k_cnt, 0.8)
        prev_ll = -1e18

        for _ in range(60):
            nk = resp.sum(axis=0) + 1e-9
            pi = nk / n
            for c in range(k_cnt):
                w = resp[:, c]
                mu_x[c] = float(np.dot(w, lx) / nk[c])
                mu_y[c] = float(np.dot(w, ly) / nk[c])
                sd_x[c] = max(0.35, math.sqrt(float(np.dot(w, (lx - mu_x[c]) ** 2) / nk[c])))
                sd_y[c] = max(0.14, math.sqrt(float(np.dot(w, (ly - mu_y[c]) ** 2) / nk[c])))
            ord_c = np.argsort(mu_x)
            p_floor = 0.05
            for idx_o, c in enumerate(ord_c):
                cs[c], ps[c] = fit_cp(resp[:, c], p_floor)
                if idx_o == 0 and cs[c] > 1:
                    p_floor = max(0.05, 0.6 * ps[c])

            log_r = np.zeros((n, k_cnt))
            for c in range(k_cnt):
                lp_x = -0.5 * ((lx - mu_x[c]) / sd_x[c]) ** 2 - math.log(sd_x[c] * math.sqrt(2 * math.pi))
                lp_y = -0.5 * ((ly - mu_y[c]) / sd_y[c]) ** 2 - math.log(sd_y[c] * math.sqrt(2 * math.pi))
                log_r[:, c] = math.log(max(pi[c], 1e-12)) + lp_x + lp_y + zt_log_pmf(int(cs[c]), float(ps[c]))

            m = log_r.max(axis=1, keepdims=True)
            lse = m + np.log(np.exp(log_r - m).sum(axis=1, keepdims=True))
            ll = float(lse.sum())
            resp = np.exp(log_r - lse)
            if abs(ll - prev_ll) < 1e-3:
                break
            prev_ll = ll

        labels = np.argmax(resp, axis=1)
        counts = np.bincount(labels, minlength=k_cnt)
        order = np.argsort(mu_x)
        ord_cs = [int(cs[c]) for c in order]
        ord_ns = [int(counts[c]) for c in order]
        ord_my = [float(mu_y[c]) for c in order]
        min_n = 1 if k_cnt == 1 else max(2, min(3, n // 10))
        valid = (
            all(ord_cs[i] > ord_cs[i + 1] for i in range(k_cnt - 1))
            and all(ord_my[i] >= ord_my[i + 1] - 0.10 for i in range(k_cnt - 1))
            and all(cnt >= min_n for cnt in ord_ns)
        )
        bic = -2.0 * ll + (7 * k_cnt - 1) * math.log(max(n, 2))
        return {"k": k_cnt, "bic": bic, "valid": valid, "order": order, "cs": cs, "labels": labels}

    candidates = []
    prev_valid = None
    for k_cnt in range(1, min(max_k, k_max + 1) + 1):
        best_k = None
        for init in make_inits(k_cnt, prev_valid):
            res = fit_em(k_cnt, init)
            if (
                best_k is None
                or (res["valid"] and not best_k["valid"])
                or (res["valid"] == best_k["valid"] and res["bic"] < best_k["bic"])
            ):
                best_k = res
        candidates.append(best_k)
        if best_k["valid"]:
            prev_valid = best_k
        elif k_cnt >= 3 and prev_valid is not None and k_cnt >= prev_valid["k"] + 2:
            break

    valid_cands = [c for c in candidates if c["valid"]]
    best = min(valid_cands or candidates, key=lambda c: c["bic"])

    inv = {int(old_c): new_i for new_i, old_c in enumerate(best["order"])}
    labels = np.array([inv[int(l)] for l in best["labels"]], dtype=int)
    k_best = best["k"]
    cs_out = [int(best["cs"][c]) for c in best["order"]]

    bb_cnt = defaultdict(Counter)
    for lbl, szs in zip(labels, clean_lists):
        for sz in szs:
            bb_cnt[int(sz)][int(lbl)] += 1

    boundaries = []
    if k_best > 1 and len(bb_cnt) >= k_best:
        szs_present = sorted(bb_cnt)
        m_len = len(szs_present)
        cost = np.zeros((m_len, k_best))
        for i, sz in enumerate(szs_present):
            tot = sum(bb_cnt[sz].values())
            for c in range(k_best):
                cost[i, c] = 1.0 - bb_cnt[sz][c] / tot
        pref = np.zeros((m_len + 1, k_best))
        pref[1:] = np.cumsum(cost, axis=0)
        dp = np.full((k_best, m_len + 1), 1e18)
        prev = np.zeros((k_best, m_len + 1), dtype=int)
        for j in range(1, m_len + 1):
            dp[0, j] = pref[j, 0]
        for c in range(1, k_best):
            for j in range(c + 1, m_len + 1):
                vals = dp[c - 1, c:j] + (pref[j, c] - pref[c:j, c])
                bi = int(np.argmin(vals))
                dp[c, j] = float(vals[bi])
                prev[c, j] = c + bi
        splits = []
        j = m_len
        for c in range(k_best - 1, 0, -1):
            s = int(prev[c, j])
            splits.append(s)
            j = s
        boundaries = [szs_present[s - 1] for s in reversed(splits)]

    return labels, cs_out, boundaries


def tier_color(idx, total):
    if idx < len(PALETTE):
        return PALETTE[idx]
    return plt.cm.tab20(idx / max(total, 1))


def tier_label(idx, c_val, boundaries, total):
    unit = "BB" if c_val == 1 else "BBs"
    if total == 1 or len(boundaries) != total - 1:
        return f"{c_val} {unit}"
    if idx == 0:
        rng = "1" if boundaries[0] == 1 else f"1-{boundaries[0]}"
    elif idx == total - 1:
        rng = f"{boundaries[-1] + 1}+"
    else:
        lo, hi = boundaries[idx - 1] + 1, boundaries[idx]
        rng = str(lo) if lo == hi else f"{lo}-{hi}"
    return f"{c_val} {unit} ({rng})"


def plot_map(xs, ys, labels, cs, boundaries, title, out_path):
    k_cnt = len(cs)
    rng = np.random.default_rng(42)
    fig, (ax_top, ax) = plt.subplots(
        2, 1, figsize=(10, 6.8), dpi=200, sharex=True,
        gridspec_kw={"height_ratios": [1.0, 2.7], "hspace": 0.08},
    )
    n_tot = len(xs)
    x_lo = 0.82
    x_hi = min(float(xs.max()) * 1.25, max(float(np.percentile(xs, 99.9)) * 1.45, 10.0))
    edges = [x_lo] + [b + 0.5 for b in boundaries] + [x_hi]
    c_max = max(cs)

    for idx, c_val in enumerate(cs):
        color = tier_color(idx, k_cnt)
        e0, e1 = edges[idx], edges[idx + 1]
        ax_top.fill_between([e0, e1], [0, 0], [c_val, c_val], facecolor=color, edgecolor="none", alpha=0.20, zorder=1)
        ax_top.plot([e0, e1], [c_val, c_val], color=color, linewidth=3.0, solid_capstyle="butt", zorder=4)
        xm = math.sqrt(e0 * e1)
        unit = "BB" if c_val == 1 else "BBs"
        ax_top.text(
            xm, c_val + c_max * 0.055, f"{c_val} {unit}",
            color=color, fontsize=9.5, fontweight="bold", ha="center", va="bottom", zorder=5,
        )

        mask = labels == idx
        if not mask.any():
            continue
        cnt = int(mask.sum())
        share = cnt / max(n_tot, 1)
        size = 42 if share < 0.05 else (24 if share < 0.2 else 18)
        alpha = 0.90 if share < 0.05 else (0.55 if share < 0.2 else 0.34)
        edge = "#FFFFFF" if share < 0.05 else "none"
        lw = 0.6 if share < 0.05 else 0.0
        px = xs[mask] * np.exp(rng.normal(0, 0.03, cnt))
        py = ys[mask]
        ax.scatter(
            px, py, s=size, c=[color], alpha=alpha,
            edgecolors=edge, linewidths=lw,
            zorder=3 if share < 0.05 else 2,
        )
        ax.scatter([], [], s=36, c=[color], label=tier_label(idx, c_val, boundaries, k_cnt))

    for b in boundaries:
        ax_top.axvline(b + 0.5, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=2)

    y_hi = max(float(ys.max()) * 1.06, 5.0)
    cand_ticks = [1, 2, 3, 4, 6, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500]
    ticks = [t for t in cand_ticks if t <= x_hi * 0.92]

    ax_top.set_ylim(0, c_max * 1.32 + 0.5)
    ax_top.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, integer=True))
    ax_top.grid(True, axis="y", linestyle=":", color="#CBD5E1", alpha=0.8, zorder=0)
    ax_top.set_ylabel("Merged BBs")
    ax_top.set_title(f"Superoperator Size Classes ({title})", fontsize=13, fontweight="bold", pad=10)
    ax_top.tick_params(axis="x", which="both", length=0)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)

    ax.set_xscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(0, y_hi)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.grid(True, linestyle=":", color="#CBD5E1", alpha=0.8, zorder=0)
    ax.set_xlabel("Median BB Size (insts)")
    ax.set_ylabel("Handler Size (KB)")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.align_ylabels([ax_top, ax])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_one(csv_path, out_path):
    xs, ys, ks, clean_lists = load_handlers(csv_path)
    labels, cs, boundaries = infer_classes(xs, ys, ks, clean_lists)
    plot_map(xs, ys, labels, cs, boundaries, csv_path.stem, out_path)


def main():
    if len(sys.argv) > 1:
        csv_path = Path(sys.argv[1])
        out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else csv_path.with_suffix(".png")
        run_one(csv_path, out_path)
        return
    base = Path(__file__).resolve().parent
    for csv_path in sorted(base.glob("*.csv")):
        run_one(csv_path, csv_path.with_suffix(".png"))


if __name__ == "__main__":
    main()
