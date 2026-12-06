"""Compare runs step by step: pseudo-label quality, test accuracy and training time.

    python scripts/compare_curves.py RUN_DIR [RUN_DIR ...] [--every 1024] [--plot out.png]

Each RUN_DIR holds the log.txt of a FlexMatch or JEPAMatch run. For every
block of --every steps it reports:
  pl_acc    accuracy of the pseudo-labels that pass the threshold (the ones used
            in the loss), mean over the block's log lines (train/acc_pass)
  pl_used   share of unlabeled samples that pass the threshold (train/util_ratio)
  pl_all    accuracy of the argmax pseudo-label on all unlabeled samples
            (train/acc_all; only runs that log it)
  test      top-1 test accuracy (EMA model) at the end of the block, if evaluated there
  min       wall-clock minutes from the start of the run to the end of the block
  s/1k      seconds for the block, scaled to 1000 steps (includes the evaluation)
Pseudo-label numbers use the true labels of unlabeled samples: diagnostics only.
"""
import argparse
import datetime
import math
import pathlib
import re
import statistics

LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) INFO\] (.*)$")
ITER = re.compile(r"^(\d+) iteration")
KV = re.compile(r"([\w/\-]+): (-?[0-9.]+(?:e-?\d+)?)")


def parse(run_dir):
    """Return (start_time, rows); rows = [(time, it, {key: value})]."""
    start, rows = None, []
    for line in (pathlib.Path(run_dir) / "log.txt").read_text(errors="replace").splitlines():
        m = LINE.match(line)
        if not m:
            continue
        t = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f")
        if start is None:
            start = t
        it = ITER.match(m.group(2))
        if it:
            rows.append((t, int(it.group(1)), {k: float(v) for k, v in KV.findall(m.group(2))}))
    return start, rows


def blocks(run_dir, every):
    start, rows = parse(run_dir)
    out, prev_t = [], start
    last = rows[-1][1] if rows else 0
    for end in range(every, last + 1, every):
        sel = [r for r in rows if end - every < r[1] <= end]
        if not sel:
            continue

        def mean(key):
            vals = [r[2][key] for r in sel if key in r[2]]
            return 100 * statistics.mean(vals) if vals else math.nan

        at_end = [r for r in sel if r[1] == end]
        test = 100 * at_end[0][2]["eval/top-1-acc"] if at_end and "eval/top-1-acc" in at_end[0][2] else math.nan
        t_end = sel[-1][0]
        out.append({"it": end, "pl_acc": mean("train/acc_pass"), "pl_used": mean("train/util_ratio"),
                    "pl_all": mean("train/acc_all"), "test": test,
                    "min": (t_end - start).total_seconds() / 60,
                    "s/1k": (t_end - prev_t).total_seconds() * 1000 / every})
        prev_t = t_end
    return out


def fmt(v, spec="{:.1f}"):
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else spec.format(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--every", type=int, default=1024)
    ap.add_argument("--plot", default="")
    a = ap.parse_args()
    names = [pathlib.Path(r).name for r in a.runs]
    data = {n: blocks(r, a.every) for n, r in zip(names, a.runs)}

    # one wide table: per run pl_acc | pl_used | test | min
    head = ["it"] + [f"{n} {c}" for n in names for c in ("pl_acc", "pl_used", "test", "min")]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    its = sorted({b["it"] for d in data.values() for b in d})
    for it in its:
        cells = [str(it)]
        for n in names:
            b = next((x for x in data[n] if x["it"] == it), {})
            cells += [fmt(b.get("pl_acc")), fmt(b.get("pl_used")), fmt(b.get("test"), "{:.2f}"), fmt(b.get("min"), "{:.0f}")]
        print("| " + " | ".join(cells) + " |")

    print()
    print("| run | final test | best test (step) | final pl_acc | final pl_used | median s/1k steps | total min |")
    print("|---|---|---|---|---|---|---|")
    for n in names:
        d = data[n]
        if not d:
            print(f"| {n} | no log lines |")
            continue
        tests = [(b["test"], b["it"]) for b in d if not math.isnan(b["test"])]
        best = max(tests) if tests else (math.nan, 0)
        print(f"| {n} | {fmt(tests[-1][0] if tests else math.nan, '{:.2f}')} | {fmt(best[0], '{:.2f}')} ({best[1]}) "
              f"| {fmt(d[-1]['pl_acc'])} | {fmt(d[-1]['pl_used'])} | {statistics.median(b['s/1k'] for b in d):.0f} "
              f"| {d[-1]['min']:.0f} |")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(18, 4))
        for n in names:
            d = data[n]
            it = [b["it"] for b in d]
            ax[0].plot(it, [b["pl_acc"] for b in d], label=n)
            ax[1].plot(it, [b["pl_used"] for b in d], label=n)
            ev = [b for b in d if not math.isnan(b["test"])]
            ax[2].plot([b["it"] for b in ev], [b["test"] for b in ev], marker=".", label=n)
            ax[3].plot([b["min"] for b in ev], [b["test"] for b in ev], marker=".", label=n)
        for x, (t, xl) in zip(ax, [("Pseudo-label accuracy (used labels), %", "step"),
                                    ("Unlabeled samples used, %", "step"),
                                    ("Test accuracy, %", "step"),
                                    ("Test accuracy, %", "wall-clock minutes")]):
            x.set_title(t)
            x.set_xlabel(xl)
            x.grid(alpha=0.3)
        ax[0].legend()
        fig.tight_layout()
        fig.savefig(a.plot, dpi=130)
        print(f"\nplot: {a.plot}")


if __name__ == "__main__":
    main()
