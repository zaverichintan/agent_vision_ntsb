"""Evaluate a version of a component, or compare two versions.

    python scripts/eval.py run router v0_rules [--n 50] [--seed 0]
    python scripts/eval.py compare router v0_rules_coarse v0_rules
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docagent.evals import harness  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("component")
    r.add_argument("version")
    r.add_argument("--n", type=int, default=None, help="number of test cases (default: all)")
    r.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("component")
    c.add_argument("version_a")
    c.add_argument("version_b")
    args = ap.parse_args()

    if args.cmd == "run":
        path, res = harness.run(args.component, args.version, n=args.n, seed=args.seed)
        m = res["metrics"]
        print(f"{args.component}/{args.version}: n={res['n']} -> {path}")
        print("ran:", json.dumps(res["impl"]))
        print(json.dumps({k: v for k, v in m.items() if k not in ("confusion", "per_class")}, indent=1))
        if "confusion" in m:  # router
            print("confusion (rows = expected, columns = predicted):")
            cols = list(next(iter(m["confusion"].values())).keys())
            print(f"{'':14}" + "".join(f"{c[:12]:>13}" for c in cols))
            for e, row in m["confusion"].items():
                print(f"{e:14}" + "".join(f"{row[c]:>13}" for c in cols))
            wrong = [c for c in res["cases"] if not c["correct"]]
            if wrong:
                print(f"wrong ({len(wrong)}):")
                for w in wrong[:25]:
                    why = w.get("reason") or w.get("error")
                    print(f"  {w['id']}: expected {w.get('expected')} got {w.get('predicted')} | {why}")
        for c in res["cases"]:  # drawing extractor: where each drawing went wrong
            if "details" in c:
                s = c["scores"]
                print(f"\n{c['id']} [{c['key_status']} key]: annotations {s['annotations']} | "
                      f"misreads {s['misreads']} | fields {s['field_accuracy']} | calls {c['model_calls']}")
                for mr in c["details"]["misread"]:
                    print(f"  MISREAD {mr['key_id']}: {mr['key_raw']!r} read as {mr['read_as']!r}")
                print(f"  missed: {[(x['key_id'], x['raw']) for x in c['details']['missed']]}")
            elif "error" in c:
                print(f"\n{c['id']}: ERROR {c['error']}")
    else:
        out = harness.compare(args.component, args.version_a, args.version_b)
        for w in out["warnings"]:
            print("WARNING:", w)
        print(f"A = {out['a']}\nB = {out['b']}")
        for k, v in out["metrics"].items():
            if v["delta"] != 0 and not k.startswith("confusion"):
                print(f"  {k:45} {v['a']:>8} -> {v['b']:>8}  ({v['delta']:+})")
        print(f"fixed by B ({len(out['fixed'])}): {out['fixed']}")
        print(f"broken by B ({len(out['broken'])}): {out['broken']}")


if __name__ == "__main__":
    main()
