#!/usr/bin/env python3
"""
make_manifest.py - turn a freshly converted network.json into the files the app downloads.

    python tools/make_manifest.py network.json --data-dir data

Writes data/network.json.gz and data/manifest.json, but only when the schedule really changed (the hash ignores the
"generated" timestamp), and only after sanity checks against the previous manifest. On a failed check it exits with
an error and writes nothing, so the app keeps getting last month's good file. Prints changed=true/false and also
appends it to $GITHUB_OUTPUT when running in GitHub Actions.
"""
import argparse, datetime as dt, gzip, hashlib, json, os, sys

MIN_SHARE = 0.8   # stations and lines must stay above this share of the previous file


def content_hash(net: dict) -> str:
    n = json.loads(json.dumps(net))
    n["meta"].pop("generated", None)
    return hashlib.sha256(json.dumps(n, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def fail(msg):
    print("CHECK FAILED: " + msg, file=sys.stderr)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("network")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--today", default=None, help="override today's date (tests)")
    a = ap.parse_args()

    net = json.load(open(a.network, encoding="utf-8"))
    meta = net["meta"]
    counts = {"stations": len(net["stations"]), "patterns": len(net["patterns"]), "walks": len(net["walks"])}
    today = dt.date.fromisoformat(a.today) if a.today else dt.date.today()

    # --- sanity checks
    if net.get("format") != 1:
        fail(f"unexpected format {net.get('format')}")
    if counts["stations"] < 1000 or counts["patterns"] < 100:
        fail(f"far too small: {counts}")
    vt = meta.get("valid_to")
    if vt and dt.date.fromisoformat(vt) < today:
        fail(f"the feed is already expired ({vt})")
    mpath = os.path.join(a.data_dir, "manifest.json")
    prev = json.load(open(mpath)) if os.path.exists(mpath) else None
    if prev:
        for k in ("stations", "patterns"):
            if counts[k] < prev["counts"][k] * MIN_SHARE:
                fail(f"{k} dropped from {prev['counts'][k]} to {counts[k]}")

    digest = content_hash(net)
    changed = not prev or prev.get("content_sha256") != digest
    if changed:
        os.makedirs(a.data_dir, exist_ok=True)
        gz = os.path.join(a.data_dir, "network.json.gz")
        raw = open(a.network, "rb").read()
        with open(gz, "wb") as f:   # mtime=0 keeps the file byte-identical for identical input
            f.write(gzip.compress(raw, compresslevel=9, mtime=0))
        data = open(gz, "rb").read()
        manifest = {
            "format": net["format"],
            "generated": meta["generated"],
            "feed_version": meta.get("feed_version"),
            "valid_from": meta.get("valid_from"),
            "valid_to": vt,
            "file": "network.json.gz",
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "content_sha256": digest,
            "counts": counts,
        }
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")
        print(f"updated: {counts}, valid {meta.get('valid_from')} -> {vt}, {len(data)/1e6:.2f} MB")
    else:
        print("schedule unchanged since the last run")
    print(f"changed={'true' if changed else 'false'}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"changed={'true' if changed else 'false'}\n")


if __name__ == "__main__":
    main()
