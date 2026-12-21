"""Download the shortlisted Chen et al. 2024 (DANDI 000363) sessions.

Shortlist = ALM >= 20 QC units, >= 2 downstream coarse regions with >= 20 units,
>= 30 delay-period stim trials (early or late timing). Built from the metadata survey
(sessions.json). Resumable: skips files whose size already matches.

usage: python -I chen_download.py SESSIONS_JSON OUT_DIR
"""
import json, os, sys, time, requests

DANDISET, VERSION = "000363", "0.230822.0128"
API = "https://api.dandiarchive.org/api"

sess = json.load(open(sys.argv[1]))
out_dir = sys.argv[2]
q = [s for s in sess if s["units"].get("ALM", 0) >= 20
     and sum(v >= 20 for k, v in s["units"].items() if k != "ALM") >= 2
     and (s["late"] + s["early"]) >= 30]
json.dump(q, open(os.path.join(out_dir, "..", "shortlist.json"), "w"), indent=1)
print(f"{len(q)} sessions, {len({s['mouse'] for s in q})} mice", flush=True)

t0, done_bytes = time.time(), 0
for i, s in enumerate(q):
    r = requests.get(f"{API}/dandisets/{DANDISET}/versions/{VERSION}/assets/",
                     params={"path": s["path"]}, timeout=60).json()["results"]
    a = [x for x in r if x["path"] == s["path"]][0]
    dst = os.path.join(out_dir, os.path.basename(s["path"]))
    if os.path.exists(dst) and os.path.getsize(dst) == a["size"]:
        print(f"[{i+1}/{len(q)}] skip {os.path.basename(dst)}", flush=True)
        continue
    with requests.get(f"{API}/assets/{a['asset_id']}/download/", stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(dst + ".part", "wb") as f:
            for chunk in resp.iter_content(1 << 22):
                f.write(chunk)
                done_bytes += len(chunk)
    os.replace(dst + ".part", dst)
    el = time.time() - t0
    rate = done_bytes / el / 1e6
    eta = el / (i + 1) * (len(q) - i - 1) / 60
    print(f"[{i+1}/{len(q)}] {os.path.basename(dst)} {a['size']/1e6:.0f} MB | {rate:.1f} MB/s | ETA {eta:.0f} min", flush=True)
print("DONE", flush=True)
