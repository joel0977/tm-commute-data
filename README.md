# tm-commute-data

Monthly-updated schedule data for the **TM Commute** Android app (TransMilenio + SITP, Bogotá).

| File | What it is |
|---|---|
| `data/network.json.gz` | The official GTFS converted into the compact network the app routes on (about 0.6 MB). |
| `data/manifest.json` | Date, validity, size and SHA-256 of that file. The app reads this first and downloads the file only when it is newer. |
| `data/last-check.txt` | When the workflow last ran (also keeps the repository active so GitHub does not pause the schedule). |
| `tools/gtfs_to_network.py` | The converter (`pip install pandas numpy`). |
| `tools/make_manifest.py` | Sanity checks + manifest. Refuses to publish a file that is too small, expired or unreadable. |
| `.github/workflows/update-gtfs.yml` | Runs on the 3rd of every month: download `https://gtfs.transmilenio.gov.co/GTFS.zip`, convert, check, commit. |

## Run it by hand
Actions tab → **Update GTFS data** → **Run workflow**.

## If a run fails
GitHub emails the repository owner. The old files stay in place, so the app keeps using last month's data.
Typical causes: the TransMilenio server is unreachable from GitHub (re-run later), the published GTFS is already
expired (wait for TransMilenio to publish the new one), or a sanity check failed (look at the log of the run).

## Without GitHub's servers
On any PC: download the GTFS, then

    python tools/gtfs_to_network.py GTFS.zip -o network.json
    python tools/make_manifest.py network.json --data-dir data

and commit the `data/` folder.

Data: TransMilenio / SITP open GTFS. App is independent and not an official TransMilenio or SITP app.
