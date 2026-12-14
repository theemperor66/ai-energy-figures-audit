"""Retrieve all Hugging Face models whose card metadata contains co2_eq_emissions (public Hub API, no token needed)."""

import requests, json, time, sys
url = "https://huggingface.co/api/models"
params = {"filter":"co2_eq_emissions","limit":1000,"full":"true","cardData":"true"}
out = []
s = requests.Session()
nxt = url; first = True
while nxt:
    r = s.get(nxt, params=params if first else None, timeout=120)
    first = False
    r.raise_for_status()
    data = r.json()
    for m in data:
        out.append({"id": m.get("id"), "createdAt": m.get("createdAt"), "lastModified": m.get("lastModified"),
                    "downloads": m.get("downloads"), "likes": m.get("likes"), "pipeline_tag": m.get("pipeline_tag"),
                    "library_name": m.get("library_name"), "tags": m.get("tags"),
                    "co2": (m.get("cardData") or {}).get("co2_eq_emissions")})
    link = r.headers.get("Link") or r.headers.get("link")
    nxt = None
    if link and 'rel="next"' in link:
        nxt = link.split(";")[0].strip("<> ")
    print(len(out), file=sys.stderr, flush=True)
    time.sleep(0.5)
import os, datetime
fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "hf_co2_eq_emissions_%s.json" % datetime.date.today().isoformat())
json.dump(out, open(fn, "w"))
print("written", fn)
print("DONE", len(out))
