import json, sys, time, urllib.parse, urllib.request
UA = {"User-Agent": "lit-check/0.1"}
titles = [t for t in sys.argv[1].split("|") if t]
out = {}
for t in titles:
    q = urllib.parse.quote(t.replace(",", " "))
    url = f"https://api.openalex.org/works?filter=title.search:{q}&per-page=3&select=display_name,publication_year,doi,type,primary_location,cited_by_count,authorships"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=45) as r:
            res = json.load(r)["results"]
    except Exception as e:
        out[t] = f"ERROR {e}"; time.sleep(2); continue
    out[t] = [{"title": w["display_name"], "year": w["publication_year"], "doi": w["doi"], "type": w["type"],
               "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
               "cited_by": w["cited_by_count"], "first_author": (w["authorships"][0]["author"]["display_name"] if w["authorships"] else None)}
              for w in res]
    time.sleep(1.5)
json.dump(out, open(sys.argv[2], "w"), indent=1)
for t, v in out.items():
    print("Q:", t[:70])
    if isinstance(v, str): print("   ", v); continue
    for w in v[:2]: print(f"   {w['year']} | {w['title'][:70]} | {w['first_author']} | {w['venue']} | {w['doi']} | cited {w['cited_by']}")
