"""Build a supplementary citation pool from arXiv (primary) + OpenAlex (Jansen only). Sequential, generic UA."""
import json, time, urllib.request, xml.etree.ElementTree as ET
from datetime import datetime, timezone
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
UA = {"User-Agent": "lit-check/0.1"}
# arxiv id -> (venue, doi|None, pub_year override|None, discovered_for)
SPEC = {
 "2010.15920": ("IEEE Robotics and Automation Letters", "10.1109/LRA.2021.3070252", 2021, "rw[safe-rl-critic]"),
 "2010.14497": ("International Conference on Learning Representations (ICLR)", None, 2021, "rw[safe-rl-critic]"),
 "2010.14603": ("arXiv", None, None, "rw[safe-rl-critic]"),
 "2303.03226": ("International Joint Conference on Artificial Intelligence (IJCAI)", "10.24963/ijcai.2023/637", 2023, "rw[shields]"),
 "2208.02814": ("International Conference on Learning Representations (ICLR)", None, 2024, "rw[conformal]"),
 "2110.01052": ("The Annals of Applied Statistics", "10.1214/24-AOAS1998", 2025, "rw[conformal]"),
 "2506.11033": ("arXiv", None, None, "rw[shields]"),
 "2306.02551": ("IEEE Robotics and Automation Letters", "10.1109/LRA.2023.3322644", 2023, "rw[conformal]"),
 "2307.01928": ("Conference on Robot Learning (CoRL)", None, 2023, "rw[conformal]"),
 "2503.22738": ("International Conference on Machine Learning (ICML)", None, 2025, "rw[gui-safety]"),
 "2610.20100": ("arXiv", None, None, "rw[reversibility]"),
 "2604.12986": ("arXiv", None, None, "rw[gui-safety]"),
 "2503.18492": ("arXiv", None, None, "rw[gui-safety]"),
 "2605.10347": ("arXiv", None, None, "rw[gui-wm]"),
 "2603.23450": ("arXiv", None, None, "rw[probing]"),
 "2603.10572": ("arXiv", None, None, "rw[probing]"),
}
def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
xml = get("http://export.arxiv.org/api/query?max_results=50&id_list=" + ",".join(SPEC))
now = datetime.now(timezone.utc).isoformat()
papers = []
for e in ET.fromstring(xml).findall("a:entry", NS):
    g = lambda t: " ".join((e.findtext(t, default="", namespaces=NS) or "").split())
    aid = g("a:id").rsplit("/abs/", 1)[-1].split("v")[0]
    venue, doi, pub_year, tag = SPEC[aid]
    year = pub_year or int(g("a:published")[:4])
    papers.append({"paperId": f"verified:{aid}", "title": g("a:title"), "abstract": g("a:summary"),
        "year": year, "venue": venue, "authors": [{"name": a.findtext("a:name", namespaces=NS)} for a in e.findall("a:author", NS)],
        "externalIds": {"ArXiv": aid, **({"DOI": doi} if doi else {})}, "source": "arxiv", "retrieved_at": now,
        "source_url": f"https://arxiv.org/abs/{aid}", "arxiv_published": g("a:published")[:10],
        "discovered_for": [tag]})
assert len(papers) == len(SPEC), (len(papers), len(SPEC))
time.sleep(2)
w = json.loads(get("https://api.openalex.org/works/doi:10.4230/lipics.concur.2020.3?select=display_name,publication_year,authorships,abstract_inverted_index,doi"))
pos = {i: t for t, ix in w["abstract_inverted_index"].items() for i in ix}
papers.append({"paperId": "verified:doi:10.4230/LIPIcs.CONCUR.2020.3", "title": w["display_name"].replace(" (Invited Paper", "").rstrip(")") ,
    "abstract": " ".join(pos[i] for i in sorted(pos)), "year": w["publication_year"],
    "venue": "International Conference on Concurrency Theory (CONCUR)", "authors": [{"name": a["author"]["display_name"]} for a in w["authorships"]],
    "externalIds": {"DOI": "10.4230/LIPIcs.CONCUR.2020.3"}, "source": "openalex", "retrieved_at": now,
    "source_url": "https://doi.org/10.4230/LIPIcs.CONCUR.2020.3", "discovered_for": ["rw[shields]"]})
json.dump(papers, open(__file__.replace("build_pool.py", "supp_pool_raw.json"), "w"), indent=1)
for p in papers: print(p["year"], "|", p["title"][:75], "|", p["authors"][0]["name"], f"(+{len(p['authors'])-1})", "|", p["venue"][:30], "| abs", len(p["abstract"]))
