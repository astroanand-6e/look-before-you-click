"""Verify literature candidates against the arXiv API (primary source). Sequential, polite, generic UA."""
import json, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
UA = {"User-Agent": "lit-check/0.1"}

def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=45) as r:
        return r.read()

def parse(xml):
    out = []
    for e in ET.fromstring(xml).findall("a:entry", NS):
        g = lambda t: (e.findtext(t, default="", namespaces=NS) or "").strip()
        out.append({"arxiv_id": g("a:id").rsplit("/abs/", 1)[-1], "title": " ".join(g("a:title").split()),
                    "authors": [a.findtext("a:name", namespaces=NS) for a in e.findall("a:author", NS)],
                    "published": g("a:published")[:10], "updated": g("a:updated")[:10],
                    "journal_ref": g("x:journal_ref"), "doi": g("x:doi"),
                    "abstract_nonempty": bool(g("a:summary")), "abstract_head": " ".join(g("a:summary").split())[:160]})
    return out

ids = sys.argv[1].split(",") if sys.argv[1] else []
titles = [t for t in sys.argv[2].split("|") if t] if len(sys.argv) > 2 else []
res = {}
if ids:
    res["by_id"] = parse(fetch("http://export.arxiv.org/api/query?max_results=50&id_list=" + ",".join(ids)))
    time.sleep(3.5)
res["by_title"] = {}
for t in titles:
    q = urllib.parse.quote('ti:"%s"' % t)
    res["by_title"][t] = parse(fetch(f"http://export.arxiv.org/api/query?max_results=3&search_query={q}"))[:3]
    time.sleep(3.5)
json.dump(res, open(sys.argv[3] if len(sys.argv) > 3 else "/dev/stdout", "w"), indent=1)
