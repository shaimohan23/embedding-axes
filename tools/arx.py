#!/usr/bin/env python3
"""Look up or search arXiv from the command line.

Usage:
    python tools/arx.py id 2305.13175 2409.19813
    python tools/arx.py search "word embedding independent components"
"""

import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ns = {"a": "http://www.w3.org/2005/Atom"}


def byid(ids):
    url = "https://export.arxiv.org/api/query?id_list=" + ",".join(ids) + "&max_results=100"
    x = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
    for e in x.findall("a:entry", ns):
        t = " ".join(e.find("a:title", ns).text.split())
        au = [a.find("a:name", ns).text for a in e.findall("a:author", ns)]
        c = e.find("{http://arxiv.org/schemas/atom}comment")
        print(
            e.find("a:id", ns).text.split("/abs/")[1],
            "|",
            e.find("a:published", ns).text[:10],
            "|",
            t,
            "|",
            au[0],
            "et al." if len(au) > 1 else "",
            len(au),
            "|",
            (c.text if c is not None else "")[:100].replace("\n", " "),
        )


def search(q, n=15):
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": q, "max_results": n, "sortBy": "relevance"}
    )
    x = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
    for e in x.findall("a:entry", ns):
        t = " ".join(e.find("a:title", ns).text.split())
        au = [a.find("a:name", ns).text for a in e.findall("a:author", ns)]
        print(e.find("a:id", ns).text.split("/abs/")[1], "|", e.find("a:published", ns).text[:10], "|", t, "|", au[0])


def main(argv):
    if len(argv) < 3:
        print(__doc__.strip())
        return 2
    if argv[1] == "id":
        byid(argv[2:])
    else:
        for q in argv[2:]:
            print("##", q)
            search(q)
            time.sleep(3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
