#!/usr/bin/env python3
"""Print arXiv titles, authors, and the start of each abstract.

Usage:
    python tools/abs.py 2305.13175 2409.19813
"""

import sys
import urllib.request
import xml.etree.ElementTree as ET

ns = {"a": "http://www.w3.org/2005/Atom"}


def main(argv):
    if len(argv) < 2:
        print(__doc__.strip())
        return 2
    url = "https://export.arxiv.org/api/query?id_list=" + ",".join(argv[1:]) + "&max_results=100"
    x = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
    for e in x.findall("a:entry", ns):
        t = " ".join(e.find("a:title", ns).text.split())
        au = [a.find("a:name", ns).text for a in e.findall("a:author", ns)]
        c = e.find("{http://arxiv.org/schemas/atom}comment")
        print(
            "\n###",
            e.find("a:id", ns).text.split("/abs/")[1],
            e.find("a:published", ns).text[:10],
            t,
            "|",
            ", ".join(au[:4]),
            "|",
            (c.text if c is not None else ""),
        )
        print(" ".join(e.find("a:summary", ns).text.split())[:1100])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
