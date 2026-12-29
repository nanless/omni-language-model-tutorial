"""Exercise the offline index without fetching any of its cited sources."""
from collections import Counter
import json
import re
import unittest

from scripts.evidence_search import index_rows, render_search


class SearchTest(unittest.TestCase):
    def test_safe_json(self):
        row = ["paper", "</script><h1>bad</h1>", "A&B", "词"]
        html = render_search([row])
        self.assertNotIn(row[1], html)
        payload = re.search(r'<script id="source-data" type="application/json">(.+?)</script>', html)
        self.assertEqual(json.loads(payload[1]), [row])

    def test_scope_and_keys(self):
        rows = list(index_rows())
        # v3.0 catalog = 269 active SSOT corpora/benchmarks + B46 retracted tombstone (270 total)
        self.assertEqual(Counter(r[0] for r in rows), dict(claim=92, paper=803, catalog=270, matrix=1211))
        self.assertTrue(all(len(row) == 8 and all(isinstance(field, str) for field in row) for row in rows))
        self.assertTrue(any("B46" in row[1] and "撤回" in row[3] for row in rows))
        self.assertTrue(any(r[1] == "rt-cap" and r[2] == "pending" for r in rows))
        self.assertTrue(all(not r[5] or r[5].startswith("https://") for r in rows))
