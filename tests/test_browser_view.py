"""The browser view (sj_visual.py) uses the words of the article and reports the eIF3 numbers of the article."""
import json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_browser_view_words_and_numbers(tmp_path):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "sj_visual.py"), "eif3"], cwd=tmp_path, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.path.join(ROOT, "src")))
    assert r.returncode == 0, r.stderr
    assert "6 binding orders, 14 assembly trees" in r.stdout
    html = open(tmp_path / "jigsaw_eif3.html").read()
    page = html[:html.index("const DATA = ")] + html[html.index("</script>") - 20000:]        # the page without the embedded data
    for word in ("nucleated", "modular", "binding orders", "Assembly trees", "binding dependency", "interface ", "Remove an interaction", "accepted model", "obligatory"):
        assert word in page, word
    for old in ("seed-anchored", "merger trees", "mechanisms", "prerequisite", "Counterfactual", "factual model\'", "conditioning", "admissible", "Scientific Jigsaw"):
        assert old not in page, old
    data = json.loads(re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1))
    assert data["factual"]["n"] == 6 and len(data["merger"]) == 14
    assert data["merger_note"] == ""                      # eIF3: the modular view applies its declared binding dependency
    # VAMP2: the modular view shows the interface-only model of Supplementary Table S2 (5,412 trees) and says so
    sys.path.insert(0, ROOT); import sj_visual
    v = sj_visual.build("vamp2")[1]; assert len(v["merger"]) == 5412 and v["factual"]["n"] == 252 and v["merger_note"].startswith("interfaces only")
    # the pages stored in the release carry the same words
    for name in ("jigsaw_eif3.html", "jigsaw_vamp2.html"):
        stored = open(os.path.join(ROOT, name)).read(); head = stored[:stored.index("const DATA = ")]
        assert "nucleated" in head and "Remove an interaction" in head and "seed-anchored" not in head and "mechanisms" not in head
