"""Build the MARC writeup Space (index.html + assets) from marc/docs/WRITEUP.md.

Usage (needs `pip install markdown`): python marc/hf/writeup_space/build.py . <out_dir>
then: hf upload singularity-layer/MARC-writeup <out_dir> . --repo-type space
"""

import html
import re
import shutil
import sys
from pathlib import Path

import markdown

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
src = (repo / "marc/docs/WRITEUP.md").read_text()

# Front matter -> README.md for the Space; body -> HTML.
fm_match = re.match(r"^---\n(.*?)\n---\n", src, re.S)
front = fm_match.group(1)
body = src[fm_match.end():]

# No em dashes anywhere on the page: empty table cells read "n/a".
body = body.replace("—", "n/a")
assert "—" not in body

md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "attr_list"],
                       extension_configs={"toc": {"permalink": False}})
html_body = md.convert(body)
toc_tokens = md.toc_tokens

# Drop the H1 (rendered in the header with the wordmark).
h1 = re.search(r"<h1[^>]*>(.*?)</h1>\n?", html_body, re.S)
title_html = h1.group(1)
html_body = html_body[:h1.start()] + html_body[h1.end():]

# Charts: <img src="charts/x.png"> -> <figure><picture> with the dark variant.
def chart(m):
    alt, name = m.group(1), m.group(2)
    return (f'<figure class="chart"><picture>'
            f'<source media="(prefers-color-scheme: dark)" srcset="charts/{name}-dark.png">'
            f'<img src="charts/{name}.png" alt="{alt}" loading="lazy" width="1800"></picture></figure>')

html_body = re.sub(r'<p><img alt="([^"]*)" src="charts/([a-z0-9_]+)\.png" ?/?></p>', chart, html_body)
assert "<img alt" not in html_body, "unconverted image"

# Repo-relative links point into the code repository, which is not public yet: keep the path text, drop the link.
html_body = re.sub(r'<a href="\.\./[^"]*">(.*?)</a>', r"\1", html_body)
assert 'href="../' not in html_body

# External links open in a new tab.
html_body = re.sub(r'<a href="(https?://[^"]+)">', r'<a href="\1" rel="noopener" target="_blank">', html_body)

# Tables scroll sideways on narrow screens.
html_body = html_body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")

# First paragraph (team lead) and second (links) become the header meta.
paras = re.findall(r"<p>.*?</p>\n?", html_body, re.S)
lead_p, links_p = paras[0], paras[1]
html_body = html_body.replace(lead_p, "", 1).replace(links_p, "", 1)

toc = "\n".join(f'<li><a href="#{t["id"]}">{t["name"]}</a></li>' for t in toc_tokens[0]["children"]) \
    if toc_tokens and toc_tokens[0]["level"] == 1 else \
    "\n".join(f'<li><a href="#{t["id"]}">{t["name"]}</a></li>' for t in toc_tokens)

desc = "Singularity-MARC-0.8B: a 0.8B decision model that chooses services for software agents, trained with Halo."

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Singularity-MARC-0.8B: writeup</title>
<meta name="description" content="{html.escape(desc)}">
<meta property="og:title" content="Singularity-MARC-0.8B">
<meta property="og:description" content="{html.escape(desc)}">
<meta property="og:image" content="assets/marc-wordmark-dark.png">
<link rel="icon" href="assets/favicon.ico" sizes="any">
<link rel="icon" type="image/png" href="assets/icon-192.png">
<link rel="apple-touch-icon" href="assets/icon-180.png">
<link rel="stylesheet" href="style.css">
</head>
<body>
<header class="masthead">
  <div class="wrap">
    <picture class="wordmark">
      <source media="(prefers-color-scheme: dark)" srcset="assets/marc-wordmark-light.png">
      <img src="assets/marc-wordmark-dark.png" alt="Singularity MARC 0.8B" width="2172" height="724">
    </picture>
    <p class="kicker">Writeup · White Circle Halo Competition · <code>ft-hf</code> track</p>
    <h1>{title_html}</h1>
    <dl class="stats">
      <div><dt>Exact decision match</dt><dd><s>0.261</s> 0.932</dd></div>
      <div><dt>Hard-constraint violations</dt><dd><s>42.3%</s> 1.5%</dd></div>
      <div><dt>Cost per 1,000 decisions</dt><dd>$0.042</dd></div>
      <div><dt>Seconds per decision</dt><dd>0.46</dd></div>
    </dl>
    <div class="meta">
      {lead_p}
      {links_p}
    </div>
    <div class="videos">
      <figure><video src="media/marc-film.mp4" poster="media/marc-film.jpg" controls playsinline preload="none"></video><figcaption>Launch film</figcaption></figure>
      <figure><video src="media/marc-demo.mp4" poster="media/marc-demo.jpg" controls playsinline preload="none" muted></video><figcaption>Live demo at <a href="https://marc.singularitylayer.cc">marc.singularitylayer.cc</a>: MARC next to Jev, GPT-6.1-Terra and Claude Sonnet 5.5 on the same task</figcaption></figure>
    </div>
    <nav class="toc" aria-label="Contents"><ol>
{toc}
    </ol></nav>
  </div>
</header>
<main class="wrap">
{html_body}
</main>
<footer class="wrap foot">
  <p>Singularity Layer · <a href="https://huggingface.co/singularity-layer/Singularity-MARC-0.8B" rel="noopener" target="_blank">Model card</a> · Apache-2.0</p>
</footer>
</body>
</html>
"""
assert "—" not in page

out.mkdir(parents=True, exist_ok=True)
(out / "index.html").write_text(page)
shutil.copy(Path(__file__).with_name("style.css"), out / "style.css")
(out / "charts").mkdir(exist_ok=True)
(out / "assets").mkdir(exist_ok=True)
for name in re.findall(r'charts/([a-z0-9_\-]+\.png)', page):
    shutil.copy(repo / "marc/docs/charts" / name, out / "charts" / name)
for name in ("marc-wordmark-dark.png", "marc-wordmark-light.png"):
    shutil.copy(repo / "marc/hf/assets" / name, out / "assets" / name)
# Videos are large and stay out of git: drop them in marc/hf/assets/video/ before building.
(out / "media").mkdir(exist_ok=True)
for name in ("marc-film.mp4", "marc-film.jpg", "marc-demo.mp4", "marc-demo.jpg"):
    src = repo / "marc/hf/assets/video" / name
    assert src.exists(), f"missing {src}"
    shutil.copy(src, out / "media" / name)
for name in ("favicon.ico", "icon-192.png", "icon-180.png"):
    shutil.copy(repo / "marc/hf/assets/brand" / name, out / "assets" / name)

readme = f"""---
{front}
---

# Singularity-MARC-0.8B: writeup

The writeup for [Singularity-MARC-0.8B](https://huggingface.co/singularity-layer/Singularity-MARC-0.8B), a 0.8B
decision model for choosing agent services, trained with Halo for the White Circle Halo Competition (`ft-hf` track).
Open the Space to read it; the source is `marc/docs/WRITEUP.md` in the code repository.
"""
(out / "README.md").write_text(readme)
print("ok", len(page), "bytes;", sorted(p.name for p in (out / "charts").iterdir()))
