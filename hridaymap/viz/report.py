"""One-page, self-contained HTML report: per-segment table, CPR snapshots of every
significant narrowing, all confidence flags, calibration and timing."""
import base64
import html
from pathlib import Path

from ..config import DISCLAIMER

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d2327;--muted:#5d6670;--line:#dfe2e5;--warn:#b54708;
--warnbg:#fff4e5;--bad:#c92a2a;--ok:#2f7d32}
@media (prefers-color-scheme:dark){:root{--bg:#15181b;--card:#1d2125;--ink:#e8eaed;--muted:#a1a9b1;
--line:#33393f;--warn:#f5b45b;--warnbg:#3a2a12;--bad:#ff8787;--ok:#69db7c}}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:980px;margin:0 auto;padding:16px}
.banner{background:var(--warnbg);color:var(--warn);border:1px solid var(--warn);border-radius:8px;
padding:8px 12px;font-weight:600;margin-bottom:16px}
h1{font-size:22px;margin:4px 0}h2{font-size:17px;margin:24px 0 8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.03em}
.muted{color:var(--muted)}.bad{color:var(--bad);font-weight:600}.ok{color:var(--ok)}
.flag{color:var(--warn)}.lesions{display:flex;flex-wrap:wrap;gap:12px}
.lesion{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;width:210px}
.lesion img{width:100%;image-rendering:auto;border-radius:6px;background:#000}
.scroll{overflow-x:auto}
"""


def _img(path):
    p = Path(path)
    if not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def _e(x):
    return html.escape(str(x))


def render_report(results, out_path, image_dir):
    r = results
    cal = r["calibration"]
    rows = []
    for seg in r["segments"]:
        pq = seg.get("plaque") or {}
        sev = seg["max_stenosis_pct"]
        cls = "bad" if sev >= 50 else ""
        flags = "<br>".join(f"<span class='flag'>{_e(f['message'])}</span>" for f in seg["flags"]) or \
            "<span class='muted'>none</span>"
        rows.append(f"<tr><td><b>{_e(seg['name'])}</b></td><td>{seg['length_mm']:.0f}</td>"
                    f"<td class='{cls}'>{sev:.0f}%</td><td>{_e(seg['band'])}</td>"
                    f"<td>{pq.get('low_attenuation', 0):.1f}</td><td>{pq.get('noncalcified', 0):.1f}</td>"
                    f"<td>{pq.get('calcified', 0):.1f}</td><td>{flags}</td></tr>")
    lesion_cards = []
    for les in r["lesions"]:
        if les["stenosis_pct"] < 25:
            continue
        src = _img(Path(image_dir) / les["snapshot"]) if les.get("snapshot") else ""
        img = f"<img src='{src}' alt='Straightened view of the narrowing'>" if src else ""
        lesion_cards.append(
            f"<div class='lesion'>{img}"
            f"<div><b>{_e(les['segment'])}</b> &middot; {les['s_mm']:.0f} mm from ostium</div>"
            f"<div class='{'bad' if les['stenosis_pct'] >= 50 else ''}'>{les['stenosis_pct']:.0f}% "
            f"({_e(les['band'])})</div><div class='muted'>min {les['d_min_mm']:.2f} mm / ref "
            f"{les['d_ref_mm']:.2f} mm</div>"
            + ("<div class='flag'>On a bridged gap: may be an artefact</div>" if les.get("at_bridged_gap") else "")
            + "</div>")
    arteries = []
    for a in r["arteries"]:
        worst = a.get("worst")
        flow = a.get("flow") or {}
        arteries.append(
            f"<tr><td><b>{_e(a['name'])}</b>{' <span class=muted>(' + _e(a['parent']) + ')</span>' if a['parent'] else ''}</td>"
            f"<td>{a['length_mm']:.0f}</td><td>{(worst or {}).get('stenosis_pct', 0):.0f}%</td>"
            f"<td>{a['label_conf']:.2f} <span class='muted'>{_e(a['label_method'])}</span></td>"
            f"<td>{flow.get('distal', '-')}</td></tr>")
    scan_flags = "".join(f"<li class='flag'>{_e(f['message'])}</li>" for f in r["scan_flags"]) or \
        "<li class='muted'>none</li>"
    timing = "".join(f"<tr><td>{_e(t['stage'])}</td><td>{t['seconds']:.1f} s</td></tr>" for t in r["timing"])
    truth = ""
    if r.get("truth_lesions"):
        truth = "<h2>Synthetic ground truth</h2><div class='card scroll'><table><tr><th>Vessel</th>" \
                "<th>True %</th><th>Measured %</th><th>Plaque</th></tr>" + "".join(
                    f"<tr><td>{_e(t['vessel'])}</td><td>{t['pct']:.0f}%</td><td>{t.get('measured_pct', '-')}"
                    f"</td><td>{_e(t['plaque'])}</td></tr>" for t in r["truth_lesions"]) + "</table></div>"
    th = cal["thresholds"]
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>HridayMap Report</title>
<style>{CSS}</style></head><body><main>
<div class="banner">{_e(DISCLAIMER)}</div>
<h1>HridayMap coronary report</h1>
<div class="muted">Case {_e(r['case']['id'])} &middot; segmenter: {_e(r['case']['segmenter'])}
 &middot; total {r['total_seconds']:.0f} s</div>
<h2>Arteries</h2><div class="card scroll"><table><tr><th>Artery</th><th>Length mm</th><th>Worst</th>
<th>Label confidence</th><th>Flow ratio (experimental)</th></tr>{''.join(arteries)}</table></div>
<h2>Segments</h2><div class="card scroll"><table><tr><th>Segment</th><th>Length mm</th><th>Max narrowing</th>
<th>Band</th><th>LAP mm&sup3;</th><th>Non-calc mm&sup3;</th><th>Calc mm&sup3;</th><th>Flags</th></tr>
{''.join(rows)}</table></div>
<h2>Narrowings (straightened artery views)</h2><div class="lesions">{''.join(lesion_cards) or
'<span class=muted>No narrowing of 25% or more found.</span>'}</div>
{truth}
<h2>Scan checks</h2><div class="card"><ul>{scan_flags}</ul>
<div class="muted">Aortic blood pool {cal['aorta']['mean']:.0f} &plusmn; {cal['aorta']['std']:.0f} HU.
Thresholds ({_e(th['mode'])}): low-attenuation &lt; {th['lap']:.0f} HU (fixed), non-calcified &lt;
{th['nc_upper']:.0f} HU, calcified &ge; {th['ca_lower']:.0f} HU.</div></div>
<h2>Timing</h2><div class="card"><table>{timing}</table></div>
<p class="muted">Flow ratio is an experimental 1D estimate, not FFR. Plaque wall region is approximate
(outward remodelling is missed). Every flagged segment should be checked on the CPR view.</p>
</main></body></html>"""
    Path(out_path).write_text(doc, encoding="utf-8")
