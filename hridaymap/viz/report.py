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


STATUS = {"present": ("bad", "Present"), "absent": ("ok", "Absent"),
          "not_assessed": ("muted", "Not assessed"), "experimental": ("muted", "Experimental")}


def _tick(v):
    if v is None or isinstance(v, str):
        return "<span class='muted'>n/a</span>"
    return "<b class='bad'>yes</b>" if v else "<span class='muted'>no</span>"


def _plaque_result(p):
    if not p.get("scored", True):
        return f"<span class='muted'>not scored ({_e(p.get('unscored_reason') or 'non-diagnostic')})</span>"
    return "<b>High-risk features (experimental)</b>" if p["high_risk"] else _e(p["composition"])


def _risk_section(risk):
    if not risk:
        return ""
    if not risk.get("reportable", True):
        return (f'<h2>Research markers withheld</h2><div class="card">'
                f'<b>CAD-RADS not reportable</b><p>{_e(risk["summary"])}</p></div>')
    rows = "".join(
        f"<tr><td>{_e(m['name'])}</td><td>{_e(m['display'])}"
        f"{'<div class=muted>' + _e(m['note']) + '</div>' if m.get('note') else ''}</td>"
        f"<td>{_e(m['threshold'])}</td>"
        f"<td class='{STATUS[m['status']][0]}'>{STATUS[m['status']][1]}</td>"
        f"<td class='muted'>{_e(m['source'])}</td></tr>" for m in risk["markers"])
    plaque_rows = "".join(
        f"<tr><td><b>{_e(p['segment'])}</b> <span class='muted'>{p['s0']:.0f}-{p['s1']:.0f} mm</span></td>"
        f"<td>{p['stenosis_pct']:.1f}%</td><td>{_tick(p['features']['low_attenuation'])}</td>"
        f"<td>{_tick(p['features']['positive_remodelling'])}"
        f"{' <span class=muted>(' + format(p['remodelling_index'], '.2f') + ')</span>' if p.get('remodelling_index') else ''}</td>"
        f"<td>{_tick(p['features']['spotty_calcium'])}</td>"
        f"<td>{_plaque_result(p)}</td></tr>"
        for p in risk["plaques"]) or "<tr><td colspan=6 class='muted'>No plaque found.</td></tr>"
    b = risk["burden"]
    scores = (f"SIS {risk['sis']}, SSS {risk['sss']}, Leiden score {risk['leiden']:.1f}, total plaque "
              f"{b['total_plaque_mm3']:.0f} mm&sup3;, percent atheroma volume {b['percent_atheroma_volume']:.1f}% "
              f"(coronary dominance assumed {_e(risk['dominance_assumed'])})")
    excluded = b.get("excluded_plaque_mm3", 0)
    if excluded:
        scores += f". {excluded:.0f} mm&sup3; in non-diagnostic segments is listed but not scored"
    return f"""<h2>Heart-attack risk markers</h2>
<div class="card"><div style="font-size:20px;font-weight:700">CAD-RADS {_e(risk['cadrads'])}</div>
<div class="muted">{_e(risk['summary'])}. {scores}.</div>
<p class="flag">{_e(risk['disclaimer'])}</p></div>
<div class="card scroll"><table><tr><th>Marker</th><th>This scan</th><th>Threshold</th><th>Status</th>
<th>Source</th></tr>{rows}</table></div>
<div class="card scroll"><table><tr><th>Plaque</th><th>Narrowing</th><th>Low-attenuation</th>
<th>Positive remodelling</th><th>Spotty calcium</th><th>Result</th></tr>{plaque_rows}</table>
<div class="muted">High-risk plaque = 2 or more features in one plaque (CAD-RADS 2.0). It is experimental here:
not validated on real scans, and left out of the CAD-RADS line. Napkin-ring sign is
not assessed.</div></div>"""


def render_report(results, out_path, image_dir):
    r = results
    cal = r["calibration"]
    rows = []
    for seg in r["segments"]:
        pq = seg.get("plaque") or {}
        sev = seg["max_stenosis_pct"]
        cls = "bad" if not seg.get("nondiagnostic") and sev >= 50 else ""
        flags = "<br>".join(f"<span class='flag'>{_e(f['message'])}</span>" for f in seg["flags"]) or \
            "<span class='muted'>none</span>"
        rows.append(f"<tr><td><b>{_e(seg['name'])}</b></td><td>{seg['length_mm']:.0f}</td>"
                    + (f"<td class='muted'>non-diagnostic</td><td>-</td>" if seg.get("nondiagnostic") else
                       f"<td class='{cls}'>{sev:.1f}%</td><td>{_e(seg['band'])}</td>")
                    + f"<td>{pq.get('low_attenuation', 0):.1f}</td><td>{pq.get('noncalcified', 0):.1f}</td>"
                    f"<td>{pq.get('calcified', 0):.1f}</td><td>{flags}</td></tr>")
    side_branches = {a["name"] for a in r["arteries"] if a["kind"] == "side"}
    lesion_cards = []
    for les in r["lesions"]:
        if les["stenosis_pct"] < 25:
            continue
        src = _img(Path(image_dir) / les["snapshot"]) if les.get("snapshot") else ""
        img = f"<img src='{src}' alt='Straightened view of the narrowing'>" if src else ""
        origin = "branch origin" if les["artery"] in side_branches else "ostium"
        lesion_cards.append(
            f"<div class='lesion'>{img}"
            f"<div><b>{_e(les['segment'])}</b> &middot; {les['s_mm']:.1f} mm from {origin}</div>"
            f"<div class='{'bad' if les.get('graded', True) and les['stenosis_pct'] >= 50 else ''}'>{les['stenosis_pct']:.1f}% "
            f"({_e(les['band'])})</div><div class='muted'>min {les['d_min_mm']:.2f} mm / ref "
            f"{les['d_ref_mm']:.2f} mm</div>"
            + ("<div class='flag'>On a bridged gap: may be an artefact</div>" if les.get("at_bridged_gap") else "")
            + ("" if les.get("graded", True) else
               f"<div class='flag'>{_e(les.get('ungraded_reason') or 'Reference on one side only')}: not graded</div>")
            + "</div>")
    arteries = []
    for a in r["arteries"]:
        worst = a.get("worst")
        flow = a.get("flow") or {}
        worst_text = (f"{worst['stenosis_pct']:.1f}%" if worst else
                      "Not assessable" if a.get("incomplete") else "0%")
        arteries.append(
            f"<tr><td><b>{_e(a['name'])}</b>{' <span class=muted>(' + _e(a['parent']) + ')</span>' if a['parent'] else ''}</td>"
            f"<td>{a['length_mm']:.0f}</td><td>{worst_text}</td>"
            f"<td>{a['label_conf']:.2f} <span class='muted'>{_e(a['label_method'])}</span></td>"
            f"<td>{_e(flow.get('distal') if flow.get('distal') is not None else (flow.get('note') or '-'))}</td></tr>")
    scan_flags = "".join(f"<li class='flag'>{_e(f['message'])}</li>" for f in r["scan_flags"]) or \
        "<li class='muted'>no scan-level contrast problem found</li>"
    rel = r.get("reliability") or {"verdict": "usable", "reasons": []}
    verdict_text = {"usable": "Result usable: no plausibility check failed",
                    "limited": "Result limited: check the points below before relying on it",
                    "unreliable": "Result NOT reliable: CAD-RADS and risk markers are withheld"}[rel["verdict"]]
    reasons = list(rel["reasons"]) + [w for w in r.get("warnings", [])]
    reliability = (f"<div class='card {'bad' if rel['verdict'] == 'unreliable' else ''}'>"
                   f"<div style='font-size:18px;font-weight:700'>{_e(verdict_text)}</div>"
                   + ("<ul>" + "".join(f"<li class='flag'>{_e(x)}</li>" for x in reasons) + "</ul>" if reasons else "")
                   + "</div>")
    timing = "".join(f"<tr><td>{_e(t['stage'])}</td><td>{t['seconds']:.1f} s</td></tr>" for t in r["timing"])
    truth = ""
    if r.get("truth_lesions"):
        truth = "<h2>Synthetic ground truth</h2><div class='card scroll'><table><tr><th>Vessel</th>" \
                "<th>True %</th><th>Measured %</th><th>Plaque</th></tr>" + "".join(
                    f"<tr><td>{_e(t['vessel'])}</td><td>{t['pct']:.0f}%</td><td>{t.get('measured_pct', '-')}"
                    f"</td><td>{_e(t['plaque'])}</td></tr>" for t in r["truth_lesions"]) + "</table></div>"
    no_lesions = ("No narrowing of 25% or more found." if rel.get("reportable", True)
                  and not any(s.get("nondiagnostic") for s in r["segments"])
                  else "No qualifying snapshots. Incomplete measurements cannot exclude narrowing.")
    risk_html = _risk_section(r.get("risk"))
    th = cal["thresholds"]
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>HridayMap Report</title>
<style>{CSS}</style></head><body><main>
<div class="banner">{_e(DISCLAIMER)}</div>
<h1>HridayMap coronary report</h1>
<div class="muted">Case {_e(r['case']['id'])} &middot; segmenter: {_e(r['case']['segmenter'])}
 &middot; total {r['total_seconds']:.0f} s</div>
{reliability}
<h2>Arteries</h2><div class="card scroll"><table><tr><th>Artery</th><th>Length mm</th><th>Worst</th>
<th>Label confidence</th><th>Flow ratio (experimental)</th></tr>{''.join(arteries)}</table></div>
{risk_html}
<h2>Segments</h2><div class="card scroll"><table><tr><th>Segment</th><th>Length mm</th><th>Max narrowing</th>
<th>Band</th><th>LAP mm&sup3;</th><th>Non-calc mm&sup3;</th><th>Calc mm&sup3;</th><th>Flags</th></tr>
{''.join(rows)}</table></div>
<h2>Narrowings (straightened artery views)</h2><div class="lesions">{''.join(lesion_cards) or
'<span class=muted>' + no_lesions + '</span>'}</div>
{truth}
<h2>Scan checks</h2><div class="card"><ul>{scan_flags}</ul>
<div class="muted">Aortic blood pool {cal['aorta']['mean']:.0f} &plusmn; {cal['aorta']['std']:.0f} HU.
Thresholds ({_e(th['mode'])}): low-attenuation &lt; {th['lap']:.0f} HU (fixed), non-calcified &lt;
{th['nc_upper']:.0f} HU, calcified &ge; {th['ca_lower']:.0f} HU.</div></div>
<h2>Timing</h2><div class="card"><table>{timing}</table></div>
<p class="muted">Flow ratio is an experimental 1D estimate, not FFR. The plaque wall region follows the
measured outer wall where the vessel bulges outward and the reference wall elsewhere, so it is approximate
where the outer wall cannot be measured (e.g. arteries lying on muscle). Every flagged segment should be
checked on the CPR view.</p>
</main></body></html>"""
    Path(out_path).write_text(doc, encoding="utf-8")
