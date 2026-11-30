"""
FallGuard AI - PDF Report & CSV Export
"""

import csv
import io
import logging
from datetime import datetime
from typing import List

logger = logging.getLogger(__name__)


def export_events_csv(events: list) -> bytes:
    """Return CSV bytes for a list of Event dicts."""
    output = io.StringIO()
    if not events:
        return b''
    fieldnames = ['event_id','timestamp','event_type','activity_label','is_fall',
                  'confidence_total','body_angle','velocity','context_surface','detected_objects']
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader()
    for e in events:
        writer.writerow(e)
    return output.getvalue().encode('utf-8')


def generate_pdf_report(events: list, user: dict, period: str = 'Monthly') -> bytes:
    """Generate a PDF report using weasyprint if available, otherwise matplotlib PdfPages."""
    html = _build_report_html(events, user, period)
    try:
        from weasyprint import HTML
        return HTML(string=html).write_pdf()
    except Exception:
        pass

    try:
        return _build_report_pdf_matplotlib(events, user, period)
    except Exception as e:
        logger.warning("PDF generation failed (%s) — returning HTML bytes", e)
        return html.encode('utf-8')


def _build_report_pdf_matplotlib(events: list, user: dict, period: str) -> bytes:
    """Render a clean multi-page A4 vector PDF using matplotlib PdfPages."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    fall_events  = [e for e in events if e.get('is_fall')]
    total_events = len(events)
    fall_count   = len(fall_events)
    avg_conf     = (sum(e.get('confidence_total', 0) for e in fall_events) / fall_count) if fall_count else 0

    rows = []
    for e in events[:200]:
        ts    = (e.get('timestamp') or '')[:19].replace('T', ' ') or '—'
        atype = e.get('activity_label') or '—'
        conf  = f"{e.get('confidence_total', 0):.0%}"
        is_f  = 'FALL' if e.get('is_fall') else 'Normal'
        rows.append((ts, atype, conf, is_f))

    rows_per_page = 32
    chunks = [rows[i:i + rows_per_page] for i in range(0, len(rows), rows_per_page)] or [[]]

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for page_idx, chunk in enumerate(chunks):
            fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
            ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')

            y = 0.97
            if page_idx == 0:
                ax.text(0.0, y, f"FallGuard AI — {period} Report",
                        fontsize=18, fontweight='bold', color='#e94560', va='top')
                y -= 0.035
                gen_str = datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')
                user_name = (user or {}).get('full_name') or (user or {}).get('username') or '—'
                ax.text(0.0, y, f"Generated: {gen_str}   |   User: {user_name}",
                        fontsize=9.5, color='#444444', va='top')
                y -= 0.045

                # Summary boxes
                stats = [
                    ("Total Events", str(total_events), '#0f3460'),
                    ("Falls Detected", str(fall_count), '#e94560'),
                    ("Avg Confidence", f"{avg_conf:.0%}", '#0f3460'),
                ]
                box_w = 0.29
                for idx, (lbl, val, col) in enumerate(stats):
                    bx = idx * 0.34
                    rect = plt.Rectangle((bx, y - 0.065), box_w, 0.065,
                                         facecolor='#f0f4ff', edgecolor='#d0dcf5', linewidth=0.8)
                    ax.add_patch(rect)
                    ax.text(bx + box_w / 2, y - 0.022, val,
                            fontsize=14, fontweight='bold', color=col, ha='center', va='center')
                    ax.text(bx + box_w / 2, y - 0.050, lbl,
                            fontsize=8.5, color='#555555', ha='center', va='center')
                y -= 0.095
                ax.text(0.0, y, "Event Log", fontsize=13, fontweight='bold', color='#0f3460', va='top')
                y -= 0.032
            else:
                ax.text(0.0, y, f"FallGuard AI — Event Log (Page {page_idx + 1})",
                        fontsize=12, fontweight='bold', color='#0f3460', va='top')
                y -= 0.04

            # Table header
            hdr_h = 0.028
            ax.add_patch(plt.Rectangle((0.0, y - hdr_h), 1.0, hdr_h, facecolor='#0f3460'))
            cols = [(0.02, "Timestamp"), (0.36, "Activity"), (0.64, "Confidence"), (0.84, "Type")]
            for cx, title in cols:
                ax.text(cx, y - hdr_h / 2, title, fontsize=9, fontweight='bold',
                        color='white', va='center')
            y -= hdr_h

            row_h = 0.024
            if not chunk:
                ax.text(0.5, y - 0.03, "No events recorded.", fontsize=10,
                        color='#777777', ha='center', va='center')
            else:
                for r_idx, (ts, atype, conf, is_f) in enumerate(chunk):
                    if r_idx % 2 == 1:
                        ax.add_patch(plt.Rectangle((0.0, y - row_h), 1.0, row_h, facecolor='#f8f9fc'))
                    ax.plot([0.0, 1.0], [y - row_h, y - row_h], color='#e2e6ef', linewidth=0.5)
                    ty = y - row_h / 2
                    ax.text(0.02, ty, ts, fontsize=8.5, color='#1a1a2e', va='center')
                    ax.text(0.36, ty, atype, fontsize=8.5, color='#1a1a2e', va='center')
                    ax.text(0.64, ty, conf, fontsize=8.5, color='#1a1a2e', va='center')
                    tcol = '#e94560' if is_f == 'FALL' else '#2e8b57'
                    ax.text(0.84, ty, is_f, fontsize=8.5, fontweight='bold', color=tcol, va='center')
                    y -= row_h

            ax.text(0.0, 0.01,
                    f"FallGuard AI Healthcare Monitoring Platform — Confidential   (Page {page_idx + 1}/{len(chunks)})",
                    fontsize=8, color='#888888', va='bottom')
            pdf.savefig(fig)
            plt.close(fig)

    return buf.getvalue()


def _build_report_html(events: list, user: dict, period: str) -> str:
    fall_events  = [e for e in events if e.get('is_fall')]
    total_events = len(events)
    fall_count   = len(fall_events)
    avg_conf     = (sum(e.get('confidence_total', 0) for e in fall_events) / fall_count) if fall_count else 0
    rows = ''
    for e in events[:50]:
        ts    = e.get('timestamp','')[:19] if e.get('timestamp') else ''
        atype = e.get('activity_label','—')
        conf  = f"{e.get('confidence_total',0):.0%}"
        is_f  = '🚨 FALL' if e.get('is_fall') else '✅ Normal'
        rows += f"<tr><td>{ts}</td><td>{atype}</td><td>{conf}</td><td>{is_f}</td></tr>"

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  body{{font-family:Arial;margin:40px;color:#1a1a2e}}
  h1{{color:#e94560}} h2{{color:#0f3460}}
  table{{width:100%;border-collapse:collapse;margin-top:20px}}
  th{{background:#0f3460;color:white;padding:10px;text-align:left}}
  td{{padding:8px;border-bottom:1px solid #ddd}}
  .stat{{display:inline-block;background:#f0f4ff;border-radius:8px;padding:15px 25px;margin:10px;text-align:center}}
  .stat .val{{font-size:2em;font-weight:bold;color:#e94560}}
</style></head><body>
<h1>FallGuard AI — {period} Report</h1>
<p>Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M')} UTC &nbsp;|&nbsp; User: {user.get('full_name','—')}</p>
<div>
  <div class="stat"><div class="val">{total_events}</div>Total Events</div>
  <div class="stat"><div class="val">{fall_count}</div>Falls Detected</div>
  <div class="stat"><div class="val">{avg_conf:.0%}</div>Avg Confidence</div>
</div>
<h2>Event Log</h2>
<table><thead><tr><th>Timestamp</th><th>Activity</th><th>Confidence</th><th>Type</th></tr></thead>
<tbody>{rows}</tbody></table>
<p style="margin-top:40px;color:#999;font-size:11px">
FallGuard AI Healthcare Monitoring Platform — Confidential
</p></body></html>"""
