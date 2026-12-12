"""Does the learned strategy actually work?  A scorecard, not a vibe.

The pipeline writes numbers; this module turns them into explicit, falsifiable
checks with thresholds fixed *before* looking at the run:

  strength      learned evaluation beats the baseline, CI excludes 50%
  efficiency    learned ordering costs <= 40% of the cheap baseline's nodes
  parity        learned ordering costs <= 105% of the hand-tuned ordering
  honesty       ordering does not change playing strength (|score-50%| <= 2 SE)

`evaluate()` can also take a `live` block measured on fresh positions and fresh
match seeds, which is the only way to catch a result that only holds on the
benchmark positions that happened to be published.

Rendering is stdlib only: Markdown for the terminal/README, and a standalone
HTML dashboard with inline CSS/SVG so it opens without a server.
"""
from __future__ import annotations

import datetime
import html
import json
from pathlib import Path

STRENGTH_MIN = 0.55      # score against the classic baseline
EFFICIENCY_MAX = 0.40    # learned/classic nodes at depth 8
PARITY_MAX = 1.05        # learned/hand nodes at depth 8
HONESTY_SE = 2.0         # |score - 50%| <= 2 standard errors


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _fmt_nodes(n: int) -> str:
    return f"{int(n):,}"


def evaluate(results: dict, live: dict | None = None) -> dict:
    """Return the scorecard for one results.json (plus optional live evidence)."""
    matches = results["matches"]
    eff = results["efficiency"]
    m_eval = matches["base_vs_eval"]
    m_ord = matches["base_vs_ord"]

    n_classic = eff["depth8_classic"]["nodes"]
    n_hand = eff["depth8_hand"]["nodes"]
    n_learned = eff["depth8_learned"]["nodes"]
    ratio_classic = n_learned / max(n_classic, 1)
    ratio_hand = n_learned / max(n_hand, 1)
    ord_se = m_ord.get("se", 0.0)

    checks = [
        dict(
            key="strength",
            title="Learned evaluation is stronger",
            detail=(f"{m_eval['wins']}W {m_eval['losses']}L {m_eval['draws']}D "
                    f"({m_eval['score_rate']:.1%} +-{m_eval.get('se', 0) * 100:.1f}%, "
                    f"95% CI [{m_eval['ci'][0]:.0%}, {m_eval['ci'][1]:.0%}], "
                    f"avg diff {m_eval['avg_diff']:+.1f})"),
            value=_fmt_pct(m_eval["score_rate"]),
            threshold=f">= {STRENGTH_MIN:.0%} and CI low > 50%",
            passed=(m_eval["score_rate"] >= STRENGTH_MIN and m_eval["ci"][0] > 0.50),
            core=True,
        ),
        dict(
            key="efficiency",
            title="Learned ordering saves search vs the cheap baseline",
            detail=f"{_fmt_nodes(n_learned)} vs {_fmt_nodes(n_classic)} nodes at depth 8",
            value=f"{ratio_classic:.2f}x",
            threshold=f"<= {EFFICIENCY_MAX:.2f}x",
            passed=ratio_classic <= EFFICIENCY_MAX,
            core=True,
        ),
        dict(
            key="parity",
            title="Learned ordering matches hand-tuning",
            detail=f"{_fmt_nodes(n_learned)} vs {_fmt_nodes(n_hand)} nodes at depth 8",
            value=f"{ratio_hand:.2f}x",
            threshold=f"<= {PARITY_MAX:.2f}x",
            passed=ratio_hand <= PARITY_MAX,
            core=True,
        ),
        dict(
            key="honesty",
            title="Ordering does not change playing strength",
            detail=(f"{m_ord['score_rate']:.1%} +-{ord_se * 100:.1f}% vs the "
                    f"baseline at fixed depth (50% expected)"),
            value=_fmt_pct(m_ord["score_rate"]),
            threshold=f"|score - 50%| <= {HONESTY_SE:g} SE",
            passed=abs(m_ord["score_rate"] - 0.5) <= HONESTY_SE * max(ord_se, 1e-9),
            core=True,
        ),
    ]

    if live:
        nodes = live["nodes"]
        lr_classic = nodes["learned"] / max(nodes["classic"], 1)
        lr_hand = nodes["learned"] / max(nodes["hand"], 1)
        checks.append(dict(
            key="live_nodes",
            title="Ordering advantage holds on fresh positions",
            detail=(f"seed {live['seed']}, {live['positions']} positions never used "
                    f"for training or the published benchmark: "
                    f"learned {_fmt_nodes(nodes['learned'])} nodes at depth "
                    f"{live['depth']}"),
            value=f"{lr_classic:.2f}x classic / {lr_hand:.2f}x hand",
            threshold=f"<= {EFFICIENCY_MAX:.2f}x classic and <= {PARITY_MAX:.2f}x hand",
            passed=(lr_classic <= EFFICIENCY_MAX and lr_hand <= PARITY_MAX),
            core=True,
        ))
        if live.get("match"):
            lm = live["match"]
            checks.append(dict(
                key="live_strength",
                title="Strength advantage holds on fresh games",
                detail=(f"{lm['wins']}W {lm['losses']}L {lm['draws']}D over "
                        f"{lm['games']} games, seed {live['seed']}, depth "
                        f"{lm.get('depth', '?')}"),
                value=_fmt_pct(lm["score_rate"]),
                threshold=f">= {STRENGTH_MIN:.0%}",
                passed=lm["score_rate"] >= STRENGTH_MIN,
                core=True,
            ))

    failed = [c for c in checks if not c["passed"]]
    live_failed = [c for c in failed if c["key"].startswith("live")]
    if not failed:
        verdict = "STRATEGY WORKS"
        tone = "ok"
    elif live_failed:
        verdict = "DOES NOT HOLD OUT OF SAMPLE"
        tone = "bad"
    else:
        verdict = "STRATEGY DOES NOT HOLD"
        tone = "bad"

    meta = results.get("meta", {})
    return dict(
        verdict=verdict,
        tone=tone,
        checks=checks,
        passed=len(checks) - len(failed),
        total=len(checks),
        live=live,
        meta=meta,
        generated=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    )


# --------------------------------------------------------------- markdown ---
def render_markdown(card: dict) -> str:
    m = card["meta"]
    out = [f"# Strategy check: {card['verdict']}", ""]
    out.append(f"_{card['passed']}/{card['total']} criteria passed. "
               f"Configuration: {m.get('games')} eval games, "
               f"{m.get('ord_positions')} ordering positions, "
               f"{m.get('match_games')} matches per pairing at depth "
               f"{m.get('match_depth')}. Generated {card['generated']}._")
    out.append("")
    out.append("| criterion | measured | threshold | result |")
    out.append("|---|---|---|---|")
    for c in card["checks"]:
        out.append(f"| {c['title']} | {c['value']} | {c['threshold']} | "
                   f"**{'PASS' if c['passed'] else 'FAIL'}** |")
    out.append("")
    for c in card["checks"]:
        out.append(f"* **{c['title']}** — {c['detail']}")
    out.append("")
    out.append("Thresholds are fixed in `othello/strategy.py`; the live checks "
               "use fresh positions and match seeds, so a result that only "
               "exists on the published benchmark fails here.")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------- html ---
def _bar(value: int, peak: int, color: str) -> str:
    w = 0 if peak <= 0 else max(2, round(360 * value / peak))
    return (f'<rect x="0" y="0" width="{w}" height="18" rx="4" '
            f'fill="{color}"></rect>')


def render_html(card: dict) -> str:
    m = card["meta"]
    eff = card["live"]["nodes"] if card.get("live") else None
    e = html.escape

    good = "#2ea043"
    bad = "#d1242f"
    accent = good if card["tone"] == "ok" else bad

    rows = []
    for c in card["checks"]:
        color = good if c["passed"] else bad
        state = "PASS" if c["passed"] else "FAIL"
        rows.append(f"""
        <article class="check">
          <header>
            <h2>{e(c['title'])}</h2>
            <span class="state" style="background:{color}22;color:{color};border-color:{color}55">{state}</span>
          </header>
          <p class="detail">{e(c['detail'])}</p>
          <dl>
            <div><dt>measured</dt><dd style="color:{color}">{e(c['value'])}</dd></div>
            <div><dt>threshold</dt><dd>{e(c['threshold'])}</dd></div>
          </dl>
        </article>""")

    bars = ""
    if eff:
        peak = max(eff.values())
        labels = [("classic", eff["classic"], "#8b949e"),
                  ("hand-tuned", eff["hand"], "#58a6ff"),
                  ("learned", eff["learned"], accent)]
        bars = '<section class="panel"><h2>Nodes, fresh positions (depth %d)</h2>' % card["live"]["depth"]
        for name, val, color in labels:
            bars += f"""
            <div class="bar-row">
              <span class="bar-label">{name}</span>
              <svg viewBox="0 0 360 18" preserveAspectRatio="none" class="bar">{_bar(val, peak, color)}</svg>
              <span class="bar-value">{val:,}</span>
            </div>"""
        bars += "</section>"

    live_note = ""
    if card.get("live"):
        live_note = (f"<p class='note'>Live evidence: seed {card['live']['seed']}, "
                     f"{card['live']['positions']} positions, "
                     f"{card['live'].get('match', {}).get('games', 0)} fresh games.</p>")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Strategy check — {e(card['verdict'])}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 15px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
         margin: 0; padding: 32px; background: #0d1117; color: #e6edf3; }}
  main {{ max-width: 880px; margin: 0 auto; }}
  .verdict {{ display: flex; align-items: center; gap: 14px; margin-bottom: 4px; }}
  .verdict h1 {{ font-size: 30px; margin: 0; letter-spacing: .4px; color: {accent}; }}
  .dot {{ width: 12px; height: 12px; border-radius: 50%; background: {accent};
          box-shadow: 0 0 18px {accent}; }}
  .sub {{ color: #8b949e; margin: 6px 0 26px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
  .check {{ border: 1px solid #30363d; border-radius: 12px; padding: 16px 16px 6px;
            background: #161b22; }}
  .check header {{ display: flex; justify-content: space-between; gap: 10px; align-items: flex-start; }}
  .check h2 {{ font-size: 15px; margin: 0 0 8px; }}
  .state {{ font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
            border: 1px solid; letter-spacing: .6px; }}
  .detail {{ color: #8b949e; font-size: 13px; margin: 0 0 12px; }}
  dl {{ display: flex; gap: 24px; margin: 0 0 12px; }}
  dt {{ font-size: 11px; text-transform: uppercase; letter-spacing: .8px; color: #8b949e; }}
  dd {{ margin: 2px 0 0; font-variant-numeric: tabular-nums; font-weight: 600; }}
  .panel {{ border: 1px solid #30363d; border-radius: 12px; background: #161b22;
            padding: 16px; margin-top: 18px; }}
  .panel h2 {{ font-size: 13px; text-transform: uppercase; letter-spacing: .8px;
               color: #8b949e; margin: 0 0 12px; }}
  .bar-row {{ display: grid; grid-template-columns: 90px 1fr 96px; align-items: center;
              gap: 12px; margin: 6px 0; }}
  .bar-label {{ color: #8b949e; font-size: 13px; }}
  .bar {{ width: 100%; height: 18px; }}
  .bar-value {{ text-align: right; font-variant-numeric: tabular-nums; font-size: 13px; }}
  .note {{ color: #8b949e; font-size: 12px; margin-top: 14px; }}
  footer {{ color: #6e7681; font-size: 12px; margin-top: 26px; border-top: 1px solid #21262d;
            padding-top: 14px; }}
  code {{ background: #21262d; padding: 1px 5px; border-radius: 4px; }}
</style></head>
<body><main>
  <div class="verdict"><span class="dot"></span><h1>{e(card['verdict'])}</h1></div>
  <p class="sub">{card['passed']}/{card['total']} criteria passed · configuration:
     {m.get('games')} eval games · {m.get('ord_positions')} ordering positions ·
     {m.get('match_games')} matches/pairing at depth {m.get('match_depth')} · generated {e(card['generated'])}</p>
  <div class="grid">{''.join(rows)}</div>
  {bars}
  {live_note}
  <footer>
    Thresholds live in <code>othello/strategy.py</code>. The live checks use
    positions and match seeds that were never used for training or for the
    published benchmark, so an advantage that only exists on the published
    positions fails here. Reproduce with
    <code>python scripts/strategy_check.py</code>.
  </footer>
</main></body></html>
"""


def write_outputs(directory: Path, card: dict) -> tuple[Path, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    md = directory / "strategy_check.md"
    page = directory / "dashboard.html"
    md.write_text(render_markdown(card), encoding="utf-8")
    page.write_text(render_html(card), encoding="utf-8")
    (directory / "strategy_check.json").write_text(json.dumps(card, indent=1),
                                                   encoding="utf-8")
    return md, page
