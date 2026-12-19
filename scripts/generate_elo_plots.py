"""Generate publication-quality Elo progression PNG & 1-page PDF (Runs 22 -> 80)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def make_charts() -> None:
    # Chronological runs matching docs/ELO_PROGRESSION.pdf + Runs 74..80
    # (label, elo, ci_lo, ci_hi, category)
    # Categories: hist_nn, bug_ppo, hist_search, new_ppo, planner_rust, runpod_v4
    data = [
        ("R22", 1300, 1188, 1412, "hist_nn"),
        ("R26", 1259, 1142, 1376, "hist_nn"),
        ("R28", 1400, 1300, 1498, "hist_nn"),
        ("R29", 1385, 1285, 1484, "hist_nn"),
        ("R31", 824,  700,  1128, "bug_ppo"),
        ("R33", 1372, 1345, 1399, "hist_nn"),
        ("R36", 1354, 1335, 1373, "hist_nn"),
        ("R41", 1327, 1276, 1378, "hist_nn"),
        ("R45", 1362, 1310, 1413, "hist_nn"),
        ("R50", 1322, 1268, 1376, "hist_nn"),
        ("R51", 1400, 1365, 1435, "hist_search"),
        ("R53", 1354, 1318, 1390, "hist_nn"),
        ("R55", 1415, 1318, 1510, "hist_search"),
        ("R56", 1389, 1355, 1423, "hist_search"),
        ("R57", 1354, 1316, 1392, "hist_search"),
        ("R59", 1415, 1318, 1510, "new_ppo"),
        ("R60", 1864, 1756, 1972, "planner_rust"),
        ("R61", 1924, 1753, 2095, "planner_rust"),
        ("R63", 1154, 1009, 1299, "new_ppo"),
        ("R66", 1549, 1490, 1608, "new_ppo"),
        ("R67", 1631, 1580, 1682, "new_ppo"),
        ("R68", 1664, 1612, 1716, "new_ppo"),
        ("R70", 1941, 1865, 2017, "planner_rust"),
        ("R71", 1958, 1880, 2036, "planner_rust"),
        ("R72", 2104, 1990, 2218, "planner_rust"),
        ("R73", 2141, 2045, 2235, "planner_rust"),
        # RunPod + Algorithmic Scaling Series (Runs 74-80, anchored via 4,000-game holdouts + Python locked evals)
        ("R74", 2173, 2158, 2188, "runpod_v4"),
        ("R75", 2182, 2167, 2197, "runpod_v4"),
        ("R76", 2206, 2192, 2220, "runpod_v4"),
        ("R77", 2207, 2193, 2221, "runpod_v4"),
        ("R78", 2218, 2204, 2232, "runpod_v4"),
        ("R79", 2238, 2224, 2252, "runpod_v4"),
        ("R80", 2244, 2222, 2265, "runpod_v4"),
    ]

    xs = np.arange(len(data))
    labels = [d[0] for d in data]

    def draw_axis(ax: plt.Axes) -> None:
        ax.set_facecolor("#F7FAFC")
        ax.grid(True, color="#E2E8F0", linewidth=0.75, zorder=0)

        # Shaded regions
        ax.axvspan(-0.6, 14.5, color="#EDF2F7", alpha=0.55, zorder=0)
        ax.axvspan(14.5, 25.5, color="#E6FFFA", alpha=0.35, zorder=0)
        ax.axvspan(25.5, len(data) - 0.3, color="#FEFCE8", alpha=0.55, zorder=0)
        ax.axvline(14.5, color="#718096", linestyle=":", linewidth=1.2, zorder=1)
        ax.axvline(25.5, color="#B7791F", linestyle=":", linewidth=1.2, zorder=1)
        ax.axhline(1500, color="#C53030", linestyle="--", linewidth=1.8, zorder=2, label="ValueFunctionPlayer (F) = 1500 Elo (50% win rate)")

        # Connect historical line (R22..R59)
        hist_idx = [i for i, d in enumerate(data) if i <= 15]
        ax.plot(
            [xs[i] for i in hist_idx], [data[i][1] for i in hist_idx],
            color="#94A3B8", linewidth=1.6, zorder=2,
        )
        # Connect new PPO line (R59, R63, R66, R67, R68)
        ppo_idx = [i for i, d in enumerate(data) if d[4] == "new_ppo"]
        ax.plot(
            [xs[i] for i in ppo_idx], [data[i][1] for i in ppo_idx],
            color="#0284C7", linewidth=2.4, zorder=3,
        )
        # Connect Planner + Rust NNUE line (R60, R61, R70..R73)
        rust_idx = [i for i, d in enumerate(data) if d[4] == "planner_rust"]
        ax.plot(
            [xs[i] for i in rust_idx], [data[i][1] for i in rust_idx],
            color="#047857", linewidth=2.4, zorder=3,
        )
        # Connect RunPod v3/v4 Born-Again NNUE line (R73..R80)
        rp_idx = [25] + [i for i, d in enumerate(data) if d[4] == "runpod_v4"]
        ax.plot(
            [xs[i] for i in rp_idx], [data[i][1] for i in rp_idx],
            color="#D97706", linewidth=2.8, zorder=4,
        )

        # Plot error bars + markers per category
        styles = {
            "hist_nn":      dict(marker="o", color="#64748B", ms=7,  ec="#475569", label="Historical Neural (Runs 22–53)"),
            "bug_ppo":      dict(marker="X", color="#DC2626", ms=9,  ec="#7F1D1D", label="Run 31 Old PPO (Tanh Bug Collapse)"),
            "hist_search":  dict(marker="s", color="#475569", ms=7,  ec="#1E293B", label="Historical Search Wrappers (Runs 51–57)"),
            "new_ppo":      dict(marker="o", color="#0284C7", ms=8,  ec="#0C4A6E", label="Pure Neural Fixed-ReLU PPO (Runs 59, 63–68)"),
            "planner_rust": dict(marker="D", color="#059669", ms=8,  ec="#064E3B", label="Hidden-Info Planner + Rust NNUE v1/v2 (Runs 60–73)"),
            "runpod_v4":    dict(marker="D", color="#D97706", ms=8,  ec="#78350F", label="SIMD Rust NNUE v3/v4 + Born-Again SWA (Runs 74–80)"),
        }
        seen_cat = set()
        for i, (lbl, elo, lo, hi, cat) in enumerate(data):
            st = styles[cat]
            is_star = lbl in ("R68", "R73", "R80")
            mk = "*" if is_star else st["marker"]
            ms = 14 if lbl == "R80" else (12 if is_star else st["ms"])
            ax.errorbar(
                xs[i], elo,
                yerr=[[max(0, elo - lo)], [max(0, hi - elo)]],
                fmt=mk, color=st["color"], markeredgecolor=st["ec"], markeredgewidth=1.0,
                markersize=ms, ecolor=st["color"], elinewidth=1.2, capsize=3.0, alpha=0.95,
                zorder=6 if is_star else 5,
                label=None if cat in seen_cat else st["label"],
            )
            seen_cat.add(cat)

        # Section headers
        ax.text(7.0, 1145, "Historical Plateau (Runs 22–57): 35 experiments, never beat F",
                ha="center", va="center", fontsize=9.0, style="italic", color="#475569")
        ax.text(20.0, 2390, "Phase 1: Planner + NNUE v1/v2 (R59–73)",
                ha="center", va="center", fontsize=9.2, fontweight="bold", color="#065F46")
        ax.text(29.2, 2390, "Phase 2: v3/v4 + Born-Again (R74–80)",
                ha="center", va="center", fontsize=9.2, fontweight="bold", color="#92400E")

        # Key Callout Annotations
        ax.annotate(
            "Run 31: Old Tanh PPO bug\n824 Elo (2% vs F)",
            xy=(4, 824), xytext=(6.2, 830),
            fontsize=8.3, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#DC2626", lw=1.0),
            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
            zorder=8,
        )
        ax.annotate(
            "Prior Champ (R55 N:)\n1415 Elo (38% vs F)",
            xy=(12, 1415), xytext=(8.6, 1595),
            fontsize=8.3, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#475569", lw=1.0),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2),
            zorder=8,
        )
        ax.annotate(
            "R68 Pure Neural PPO (1M)\n1664 Elo (72% vs F, 0.22 ms!)",
            xy=(21, 1664), xytext=(15.0, 1735),
            fontsize=8.3, fontweight="bold", color="#0369A1",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F0F9FF", ec="#0284C7", lw=1.0),
            arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.2),
            zorder=8,
        )
        ax.annotate(
            "R73 RN v2 (132f Ens5)\n2141 Elo (97.3% vs F, 77.8% vs P)",
            xy=(25, 2141), xytext=(15.2, 2000),
            fontsize=8.2, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec="#059669", lw=1.0),
            arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2, connectionstyle="arc3,rad=0.08"),
            zorder=8,
        )
        ax.annotate(
            "R76 Gen-7 (176f Ens7, 4M rows)\n2206 Elo (81.2% vs P)",
            xy=(28, 2206), xytext=(23.6, 1815),
            fontsize=8.1, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.32", fc="#FFFBEB", ec="#D97706", lw=0.95),
            arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.1, connectionstyle="arc3,rad=0.14"),
            zorder=8,
        )
        ax.annotate(
            "R80 RN v4 GRAND FINALE (224f SWA BA-Ens5 + B24x6)\n"
            "2244 Elo (2222–2265) • 99.3% vs F (298/300; 99.5% r32)\n"
            "84.8% vs P (+298 Elo) • 67.0% vs R73 (+123 Elo) • 20/20 AB:2",
            xy=(32, 2244), xytext=(14.9, 2178),
            fontsize=8.3, fontweight="bold", color="#78350F",
            bbox=dict(boxstyle="round,pad=0.40", fc="#FFFBEB", ec="#B45309", lw=1.4),
            arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.5, connectionstyle="arc3,rad=-0.05"),
            zorder=9,
        )

        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.0, fontweight="bold", rotation=0)
        ax.set_xlim(-0.7, len(data) - 0.2)
        ax.set_ylim(720, 2445)
        ax.set_ylabel("Estimated Elo Rating (Anchored at F = 1500 Elo)", fontsize=10.5, fontweight="bold", color="#1E293B")
        ax.set_xlabel("Experiment (Chronological Run Number)", fontsize=10.5, fontweight="bold", color="#1E293B")
        ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96)

    # 1. Standalone PNG (docs/assets/elo_over_experiments.png)
    fig_png, ax_png = plt.subplots(figsize=(15.2, 6.4), dpi=200)
    fig_png.patch.set_facecolor("white")
    draw_axis(ax_png)
    fig_png.suptitle("Colonist 1v1 Bot Strength (Elo) — Experiment by Experiment (Runs 22 → 80)",
                     fontsize=14.5, fontweight="bold", color="#0F172A", y=0.97)
    fig_png.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.10)
    png_out = Path("docs/assets/elo_over_experiments.png")
    fig_png.savefig(png_out, dpi=200)
    plt.close(fig_png)
    print(f"Wrote {png_out}")

    # 2. Full 1-page Publication PDF (docs/ELO_PROGRESSION.pdf)
    fig_pdf = plt.figure(figsize=(14.5, 9.8), dpi=200)
    fig_pdf.patch.set_facecolor("white")
    gs = fig_pdf.add_gridspec(2, 1, height_ratios=[3.35, 1.45], hspace=0.26, left=0.06, right=0.98, top=0.895, bottom=0.055)

    fig_pdf.text(0.06, 0.955, "Colonist 1v1 Bot Strength (Elo) — Experiment by Experiment (Runs 22 → 80)",
                 fontsize=16.5, fontweight="bold", color="#0F172A")
    fig_pdf.text(0.06, 0.922,
                 "Anchored at ValueFunctionPlayer (F = 1500 Elo) & ColonistPlannerPlayer P V2 (1924 Elo) • 100% Hidden-Information Safe (0.00e+00 adversarial diff)",
                 fontsize=9.5, color="#475569")

    ax_top = fig_pdf.add_subplot(gs[0])
    draw_axis(ax_top)

    ax_tbl = fig_pdf.add_subplot(gs[1])
    ax_tbl.axis("off")

    cols = ["Agent", "Architecture / Method", "Locked vs F", "vs P V2 / R73", "Estimated Elo", "Gain vs R55", "Speed"]
    rows = [
        ["Run 33 DAgger BC (prior neural)", "Pure neural MLP (512×512)", "32.4% (259/800)", "—", "1372 Elo", "—", "0.22 ms"],
        ["Run 55 N: PUCT (prior overall)", "Neural policy + PUCT search", "38.0% (19/50)", "4.0% vs P", "1415 Elo", "baseline", "1.75 ms"],
        ["Run 68 PPO (pure neural champ)", "Pure neural (768×768, 1M p_league)", "72.0% (144/200)", "70% AB:2", "1664 Elo", "+249 Elo", "0.22 ms"],
        ["Run 72 RN v1 (1st Rust NNUE)", "100% Rust Gen-2 96f NNUE + SPSA", "97.0% (291/300)", "74.5% vs P", "2104–2123 Elo", "+708 Elo", "1.31 ms"],
        ["Run 73 RN v2 Ens5 (prior champ)", "100% Rust Gen-3 132f 5-net NNUE", "97.3% (292/300)", "77.8% vs P (4k)", "2125–2145 Elo", "+730 Elo", "8.55 ms"],
        ["Run 76 Gen-7 Ens7 (RunPod v3)", "176f 7-net (512×256 + Aux, 4M rows)", "—", "81.2% vs P (+57 vs R73)", "2206 Elo", "+791 Elo", "~12 ms"],
        ["Run 80 RN v4-Fast (RN:fast:fast)", "224f single 512×192 distil (8.04M)", "10/10 smoke", "val BCE 0.3633 (7× faster)", "~2220 Elo", "+805 Elo", "3.11 ms"],
        ["Run 80 RN v4 BA-Ens5 (CHAMPION)", "224f SWA BA-Ens5 (Ens10, 8.04M) + B24×6", "99.3% (298/300)", "84.8% vs P • 67.0% vs R73", "2222–2265 Elo", "+830 Elo", "21.7 ms"],
    ]

    col_w = [0.225, 0.245, 0.105, 0.165, 0.105, 0.080, 0.075]
    tbl = ax_tbl.table(cellText=rows, colLabels=cols, colWidths=col_w, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.1)
    tbl.scale(1.0, 1.52)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#0F172A")
            cell.set_text_props(color="white", fontweight="bold", fontsize=8.3)
        elif r == 3:  # Run 68 PPO
            cell.set_facecolor("#E0F2FE")
            cell.set_text_props(color="#0369A1", fontweight="bold")
        elif r == 5:  # Run 73 RN v2
            cell.set_facecolor("#ECFDF5")
            cell.set_text_props(color="#065F46", fontweight="bold")
        elif r == 8:  # Run 80 Champion
            cell.set_facecolor("#FEF3C7")
            cell.set_text_props(color="#78350F", fontweight="bold")
        else:
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F8FAFC")
            cell.set_text_props(color="#1E293B")
        if c in (0, 1) and r > 0:
            cell.set_text_props(ha="left")

    fig_pdf.text(
        0.06, 0.015,
        "Formula: Elo = 1500 - 400 · log10(1/p - 1) anchored at F = 1500; Runs 74–80 anchored transitively to P V2 (1924 Elo) via 4,000-game Rust holdouts & confirmed on Python dev r103 (n=400) + locked final r31/r32 (n=300).",
        fontsize=7.8, color="#64748B",
    )

    pdf_out = Path("docs/ELO_PROGRESSION.pdf")
    fig_pdf.savefig(pdf_out, format="pdf")
    plt.close(fig_pdf)
    print(f"Wrote {pdf_out}")


if __name__ == "__main__":
    make_charts()
