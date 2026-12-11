"""Script to generate a pristine, publication-grade 3-Row Pipeline architecture diagram.
Refined spacing and text alignment for 100% publication perfection.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

OUTPUT_DIR = Path(r"C:\Users\KCC\Desktop\nlp_project\TruthLens1\results\paper_figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def generate_3row_clean_architecture():
    # Dimensions: 7.5 x 4.6 inches (Ideal IEEE double-column / full-width paper figure)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
    })

    # Color Palette - Professional Academic
    ROW_BG = "#F8FAFC"
    ROW_BORDER = "#E2E8F0"
    
    C_BLUE_BG = "#EFF6FF"
    C_BLUE_BORDER = "#2563EB"
    
    C_AMBER_BG = "#FFFBEB"
    C_AMBER_BORDER = "#D97706"
    
    C_PURPLE_BG = "#FAF5FF"
    C_PURPLE_BORDER = "#7C3AED"
    
    C_GREEN_BG = "#F0FDF4"
    C_GREEN_BORDER = "#16A34A"
    
    C_ROSE_BG = "#FFF1F2"
    C_ROSE_BORDER = "#E11D48"
    
    C_SLATE_BG = "#F1F5F9"
    C_SLATE_BORDER = "#475569"

    TEXT_DARK = "#0F172A"
    TEXT_MUTED = "#64748B"
    ARROW_COLOR = "#334155"

    def draw_row_backdrop(x, y, w, h, label):
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.5,rounding_size=1.2",
            facecolor=ROW_BG, edgecolor=ROW_BORDER,
            linewidth=1.0, linestyle="--", zorder=1
        )
        ax.add_patch(box)
        # Stage badge
        ax.text(
            x + 1.8, y + h - 2.8, label,
            ha="left", va="center", fontsize=7.2, fontweight="bold",
            color="#475569", zorder=2
        )

    def draw_node(x, y, w, h, title, bg, border, subtitle=""):
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.4,rounding_size=1.0",
            facecolor=bg, edgecolor=border, linewidth=1.1, zorder=3
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(
                x + w/2, y + h/2 + 1.2, title,
                ha="center", va="center", fontsize=7.1,
                fontweight="bold", color=TEXT_DARK, zorder=4
            )
            ax.text(
                x + w/2, y + h/2 - 1.4, subtitle,
                ha="center", va="center", fontsize=5.6,
                color=TEXT_MUTED, zorder=4, multialignment="center"
            )
        else:
            ax.text(
                x + w/2, y + h/2, title,
                ha="center", va="center", fontsize=7.1,
                fontweight="bold", color=TEXT_DARK, zorder=4,
                multialignment="center"
            )

    def arrow(x1, y1, x2, y2, rad=0.0):
        if rad == 0.0:
            ax.annotate(
                "", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>", color=ARROW_COLOR,
                    lw=1.1, mutation_scale=9
                ),
                zorder=5
            )
        else:
            ax.annotate(
                "", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>", color=ARROW_COLOR,
                    lw=1.1, mutation_scale=9,
                    connectionstyle=f"arc3,rad={rad}"
                ),
                zorder=5
            )

    def draw_stepped_arrow(pts):
        """Draw an orthogonal connecting line across rows with an arrow head at the end."""
        for i in range(len(pts) - 2):
            ax.plot([pts[i][0], pts[i+1][0]], [pts[i][1], pts[i+1][1]], color=ARROW_COLOR, lw=1.1, zorder=5)
        # Last segment with arrow
        p_prev = pts[-2]
        p_last = pts[-1]
        ax.annotate(
            "", xy=p_last, xytext=p_prev,
            arrowprops=dict(
                arrowstyle="-|>", color=ARROW_COLOR,
                lw=1.1, mutation_scale=9
            ),
            zorder=5
        )

    # ==============================================================================
    # ROW 1: CLAIM EXTRACTION & DECOMPOSITION (Y: 69 to 98)
    # ==============================================================================
    draw_row_backdrop(1.5, 69, 97, 29, "STAGE 1: INPUT PROCESSING & CLAIM DECOMPOSITION")

    draw_node(3.5, 74, 20.5, 14, "User Input", C_SLATE_BG, C_SLATE_BORDER, subtitle="Social Media Text (Raw)")
    arrow(24.5, 81, 27.5, 81)

    draw_node(28, 74, 20.5, 14, "Claim Extraction", C_BLUE_BG, C_BLUE_BORDER, subtitle="Isolate Factual Claim")
    arrow(49, 81, 52, 81)

    draw_node(52.5, 74, 21.5, 14, "Claim Decomposition", C_BLUE_BG, C_BLUE_BORDER, subtitle="Split into Atomic Units")
    arrow(74.5, 81, 77.5, 81)

    draw_node(78, 74, 19, 14, "Atomic Claims", C_BLUE_BG, C_BLUE_BORDER, subtitle="{c_1, c_2, ..., c_k}")

    # Stepped arrow connecting Row 1 (Atomic Claims) down to Row 2 (Dual Retrieval)
    draw_stepped_arrow([
        (87.5, 73.5),
        (87.5, 67.2),
        (2.0, 67.2),
        (2.0, 50.5),
        (3.0, 50.5)
    ])

    # ==============================================================================
    # ROW 2: DUAL-STREAM RETRIEVAL, EVIDENCE COLLECTION & NLI (Y: 36 to 66)
    # ==============================================================================
    draw_row_backdrop(1.5, 36, 97, 30, "STAGE 2: DUAL-STREAM RETRIEVAL & CROSS-LINGUAL NLI")

    # Dual Retrieval (Left side of Row 2)
    draw_node(3.5, 52, 23.5, 9.5, "Historical Retrieval", C_AMBER_BG, C_AMBER_BORDER, subtitle="FactDrill (BM25 + FAISS)")
    draw_node(3.5, 39, 23.5, 9.5, "Real-Time Web Retrieval", C_AMBER_BG, C_AMBER_BORDER, subtitle="Live Search + Scraping")

    # Branch arrow into both streams
    arrow(2.0, 56.75, 3.2, 56.75)
    arrow(2.0, 43.75, 3.2, 43.75)

    # Merge Dual Retrieval into Evidence Collection
    arrow(27.5, 56.75, 33.5, 50.0, rad=-0.08)
    arrow(27.5, 43.75, 33.5, 50.0, rad=0.08)

    draw_node(34, 43, 18, 14, "Evidence Collection", C_AMBER_BG, C_AMBER_BORDER, subtitle="Merged Candidate Pool")
    arrow(52.5, 50, 55.5, 50)

    draw_node(56, 43, 19.5, 14, "Evidence Ranking", C_AMBER_BG, C_AMBER_BORDER, subtitle="Multilingual E5 Passage Re-rank")
    arrow(76, 50, 79.5, 50)

    draw_node(80, 43, 17, 14, "XLM-RoBERTa NLI", C_PURPLE_BG, C_PURPLE_BORDER, subtitle="Entail / Neutral / Contradict")

    # Stepped arrow connecting Row 2 (XLM-RoBERTa NLI) down to Row 3 (Multi-Criteria Scoring)
    draw_stepped_arrow([
        (88.5, 42.5),
        (88.5, 34.2),
        (2.0, 34.2),
        (2.0, 16.5),
        (3.0, 16.5)
    ])

    # ==============================================================================
    # ROW 3: HEURISTIC AGGREGATION, FINAL VERDICT & RAG EXPLANATION (Y: 2 to 33)
    # ==============================================================================
    draw_row_backdrop(1.5, 2, 97, 31, "STAGE 3: MULTI-CRITERIA RESOLUTION, VERDICT & RAG EXPLANATION")

    # 3 Parallel Pillars: Temporal, Source Credibility, Conflict Resolution
    draw_node(3.5, 22.0, 23.5, 6.8, "Temporal Analysis", C_GREEN_BG, C_GREEN_BORDER, subtitle="Recency Decay s_temp = e^(-Δt/180)")
    draw_node(3.5, 13.5, 23.5, 6.8, "Source Credibility", C_GREEN_BG, C_GREEN_BORDER, subtitle="Authoritative Domain Multipliers")
    draw_node(3.5, 5.0, 23.5, 6.8, "Conflict Resolution", C_GREEN_BG, C_GREEN_BORDER, subtitle="Weighted Gate & Opposing Signals")

    # Branch into the 3 pillars
    arrow(2.0, 25.4, 3.2, 25.4)
    arrow(2.0, 16.9, 3.2, 16.9)
    arrow(2.0, 8.4, 3.2, 8.4)

    # Pillars merge into Evidence Aggregation
    arrow(27.5, 25.4, 33.2, 15.5, rad=-0.08)
    arrow(27.5, 16.9, 33.2, 15.5)
    arrow(27.5, 8.4, 33.2, 15.5, rad=0.08)

    draw_node(33.5, 8.5, 18, 14, "Evidence Aggregation", C_GREEN_BG, C_GREEN_BORDER, subtitle="w_i = Rel · NLI · Rec · Cred")
    arrow(51.8, 15.5, 54.5, 15.5)

    draw_node(55, 8.5, 19, 14, "Final Verdict", C_ROSE_BG, C_ROSE_BORDER, subtitle="SUPPORTED / CONTRADICTED\n/ INSUFFICIENT_EVIDENCE")
    arrow(74.4, 15.5, 77.2, 15.5)

    draw_node(77.5, 16.5, 19.5, 12.5, "RAG-Based Explanation", C_ROSE_BG, C_ROSE_BORDER, subtitle="Grounded Synthesis")
    arrow(87.25, 16.5, 87.25, 12.8)

    draw_node(77.5, 4.0, 19.5, 8.2, "Traceable Output", C_SLATE_BG, C_SLATE_BORDER, subtitle="Verification Log & Audit Trail")

    out_path = OUTPUT_DIR / "fig1_concise_system_architecture.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Pristine 3-Row Architecture Saved: {out_path}")

if __name__ == "__main__":
    generate_3row_clean_architecture()
