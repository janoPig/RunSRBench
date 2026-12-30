"""Audited peer-reviewed literature baselines, protocol notes, and bibliographic citations (2004-2026).

Used by `benchmarks/generate_report.py` and `scripts/summarize_results.py` to place live
HROCH2 benchmark runs in transparent, citation-backed context alongside both in-run baselines
(executed on the exact same splits) and published numbers from recent literature.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Citation:
    key: str
    short: str
    authors: str
    year: int
    title: str
    venue: str
    url: str

    def md_inline(self) -> str:
        return f"[{self.short}]({self.url})"

    def md_full(self) -> str:
        return f"- **[{self.short}]** {self.authors} ({self.year}). *{self.title}*. {self.venue}. [{self.url}]({self.url})"


CITATIONS: dict[str, Citation] = {
    "srbench2021": Citation(
        key="srbench2021",
        short="La Cava et al., NeurIPS 2021",
        authors="W. La Cava, P. Orzechowski, B. Burlacu, F. O. de Franca, M. Virgolin, Y. Jin, M. Kommenda, J. H. Moore",
        year=2021,
        title="Contemporary Symbolic Regression Methods and their Relative Performance",
        venue="NeurIPS 2021 Datasets and Benchmarks Track",
        url="https://arxiv.org/abs/2107.14351",
    ),
    "srbench2025": Citation(
        key="srbench2025",
        short="Aldeia et al., GECCO 2025",
        authors="G. S. I. Aldeia, H. Zhang, G. Bomarito, M. Cranmer, A. Fonseca, B. Burlacu, W. G. La Cava, F. O. de Franca",
        year=2025,
        title="Call for Action: towards the next generation of symbolic regression benchmark",
        venue="GECCO 2025 Companion (SRBench 2025)",
        url="https://arxiv.org/abs/2505.03977",
    ),
    "gecco2022": Citation(
        key="gecco2022",
        short="de Franca et al., IEEE TEVC 2024 / GECCO 2022",
        authors="F. O. de Franca, M. Virgolin, M. Kommenda, M. S. Majumder, M. Cranmer, G. Espada, L. Ingelse, A. Fonseca, M. Landajuela, B. Petersen, R. Glatt, N. Mundhenk, C. S. Lee, J. D. Hochhalter, D. L. Randall, P. Kamienny, H. Zhang, G. Dick, A. Simon, B. Burlacu, J. Kasak, M. Machado, C. Wilstrup, W. G. La Cava",
        year=2024,
        title="SRBench++: Principled Benchmarking of Symbolic Regression With Domain-Expert Interpretation",
        venue="IEEE Transactions on Evolutionary Computation (GECCO 2022 SRBench Competition)",
        url="https://doi.org/10.1109/TEVC.2024.3385681",
    ),
    "gecco2022_zenodo": Citation(
        key="gecco2022_zenodo",
        short="La Cava et al., Zenodo 2022 (6842176)",
        authors="W. G. La Cava, F. O. de Franca, M. Virgolin, M. Kommenda, M. S. Majumder, M. Cranmer",
        year=2022,
        title="Results files from the 2022 SRBench Competition: Interpretable Symbolic Regression for Data Science",
        venue="Zenodo Archive (DOI: 10.5281/zenodo.6842176)",
        url="https://zenodo.org/records/6842176",
    ),
    "gecco_zenodo": Citation(
        key="gecco_zenodo",
        short="de Franca et al., Zenodo 2023",
        authors="F. O. de Franca, M. Virgolin, P.-A. Kamienny, G. Bomarito",
        year=2023,
        title="SRBench Competition 2023 - Datasets, Scripts, and Results",
        venue="Zenodo Archive",
        url="https://zenodo.org/records/8283005",
    ),
    "digen2022": Citation(
        key="digen2022",
        short="Orzechowski & Moore, Sci. Adv. 2022",
        authors="P. Orzechowski, J. H. Moore",
        year=2022,
        title="Generative and reproducible benchmarks for comprehensive evaluation of machine learning classifiers",
        venue="Science Advances, 8(47), eabl4747",
        url="https://doi.org/10.1126/sciadv.abl4747",
    ),
    "pmlb2021": Citation(
        key="pmlb2021",
        short="Romano et al., BioData Min. 2022",
        authors="J. D. Romano, T. T. Le, W. La Cava, J. T. Gregg, D. J. Goldberg, P. Chakraborty, N. L. Ray, D. Himmelstein, W. Fu, J. H. Moore",
        year=2022,
        title="PMLB v1.0: an open-source dataset collection for benchmarking machine learning methods",
        venue="Bioinformatics, 38(3), 878-880",
        url="https://doi.org/10.1093/bioinformatics/btab727",
    ),
    "apo2025": Citation(
        key="apo2025",
        short="Fong & Motani, ICML 2025",
        authors="K. S. Fong, M. Motani",
        year=2025,
        title="Pareto-Optimal Fronts for Benchmarking Symbolic Regression Algorithms",
        venue="Proceedings of the 42nd International Conference on Machine Learning (PMLR v267)",
        url="https://proceedings.mlr.press/v267/fong25b.html",
    ),
    "srsd2024": Citation(
        key="srsd2024",
        short="Matsubara et al., DMLR 2024",
        authors="Y. Matsubara, N. Chiba, R. Igarashi, Y. Ushiku",
        year=2024,
        title="Rethinking Symbolic Regression Datasets and Benchmarks for Scientific Discovery",
        venue="Journal of Data-centric Machine Learning Research (arXiv:2206.10540)",
        url="https://arxiv.org/abs/2206.10540",
    ),
    "llmsrbench2025": Citation(
        key="llmsrbench2025",
        short="Shojaee et al., ICML 2025",
        authors="P. Shojaee, N.-H. Nguyen, K. Meidani, A. B. Farimani, K. D. Doan, C. K. Reddy",
        year=2025,
        title="LLM-SRBench: A New Benchmark for Scientific Equation Discovery with Large Language Models",
        venue="ICML 2025 Oral (arXiv:2504.10415)",
        url="https://arxiv.org/abs/2504.10415",
    ),
    "lasr2024": Citation(
        key="lasr2024",
        short="Grayeli et al., NeurIPS 2024",
        authors="A. Grayeli, A. Sehgal, O. Costilla-Reyes, M. Cranmer, S. Chaudhuri",
        year=2024,
        title="Symbolic Regression with a Learned Concept Library (LaSR)",
        venue="NeurIPS 2024",
        url="https://arxiv.org/abs/2409.09359",
    ),
    "sga2024": Citation(
        key="sga2024",
        short="Ma et al., ICML 2024",
        authors="P. Ma, T.-H. Wang, M. Guo, Z. Sun, J. B. Tenenbaum, D. Rus, C. Gan, W. Matusik",
        year=2024,
        title="LLM and Simulation as Bilevel Optimizers: A New Paradigm to Advance Physical Scientific Discovery (SGA)",
        venue="ICML 2024",
        url="https://arxiv.org/abs/2405.09783",
    ),
    "drsr2025": Citation(
        key="drsr2025",
        short="Wang et al., 2025 (DrSR)",
        authors="R. Wang, B. Wang, K. Li, Y. Zhang, J. Cheng",
        year=2025,
        title="DrSR: LLM based Scientific Equation Discovery with Dual Reasoning from Data and Experience",
        venue="arXiv preprint",
        url="https://arxiv.org/abs/2506.04282",
    ),
    "srscientist2025": Citation(
        key="srscientist2025",
        short="Xia et al., ICLR 2026 (SR-Scientist)",
        authors="S. Xia, Y. Sun, P. Liu",
        year=2025,
        title="SR-Scientist: Scientific Equation Discovery With Agentic AI",
        venue="ICLR 2026 (arXiv:2510.11661)",
        url="https://arxiv.org/abs/2510.11661",
    ),
    "kepleragent2026": Citation(
        key="kepleragent2026",
        short="Yang et al., 2026 (KeplerAgent)",
        authors="J. Yang, O. Venkatachalam, M. Kianezhad, S. Vadgama, R. Yu",
        year=2026,
        title="Think like a Scientist: Physics-guided LLM Agent for Equation Discovery",
        venue="arXiv preprint",
        url="https://arxiv.org/abs/2602.12259",
    ),
    "functionevolve2026": Citation(
        key="functionevolve2026",
        short="Xia et al., 2026 (FunctionEvolve)",
        authors="Z. Xia, J. Zhu, D. Yan",
        year=2026,
        title="FunctionEvolve: Structure-Guided Symbolic Regression with LLMs",
        venue="arXiv preprint",
        url="https://arxiv.org/abs/2606.07704",
    ),
    "ptbsearch2026": Citation(
        key="ptbsearch2026",
        short="Li, 2026 (PTB-Search)",
        authors="P. Li",
        year=2026,
        title="Dictionaries, Not Darwin: Set-Level Selection Beats LLM Evolution in Scientific Equation Discovery",
        venue="arXiv preprint",
        url="https://arxiv.org/abs/2607.04108",
    ),
    "asr2026": Citation(
        key="asr2026",
        short="Zhao et al., 2026 (A-SR)",
        authors="W. Zhao, D. Liu, K. Xu, F. Liu, Z. Zhao, F. Ben",
        year=2026,
        title="A-SR: Self-Evolving Agentic LLMs for Symbolic Regression via Hierarchical Coordination",
        venue="arXiv preprint",
        url="https://arxiv.org/abs/2608.04872",
    ),
    "srharness2026": Citation(
        key="srharness2026",
        short="Yu et al., 2026 (SRHarness)",
        authors="Z. Yu, S. Zhou, H. Huang, J. Ding, Y. Li",
        year=2026,
        title="SRHarness: A Harness for Agentic Symbolic Regression",
        venue="arXiv preprint",
        url="https://arxiv.org/abs/2609.35501",
    ),
    "risr2026": Citation(
        key="risr2026",
        short="Li et al., 2026 (RISR)",
        authors="H. Li, W. Zhang, W. Zhao, E. Jung, R. Sheng, Y. Sun",
        year=2026,
        title="RISR: Residual-Informed Scientific Equation Discovery with Large Language Models",
        venue="arXiv preprint",
        url="https://arxiv.org/abs/2610.11387",
    ),
    "hybridsr2026": Citation(
        key="hybridsr2026",
        short="Voigt et al., 2026 (HybridSR)",
        authors="H. Voigt, M. Wenig, M. Habeck, J. Giesen",
        year=2026,
        title="HybridSR: Efficiently Guiding Search-based Symbolic Regression",
        venue="arXiv preprint",
        url="https://arxiv.org/abs/2612.12051",
    ),
    "dsr2021": Citation(
        key="dsr2021",
        short="Petersen et al., ICLR 2021",
        authors="B. K. Petersen, M. Landajuela, T. N. Mundhenk, C. P. Santiago, S. K. Kim, J. T. Kim",
        year=2021,
        title="Deep Symbolic Regression: Recovering Mathematical Expressions from Data via Risk-Seeking Policy Gradients",
        venue="ICLR 2021 Oral",
        url="https://arxiv.org/abs/1912.04871",
    ),
    "nggp2021": Citation(
        key="nggp2021",
        short="Mundhenk et al., NeurIPS 2021",
        authors="T. N. Mundhenk, M. Landajuela, R. Glatt, C. P. Santiago, D. M. Faissol, B. K. Petersen",
        year=2021,
        title="Symbolic Regression via Deep Reinforcement Learning Enhanced Genetic Programming Seeding",
        venue="NeurIPS 2021",
        url="https://arxiv.org/abs/2111.00053",
    ),
    "udsr2022": Citation(
        key="udsr2022",
        short="Landajuela et al., NeurIPS 2022",
        authors="M. Landajuela, C. S. Lee, J. Yang, R. Glatt, C. P. Santiago, I. Aravena, T. Mundhenk, G. Mulcahy, B. K. Petersen",
        year=2022,
        title="A Unified Framework for Deep Symbolic Regression",
        venue="NeurIPS 2022",
        url="https://arxiv.org/abs/2206.00455",
    ),
    "pysr2023": Citation(
        key="pysr2023",
        short="Cranmer, 2023",
        authors="M. Cranmer",
        year=2023,
        title="Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl",
        venue="arXiv preprint",
        url="https://arxiv.org/abs/2305.01582",
    ),
    "rilsrols2023": Citation(
        key="rilsrols2023",
        short="Kartelj & Dukanovic, J. Big Data 2023",
        authors="A. Kartelj, M. Dukanovic",
        year=2023,
        title="RILS-ROLS: robust symbolic regression via iterated local search and ordinary least squares",
        venue="Journal of Big Data, 10, 71",
        url="https://doi.org/10.1186/s40537-023-00743-2",
    ),
    "parfam2025": Citation(
        key="parfam2025",
        short="Scholl et al., ICLR 2025",
        authors="P. Scholl, K. Bieker, H. Hauger, G. Kutyniok",
        year=2025,
        title="ParFam - Symbolic Regression Based on Continuous Global Optimization",
        venue="ICLR 2025",
        url="https://arxiv.org/abs/2310.05537",
    ),
    "eggp2025": Citation(
        key="eggp2025",
        short="de Franca & Kronberger, GECCO 2025",
        authors="F. O. de Franca, G. Kronberger",
        year=2025,
        title=" Improving Genetic Programming for Symbolic Regression with Equality Graphs",
        venue="GECCO 2025",
        url="https://arxiv.org/abs/2501.17848",
    ),
    "tpsr2023": Citation(
        key="tpsr2023",
        short="Shojaee et al., NeurIPS 2023",
        authors="P. Shojaee, K. Meidani, A. B. Farimani, C. K. Reddy",
        year=2023,
        title="Transformer-based Planning for Symbolic Regression",
        venue="NeurIPS 2023",
        url="https://arxiv.org/abs/2303.06833",
    ),
    "operon2020": Citation(
        key="operon2020",
        short="Burlacu et al., GECCO 2020",
        authors="B. Burlacu, G. Kronberger, M. Kommenda",
        year=2020,
        title="Operon C++: An Efficient Genetic Programming Framework for Symbolic Regression",
        venue="GECCO 2020 Companion",
        url="https://doi.org/10.1145/3377929.3398099",
    ),
    "bartel2019": Citation(
        key="bartel2019",
        short="Bartel et al., Sci. Adv. 2019",
        authors="C. J. Bartel, C. Sutton, B. R. Goldsmith, R. Ouyang, C. B. Musgrave, L. M. Ghiringhelli, M. Scheffler",
        year=2019,
        title="New tolerance factor to predict the stability of perovskite oxides and halides",
        venue="Science Advances, 5(2), eaav0693",
        url="https://doi.org/10.1126/sciadv.aav0693",
    ),
    "christensen2022": Citation(
        key="christensen2022",
        short="Christensen et al., Bioinformatics 2022",
        authors="N. J. Christensen, S. Demharter, M. Machado, L. Pedersen, M. Salvatore, V. Stentoft-Hansen, M. T. Iglesias",
        year=2022,
        title="Identifying interactions in omics data for clinical biomarker discovery using symbolic regression",
        venue="Bioinformatics, 38(15), 3749-3758",
        url="https://doi.org/10.1093/bioinformatics/btac405",
    ),
    "delaney2004": Citation(
        key="delaney2004",
        short="Delaney, JCICS 2004",
        authors="J. S. Delaney",
        year=2004,
        title="ESOL: Estimating Aqueous Solubility Directly from Molecular Structure",
        venue="Journal of Chemical Information and Computer Sciences, 44(3), 1000-1005",
        url="https://doi.org/10.1021/ci034243x",
    ),
    "chatterjee2021": Citation(
        key="chatterjee2021",
        short="Chatterjee, JASA 2021",
        authors="S. Chatterjee",
        year=2021,
        title="A New Coefficient of Correlation",
        venue="Journal of the American Statistical Association, 116(536), 2009-2022",
        url="https://doi.org/10.1080/01621459.2020.1758115",
    ),
    "cox1972": Citation(
        key="cox1972",
        short="Cox, JRSS-B 1972",
        authors="D. R. Cox",
        year=1972,
        title="Regression Models and Life-Tables",
        venue="Journal of the Royal Statistical Society: Series B, 34(2), 187-202",
        url="https://doi.org/10.1111/j.2517-6161.1972.tb00899.x",
    ),
    "pisr2026": Citation(
        key="pisr2026",
        short="He & Chen, 2026 (PISR)",
        authors="C. He, J. Chen",
        year=2026,
        title="PISR: Recovering Equations and Their Physical Approximations from Observations",
        venue="GitHub / Zenodo Benchmark Release (PISR-1330)",
        url="https://github.com/ChenxiHeCam/Physics_Informed_Symbolic_Regression",
    ),
    "odebench2024": Citation(
        key="odebench2024",
        short="d'Ascoli et al., ICLR 2024",
        authors="S. d'Ascoli, S. Becker, A. Mathis, P. Schwaller, N. Kilbertus",
        year=2024,
        title="ODEFormer: Symbolic Regression of Dynamical Systems with Transformers",
        venue="International Conference on Learning Representations (ICLR 2024)",
        url="https://arxiv.org/abs/2310.05573",
    ),
    "openml_ctr23": Citation(
        key="openml_ctr23",
        short="Fischer et al., AutoML 2023",
        authors="S. F. Fischer, M. Feurer, B. Bischl",
        year=2023,
        title="OpenML-CTR23 - A Curated Tabular Regression Benchmarking Suite",
        venue="AutoML Conference 2023 (OpenML Study 353)",
        url="https://openreview.net/forum?id=HebAOoMm94",
    ),
    "physo2023": Citation(
        key="physo2023",
        short="Tenachi et al., ApJ 2023",
        authors="W. Tenachi, R. Ibata, F. I. Diakogiannis",
        year=2023,
        title="Deep Symbolic Regression for Physics Guided by Units Constraints: Toward the Automated Discovery of Physical Laws",
        venue="The Astrophysical Journal, 959(2), 99",
        url="https://arxiv.org/abs/2303.03192",
    ),
    "yeh1998": Citation(
        key="yeh1998",
        short="Yeh, CCR 1998",
        authors="I.-C. Yeh",
        year=1998,
        title="Modeling of strength of high-performance concrete using artificial neural networks",
        venue="Cement and Concrete Research, 28(12), 1797-1808",
        url="https://doi.org/10.1016/S0008-8846(98)00165-3",
    ),
    "cheng2026": Citation(
        key="cheng2026",
        short="Cheng et al., ASME JFE 2026",
        authors="A. Cheng, Z. Zhou, X. Yang, G. He",
        year=2026,
        title="A Drag Model for Rough Surfaces Learned Using Feature Importance-Informed Symbolic Regression",
        venue="Journal of Fluids Engineering (ASME), 148(4), 041302",
        url="https://doi.org/10.1115/1.4070838",
    ),
    "leroux2026": Citation(
        key="leroux2026",
        short="Le Roux et al., ESD 2026",
        authors="E. Le Roux, P. Tandeo, C. Granero Belinchon, M. Baklouti, J. Le Sommer, et al.",
        year=2026,
        title="Equation discovery for climate impact: emulating impact models for unexplored climate scenario with interpretable symbolic regression",
        venue="Earth System Dynamics, 17, 1867-1887",
        url="https://doi.org/10.5194/esd-17-1867-2026",
    ),
    "thrun1991": Citation(
        key="thrun1991",
        short="Thrun et al., CMU 1991",
        authors="S. B. Thrun, J. Bala, E. Bloedorn, I. Bratko, B. Cestnik, et al.",
        year=1991,
        title="The MONK's Problems: A Performance Comparison of Different Learning Algorithms",
        venue="Carnegie Mellon University Technical Report CMU-CS-91-197",
        url="https://archive.ics.uci.edu/dataset/70/monk+s+problems",
    ),
}


def cite(key: str) -> str:
    return CITATIONS[key].md_inline()


def render_bibliography(used_keys: list[str]) -> str:
    seen: set[str] = set()
    ordered: list[Citation] = []
    for k in used_keys:
        if k in CITATIONS and k not in seen:
            seen.add(k)
            ordered.append(CITATIONS[k])
    ordered.sort(key=lambda c: (c.year, c.short))
    if not ordered:
        return ""
    lines = ["## References & Benchmark Sources", ""]
    for c in ordered:
        lines.append(c.md_full())
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Published reference rows per benchmark suite (with explicit budget/protocol notes)
# ---------------------------------------------------------------------------
SRSD_PUBLISHED_TABLE: list[list[str]] = [
    ["**PySR**", "66.7%", "45.0%", "38.0%", "0.269", "0.785", "~hours / multi-core", cite("srsd2024") + ", " + cite("pysr2023")],
    ["**uDSR**", "63.3%", "45.0%", "28.0%", "0.524", "0.839", "~hours / RL+GP+LM", cite("srsd2024") + ", " + cite("udsr2022")],
    ["**DSR**", "33.3%", "5.0%", "6.0%", "0.646", "0.927", "2M expressions RL", cite("srsd2024") + ", " + cite("dsr2021")],
    ["**gplearn**", "6.7%", "7.5%", "2.0%", "0.866", "0.968", "GP baseline", cite("srsd2024")],
]

CLASSIC_SR_PUBLISHED_TABLE: list[list[str]] = [
    ["**uDSR** (RL + GP + Poly + recursive)", "100.0%", "85.5%", "2M evals / multi-min", cite("udsr2022")],
    ["**NGGP / NGGPPS** (Neural-guided GP)", "92.3%", "71.1%", "2M expressions", cite("nggp2021")],
    ["**GEGL** (Genetic Expert-Guided RL)", "86.0%", "56.4%", "2M expressions", cite("nggp2021")],
    ["**DSR** (Risk-seeking policy gradient)", "83.6%", "30.4%", "2M expressions", cite("dsr2021")],
]

# Exact Table 1 numbers from Shojaee et al. (ICML 2025 Oral, arXiv:2504.10415v2):
# Format per domain: SA (%) / Acc_0.1 (%)
LLMSR_PUBLISHED_TABLE: list[list[str]] = [
    ["**LLM-SR** (GPT-4o-mini)", "31.53% / 39.64%", "11.11% / 52.77%", "16.66% / 29.16%", "9.91% / 36.36%", "20.24% / 88.28%", cite("llmsrbench2025")],
    ["**LLM-SR** (Llama-3.1-8B)", "30.63% / 38.55%", "8.33% / 66.66%", "25.30% / 58.33%", "6.97% / 34.09%", "4.10% / 88.12%", cite("llmsrbench2025")],
    ["**LaSR** (GPT-4o-mini)", "6.31% / 50.45%", "2.77% / 38.92%", "8.33% / 20.83%", "9.91% / 31.81%", "28.12% / 72.04%", cite("llmsrbench2025") + ", " + cite("lasr2024")],
    ["**LaSR** (GPT-3.5-turbo)", "12.61% / 47.74%", "0.00% / 38.89%", "0.00% / 16.66%", "6.81% / 22.71%", "20.66% / 64.09%", cite("llmsrbench2025") + ", " + cite("lasr2024")],
    ["**SGA** (GPT-4o-mini)", "9.91% / 8.11%", "0.00% / 16.66%", "4.16% / 12.51%", "4.54% / 9.09%", "0.00% / 36.11%", cite("llmsrbench2025") + ", " + cite("sga2024")],
    ["**Direct Prompt** (GPT-4o-mini)", "7.21% / 6.31%", "0.00% / 13.88%", "0.00% / 4.16%", "4.54% / 9.09%", "0.00% / 0.00%", cite("llmsrbench2025")],
]

# Post-paper 2025-2026 evaluations on LSR-Synth (129 tasks: Chem 36, Bio 24, Phys 44, MatSci 25):
# Combines FunctionEvolve (arXiv:2606.07704 Table 1), SRHarness (arXiv:2609.35501 Table 11),
# RISR (arXiv:2610.11387 Table 9), and SR-Scientist (arXiv:2510.11661 Tables 4 & 5).
LLMSR_POSTPAPER_SYNTH_TABLE: list[list[str]] = [
    ["**FunctionEvolve** (Claude Opus 4.6)", "55.8% (SA@50: 82.9%)", "87.6% (113/129)", "-", "1.38e-13", cite("functionevolve2026")],
    ["**FunctionEvolve** (DeepSeek-V4-Pro)", "55.0% (SA@50: 76.7%)", "86.0% (111/129)", "-", "1.78e-13", cite("functionevolve2026")],
    ["**FunctionEvolve** (GPT-5.2 medium)", "53.5% (SA@50: 79.8%)", "86.0% (111/129)", "-", "2.08e-13", cite("functionevolve2026")],
    ["**FunctionEvolve** (Qwen3.6-27B)", "29.5% (SA@50: 66.7%)", "84.5% (109/129)", "-", "2.06e-13", cite("functionevolve2026")],
    ["**FunctionEvolve** (No LLM — pure search)", "12.4% (SA@50: 22.5%)", "60.5% (78/129)", "-", "1.47e-10", cite("functionevolve2026")],
    ["**SRHarness** (DeepSeek-v4.1-flash)", "15.50%", "92.7 / 93.9 / 98.4 / 100% (ID)", "-", "-", cite("srharness2026")],
    ["**RISR** (Qwen3-Coder-30B)", "13.18% (17/129)", "-", "-", "-", cite("risr2026")],
    ["**SR-Scientist** (GPT-OSS-120B)", "7.00%", "-", "63.57% (Acc0.001: 49.35%)", "-", cite("srscientist2025")],
    ["**SR-Scientist** (GLM-4.5-Air)", "7.75%", "-", "48.32% (Acc0.001: 25.06%)", "-", cite("srscientist2025")],
    ["**SR-Scientist** (Qwen3-Coder-480B)", "7.00%", "-", "49.09% (Acc0.001: 24.55%)", "-", cite("srscientist2025")],
    ["**A-SR** (Llama-3.1-8B)", "-", "-", "Phys 27.3 / Mat 84.0 / Chem 31.9 / Bio 50.0%", "5.4e-6..9.0e-4", cite("asr2026")],
    ["**PySR** (Classical SR, no LLM)", "4.65–6.20%", "39.5% (FE) / 75–100% (SRH)", "29.46% (Acc0.001: 14.47%)", "-", cite("srscientist2025") + ", " + cite("functionevolve2026") + ", " + cite("srharness2026")],
    ["**uDSR** (Neural+GP, no LLM)", "0.77%", "-", "29.46% (Acc0.001: 12.40%)", "-", cite("srscientist2025") + ", " + cite("udsr2022")],
    ["**NeSymReS / E2E / DSR / GPLearn** (no LLM)", "-", "-", "0.00–3.10%", "-", cite("srscientist2025")],
]

# Post-paper 2025-2026 evaluations on LSR-Transform (111 tasks) & Full LLM-SRBench (239 tasks):
# Combines SRHarness (2609.35501 Table 12), HybridSR (2612.12051 Table 5), PTB-Search (2607.04108 Table 2),
# KeplerAgent (2602.12259 Table 1), and DrSR (2506.04282).
LLMSR_POSTPAPER_TRANSFORM_TABLE: list[list[str]] = [
    ["**SRHarness** (DeepSeek-v4-flash; LSR-Transform)", "93.69%", "88.37% (Acc0.1)", "1.24e-14 (12.5 min)", cite("srharness2026")],
    ["**SRHarness** (GLM-5.3; LSR-Transform)", "90.09%", "89.91% (Acc0.1)", "1.24e-14 (3.6 min)", cite("srharness2026")],
    ["**SR-Scientist** (GLM-5.3-flash; LSR-Transform)", "66.67%", "86.38% (Acc0.1)", "2.41e-14 (7.4 min)", cite("srharness2026") + ", " + cite("srscientist2025")],
    ["**KeplerAgent @3** (Physics LLM + PySR; LSR-Transform)", "42.34%", "-", "1.21 (11.6 min, 125k tok)", cite("kepleragent2026")],
    ["**PySR** (Classical SR, no LLM; LSR-Transform)", "35.14–37.84%", "77.33% (Acc0.1)", "1.44e-4..2.82 (25–41 min)", cite("srharness2026") + ", " + cite("kepleragent2026")],
    ["**LLM-SR** (GPT-4o-mini; LSR-Transform)", "31.53%", "39.64% (Acc0.1)", "9.1e-3 (35 min, 209k tok)", cite("llmsrbench2025") + ", " + cite("kepleragent2026")],
    ["**HybridSR** (Non-LLM multi-solver; All 239)", "73.6% Rec", "94.5% OOD", "Non-LLM search orchestrator", cite("hybridsr2026")],
    ["**PySR / Operon / E2E** (Non-LLM; All 239)", "27.8 / 20.3 / 6.8% Rec", "57.9 / 47.5 / 13.6% OOD", "Matched non-LLM baselines", cite("hybridsr2026")],
    ["**PTB-Search** (DeepSeek-V4 / Llama-3.1; All 239)", "-", "77.0% / 73.2% (Acc0.1)", "9.24e-5 (100 LLM calls)", cite("ptbsearch2026")],
    ["**DrSR** (Dual Reasoning, Llama-3.1; subset)", "-", "96.3% (LSR-Tr2)", "6e-4", cite("drsr2025")],
]

SRBENCH_MODERN_CONTEXT_TABLE: list[list[str]] = [
    ["**Operon**", "0.9337", "50.0", "16.0% / 0.1%", "636 s (1 CPU)", cite("operon2020") + ", " + cite("srbench2021")],
    ["**GP-GOMEA**", "0.8158", "25.5", "27.1% / 1.5%", "6,670 s", cite("srbench2021")],
    ["**AI Feynman**", "-", "-", "52.7% / 0.9%", ">10,000 s", cite("srbench2021")],
    ["**uDSR**", "Top-tier (#1 GECCO'22 RW)", "Compact", ">60% (clean GT)", "Minutes-hours", cite("udsr2022") + ", " + cite("gecco2022")],
    ["**PySR**", "Top-tier Pareto", "~15-30", "~58-63% (clean GT)", "Minutes-hours", cite("pysr2023") + ", " + cite("parfam2025")],
    ["**RILS-ROLS**", "Top-tier BBox & GT", "Compact", "High under noise", "60-300 s+", cite("rilsrols2023")],
    ["**ParFam / DL-ParFam**", "d <= 10 subset", "Rational", "~58% GT (#1 R2>0.999)", "Minutes-hours", cite("parfam2025")],
    ["**EGGP** (e-graph GP)", "Matches Operon/PySR", "Shorter trees", " Evaluated in SRBench'25", "Minutes", cite("eggp2025") + ", " + cite("srbench2025")],
    ["**TPSR** (Transformer+MCTS)", "d <= 10 subset", "Medium", "Low exact match", "Seconds-minutes", cite("tpsr2023")],
]

# Verbatim published comparison counts from ChenxiHeCam/Physics_Informed_Symbolic_Regression/results/benchmark-recovery.csv
PISR_PUBLISHED_TABLE: list[list[str]] = [
    ["1,330 all (3,990 runs)", "**PISR**", "55.7% (2,223)", "49.1% (1,960)", "47.2% (1,883)", "Foundation flow + constant fit", cite("pisr2026")],
    ["1,330 all (3,990 runs)", "**PhyE2E**", "40.3% (1,608)", "28.3% (1,129)", "27.8% (1,108)", "End-to-end physics transformer", cite("pisr2026")],
    ["1,330 all (3,990 runs)", "**GenSR**", "41.3% (1,649)", "3.9% (156)", "3.8% (152)", "Generative SR", cite("pisr2026")],
    ["797 core physics (2,391 runs)", "**PySR**", "75.7% (1,811)", "64.2% (1,535)", "63.8% (1,525)", "Multi-core evolutionary search", cite("pisr2026") + ", " + cite("pysr2023")],
    ["797 core physics (2,391 runs)", "**PSE**", "67.7% (1,619)", "54.0% (1,292)", "53.2% (1,273)", "Physics symbolic expression", cite("pisr2026")],
    ["797 core physics (2,391 runs)", "**PISR**", "51.8% (1,239)", "48.8% (1,166)", "46.7% (1,117)", "Foundation flow + constant fit", cite("pisr2026")],
    ["797 core physics (2,391 runs)", "**PhyE2E**", "38.6% (923)", "25.2% (603)", "24.8% (592)", "End-to-end physics transformer", cite("pisr2026")],
    ["352 cross-domain (1,056 runs)", "**PISR**", "65.6% (693)", "55.4% (585)", "53.8% (568)", "Foundation flow + constant fit", cite("pisr2026")],
    ["352 cross-domain (1,056 runs)", "**PhyE2E**", "44.3% (468)", "34.0% (359)", "33.4% (353)", "End-to-end physics transformer", cite("pisr2026")],
]

ODEBENCH_PUBLISHED_TABLE: list[list[str]] = [
    ["**ODEFormer** (beam=50)", "~65% (approx., Fig. 3)", "~45-50% (approx., Fig. 3)", "Single forward pass (pretrained GPU)", cite("odebench2024")],
    ["**PySR**", "~55-60% (approx., Fig. 3)", "~25-35% (approx., Fig. 3)", "Multi-minute EA per dimension", cite("odebench2024") + ", " + cite("pysr2023")],
    ["**SINDy** (PySINDy)", "~45-50% (approx., Fig. 3)", "~20-30% (approx., Fig. 3)", "Fixed polynomial/trig dictionary", cite("odebench2024")],
    ["**ProGED**", "~35-45% (approx., Fig. 3)", "~15-20% (approx., Fig. 3)", "Probabilistic grammar search", cite("odebench2024")],
]

# Exact verified metrics from official `cavalab/srbench@srbench_2025` Git LFS results
# (`results/{black-box,first-principles}-tuning/results.feather`, pinned SHA dc3f6daa93bf).
# Full 25-method live tables are generated dynamically by `scripts/eval_srbench2025_notebooks.py`.
SRBENCH2025_PUBLISHED_TABLE: list[list[str]] = [
    ["**Rils-Rols**", "BB AUC 0.6299 (#1) / FP AUC 0.7233 (PF0: 5/12)", "BB 20.5 / FP 11.0", "118s BB / 36s FP (30 runs)", cite("srbench2025") + ", " + cite("rilsrols2023")],
    ["**EQL**", "BB AUC 0.6239 (#2, Friedman #1) / FP AUC 0.6317", "BB 139.0 / FP 68.5", "46s BB (30 runs)", cite("srbench2025")],
    ["**Brush**", "BB AUC 0.6228 (#3, Friedman #3)", "BB 39.0", "1,286s BB (30 runs)", cite("srbench2025")],
    ["**QLattice**", "BB AUC 0.6213 (#4) / FP AUC 0.7875 (#1, PF0: 8/12)", "BB 35.0 / FP 22.0", "1,574s BB / 1,238s FP (30 runs)", cite("srbench2025")],
    ["**Operon**", "BB AUC 0.5755 (Friedman #4) / FP AUC 0.7463 (PF0: 5/12)", "BB 34.0 / FP 11.0", "1,716s BB / 500s FP (30 runs)", cite("srbench2025") + ", " + cite("operon2020")],
    ["**PYSR**", "BB AUC 0.5186 / FP AUC 0.7296 (PF0: 2/12)", "BB 10.0 / FP 25.0", "3,211s BB / 3,186s FP (30 runs)", cite("srbench2025") + ", " + cite("pysr2023")],
]

OPENML_CTR23_PUBLISHED_TABLE: list[list[str]] = [
    ["**XGBoost / CatBoost / LightGBM**", "Top-tier tabular GBDT", "10-fold CV (Study 353)", "Baseline & follow-up tabular papers", cite("openml_ctr23")],
    ["**Random Forest**", "Strong non-linear baseline", "10-fold CV (Study 353)", "Original benchmark baseline", cite("openml_ctr23")],
    ["**GAM** (Generalized Additive Model)", "Interpretable additive baseline", "10-fold CV (Study 353)", "Original benchmark baseline", cite("openml_ctr23")],
    ["**Ridge / Regression Tree**", "Fast linear / single-tree baselines", "10-fold CV (Study 353)", "Original benchmark baseline", cite("openml_ctr23")],
]

# Exact verified metrics from official `upstream/digen/digen/chartsdata.pkl`
# (EpistasisLab/digen, pinned SHA ce69e7eb5b8b, 40 datasets x official 80/20 stratified split,
# 200 Optuna HPO trials per classifier).
DIGEN_PUBLISHED_TABLE: list[list[str]] = [
    ["**XGBClassifier**", "0.9568", "0.9541", "0.9159", "200 Optuna trials (official `chartsdata.pkl`)", cite("digen2022")],
    ["**GradientBoostingClassifier**", "0.9323", "0.9273", "0.8934", "200 Optuna trials (official `chartsdata.pkl`)", cite("digen2022")],
    ["**LGBMClassifier**", "0.9234", "0.9192", "0.8688", "200 Optuna trials (official `chartsdata.pkl`)", cite("digen2022")],
    ["**RandomForestClassifier**", "0.8621", "0.8529", "0.8014", "200 Optuna trials (official `chartsdata.pkl`)", cite("digen2022")],
    ["**SVC**", "0.8500", "0.8523", "0.7821", "200 Optuna trials (official `chartsdata.pkl`)", cite("digen2022")],
    ["**KNeighborsClassifier**", "0.7230", "0.7278", "0.6623", "200 Optuna trials (official `chartsdata.pkl`)", cite("digen2022")],
    ["**DecisionTreeClassifier**", "0.6830", "0.6984", "0.6653", "200 Optuna trials (official `chartsdata.pkl`)", cite("digen2022")],
    ["**LogisticRegression**", "0.5388", "0.5642", "0.4974", "200 Optuna trials (official `chartsdata.pkl`)", cite("digen2022")],
]
