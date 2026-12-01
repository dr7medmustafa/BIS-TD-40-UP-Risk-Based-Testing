# BIS-TD-40-UP – Risk-Based Testing: Where to Test First (University Portal)

Ahmed Hussein Ali Mustafa · Project No. 199 · BIS 602 Software & Systems Quality (Assoc. Prof. Mohamed Abd Elfattah) · PBIS, Capital University

## Files (same base name)

| File | What it is | How to run |
|---|---|---|
| `.xlsx` | Main model: assumption register, risk register, allocation, financials, Cost of Quality, economic impact, conservative case, sensitivity, Monte Carlo (pasted), 14 self-checks, decision memo | Open in Excel; change only blue cells |
| `.ipynb` | Python notebook in 14 sections; reproduces every Excel number and generates the Monte Carlo (seed 2026) | Google Colab: https://colab.research.google.com/drive/1b8ZNLObvURqHx_lzGnaynA47Dda8tJWq → *Runtime > Run all* |
| `.py` | Interactive Streamlit app (same model functions); the committee moves sliders and sees NPV, TCO, CoQ and impact update | `pip install streamlit pandas numpy matplotlib` then `streamlit run "BIS-TD-40-UP_Risk-Based_Testing - Ahmed Hussein.py"` |
| `.pptx` | 16-slide presentation | PowerPoint; *File > Save As > PDF* |

## Key results (base case)

NPV EGP 2.97 M (5 years, 21%) · payback 2.0 months · ROI = ROSI 10.9x · BCR 9.4x · 5-year TCO saving EGP 5.21 M · residual risk 71% · defects per test hour 0.076 → 0.077 · ALE reduction EGP 711 per test hour · 26.5 disruption hours and 39.8 K student-hours avoided per year · conservative case NPV EGP 0.48 M (still GO).

All money figures are illustrative teaching assumptions (EGP). Discount rate = CBE overnight lending rate 21% (MPC, 30 Oct 2026).
