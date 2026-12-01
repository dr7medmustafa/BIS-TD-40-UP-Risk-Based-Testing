"""BIS-TD-40-UP - Risk-Based Testing: Where to Test First (University Portal) - interactive Streamlit app.
Ahmed Hussein Ali Mustafa - BIS 602 Software & Systems Quality - PBIS, Capital University.
Run:  pip install streamlit pandas numpy matplotlib
      streamlit run "BIS-TD-40-UP_Risk-Based_Testing - Ahmed Hussein.py"
The model functions below are identical to the Colab notebook sections 2-11."""
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

BLUE, GREY, GOLD, RED = "#1F4E9C", "#A7B1C2", "#F2A900", "#C62828"
SEED = 2026

# =====================================================================================
#                          MODEL ENGINE (same code as the notebook)
# =====================================================================================
INPUTS = {   # key: (value, unit, source)
    "budget":      (400,    "test hours / release", "Project brief"),
    "floor":       (10,     "test hours / module",  "Illustrative - smoke-test floor"),
    "k":           (0.030,  "1 / test hour",        "Illustrative - exponential discovery model"),
    "dpp":         (1.5,    "defects / likelihood point / release", "Illustrative - expert estimate"),
    "p":           (0.40,   "probability",          "Illustrative - escaped defect becomes an incident"),
    "R":           (4,      "releases / year",      "Illustrative - release calendar"),
    "test_rate":   (220,    "EGP / test hour",      "Illustrative - blended QA rate"),
    "fix_cost":    (1200,   "EGP / defect fixed before release", "Illustrative - internal failure cost"),
    "setup":       (180000, "EGP one-off",          "Illustrative - risk framework, tool, training"),
    "ws_h":        (30,     "staff hours / release","Illustrative - risk workshop"),
    "ws_rate":     (300,    "EGP / staff hour",     "Illustrative"),
    "licence":     (24000,  "EGP / year",           "Illustrative - tool licence & data upkeep"),
    "n":           (5,      "years",                "Project brief"),
    "r":           (0.21,   "per year",             "CBE overnight lending rate 21% (MPC 30 Oct 2026)"),
    "staff":       (6,      "IT staff / disruption hour", "Illustrative"),
    "staff_rate":  (220,    "EGP / staff hour",     "Illustrative"),
    "students":    (1500,   "students affected / disruption hour", "Illustrative"),
    "stud_cost":   (15,     "EGP / student-hour",   "Illustrative - lost time, re-submissions"),
    "peak_share":  (0.40,   "share of failures in peak weeks", "Illustrative"),
    "peak_mult":   (3.0,    "x cost in peak weeks", "Illustrative"),
    "alpha_cons":  (0.5,    "scoring accuracy (conservative case)", "Illustrative - only 50% of expert risk differences are real"),
    "cost_m_cons": (1.5,    "x set-up & workshop cost (conservative)", "Illustrative"),
}
HOURS_BY_LEVEL = [0.5, 1, 3, 6, 12]   # portal disruption hours per incident, impact 1..5 (illustrative)
MODULES = [  # (module, likelihood 1-5, impact 1-5) - expert judgement
    ("Student Login & SSO", 3, 4), ("Course Registration", 5, 4), ("Exam Results & Grades", 4, 5),
    ("Fees e-Payment (Fawry)", 4, 4), ("Exam Schedules & Seating", 3, 5), ("LMS & Assignment Upload", 4, 3),
    ("Student Affairs Requests", 2, 2), ("News & Announcements", 1, 1)]
A = {key: v[0] for key, v in INPUTS.items()}   # plain values used by the model


def level_costs(A):
    """Cost of ONE production incident for impact levels 1..5 (EGP) and the cost per disruption hour."""
    cph = (A["staff"] * A["staff_rate"] + A["students"] * A["stud_cost"]) * \
          ((1 - A["peak_share"]) + A["peak_share"] * A["peak_mult"])
    return [h * cph for h in HOURS_BY_LEVEL], cph


def risk_register(A, modules=MODULES, alpha=1.0, cm=1.0, p=None):
    p = A["p"] if p is None else p
    lc, _ = level_costs(A)
    df = pd.DataFrame(modules, columns=["module", "L", "I"])
    df["score"] = df.L * df.I
    df["weight"] = df.score / df.score.sum()
    df["D_expert"] = df.L * A["dpp"]
    df["C_expert"] = [lc[i - 1] * cm for i in df.I]
    df["D"] = alpha * df.D_expert + (1 - alpha) * df.D_expert.mean()     # true defects
    df["C"] = alpha * df.C_expert + (1 - alpha) * df.C_expert.mean()     # true cost per incident
    df["exposure"] = df.D_expert * p * df.C_expert
    df["rank"] = df.score.rank(ascending=False, method="first").astype(int)
    return df


def allocate(df, A):
    N = len(df)
    df["h_uniform"] = A["budget"] / N
    df["h_risk"] = A["floor"] + (A["budget"] - N * A["floor"]) * df.weight
    return df


def detect(df, A, k=None, p=None):
    k = A["k"] if k is None else k
    p = A["p"] if p is None else p
    for s, h in (("u", "h_uniform"), ("r", "h_risk")):
        df[f"found_{s}"] = df.D * (1 - np.exp(-k * df[h]))
        df[f"esc_{s}"] = df.D - df[f"found_{s}"]
        df[f"inc_{s}"] = df[f"esc_{s}"] * p
        df[f"loss_{s}"] = df[f"inc_{s}"] * df.C
        df[f"dh_{s}"] = df[f"inc_{s}"] * np.array([HOURS_BY_LEVEL[i - 1] for i in df.I])   # disruption hours
    return df


def financials(df, A, R=None, r=None, setup_m=1.0, ws_m=1.0):
    R = A["R"] if R is None else R
    r = A["r"] if r is None else r
    n = A["n"]
    m = {"loss_u": R * df.loss_u.sum(), "loss_r": R * df.loss_r.sum()}
    m["ben"] = m["loss_u"] - m["loss_r"]
    m["setup"] = A["setup"] * setup_m
    m["acost"] = R * A["ws_h"] * ws_m * A["ws_rate"] + A["licence"]
    m["test_hours"] = R * A["budget"]
    m["test_cost"] = m["test_hours"] * A["test_rate"]
    m["found_u"], m["found_r"] = R * df.found_u.sum(), R * df.found_r.sum()
    m["dph_u"], m["dph_r"] = m["found_u"] / m["test_hours"], m["found_r"] / m["test_hours"]
    m["ale_per_hour"] = m["ben"] / m["test_hours"]
    m["ale_per_egp"] = m["ben"] / m["test_cost"]
    crit = df.I >= 4
    m["crit_u"], m["crit_r"] = R * df.inc_u[crit].sum(), R * df.inc_r[crit].sum()
    m["inc_u"], m["inc_r"] = R * df.inc_u.sum(), R * df.inc_r.sum()
    m["dh_u"], m["dh_r"] = R * df.dh_u.sum(), R * df.dh_r.sum()
    m["resid"] = m["loss_r"] / m["loss_u"]
    flows = [-m["setup"]] + [m["ben"] - m["acost"]] * n
    m["cash_flow"] = pd.DataFrame({"year": range(n + 1), "net_flow": flows,
                                   "pv": [f / (1 + r) ** t for t, f in enumerate(flows)]})
    m["cash_flow"]["cumulative"] = m["cash_flow"].net_flow.cumsum()
    m["npv"] = m["cash_flow"].pv.sum()
    af = (1 - (1 + r) ** -n) / r
    tot = m["setup"] + n * m["acost"]
    m["roi"] = (n * m["ben"] - tot) / tot
    m["rosi"] = (m["ben"] - (m["acost"] + m["setup"] / n)) / (m["acost"] + m["setup"] / n)
    m["bcr"] = af * m["ben"] / (m["setup"] + af * m["acost"])
    m["payback_m"] = m["setup"] / ((m["ben"] - m["acost"]) / 12) if m["ben"] > m["acost"] else float("inf")
    m["be_mult"] = (m["setup"] / af + m["acost"]) / m["ben"]
    m["tco_u"] = n * (m["test_cost"] + m["loss_u"])
    m["tco_r"] = m["setup"] + n * (m["test_cost"] + m["acost"] + m["loss_r"])
    return m


def run_model(A, modules=MODULES, alpha=1.0, k=None, cm=1.0, R=None, setup_m=1.0, ws_m=1.0, r=None, p=None):
    """One call = sections 4 to 7 (used by sensitivity and the Streamlit app)."""
    df = risk_register(A, modules, alpha=alpha, cm=cm, p=p)
    df = allocate(df, A)
    df = detect(df, A, k=k, p=p)
    return df, financials(df, A, R=R, r=r, setup_m=setup_m, ws_m=ws_m)


def cost_of_quality(m, A):
    return pd.DataFrame({
        "Uniform":    [0.0, m["test_cost"], m["found_u"] * A["fix_cost"], m["loss_u"]],
        "Risk-based": [m["acost"] + m["setup"] / A["n"], m["test_cost"], m["found_r"] * A["fix_cost"], m["loss_r"]]},
        index=["Prevention", "Appraisal", "Internal failure", "External failure"])


def economic_impact(m, A):
    t = pd.DataFrame({
        "Uniform":    [m["loss_u"], m["inc_u"], m["crit_u"], m["dh_u"], m["dh_u"] * A["staff"], m["dh_u"] * A["students"]],
        "Risk-based": [m["loss_r"], m["inc_r"], m["crit_r"], m["dh_r"], m["dh_r"] * A["staff"], m["dh_r"] * A["students"]]},
        index=["Expected incident loss (EGP)", "Production incidents", "Critical incidents (impact 4-5)",
               "Portal disruption hours", "IT staff hours on incidents", "Student-hours of disruption"])
    t["Improvement / year"] = t.Uniform - t["Risk-based"]
    t[f"Improvement / {A['n']} years"] = t["Improvement / year"] * A["n"]
    return t


def sensitivity(A):
    k, R, r, p = A["k"], A["R"], A["r"], A["p"]
    cases = [("Cost per incident x0.5 / x1.5", dict(cm=0.5), dict(cm=1.5)),
             ("P(incident) -50% / +50%", dict(p=p * 0.5), dict(p=p * 1.5)),
             ("Releases per year -50% / +50%", dict(R=R * 0.5), dict(R=R * 1.5)),
             ("Scoring accuracy 50% / 100%", dict(alpha=0.5), dict(alpha=1.0)),
             ("Detection rate k +33% / -33%", dict(k=k * 1.33), dict(k=k * 0.67)),
             ("Discount rate +5pp / -5pp", dict(r=r + 0.05), dict(r=r - 0.05)),
             ("Set-up cost x2 / x0.5", dict(setup_m=2), dict(setup_m=0.5))]
    tor = pd.DataFrame([(lab, run_model(A, **lo)[1]["npv"], run_model(A, **hi)[1]["npv"]) for lab, lo, hi in cases],
                       columns=["assumption", "NPV low case", "NPV high case"])
    scen = {"Best": run_model(A, cm=1.5, setup_m=0.8)[1], "Base": run_model(A)[1],
            "Conservative": run_model(A, alpha=A["alpha_cons"], setup_m=A["cost_m_cons"], ws_m=A["cost_m_cons"])[1],
            "Worst": run_model(A, cm=0.5, R=R * 0.75, setup_m=1.5, r=r + 0.05)[1]}
    keys = ["npv", "roi", "bcr", "payback_m", "ben", "resid"]
    return tor, pd.DataFrame({s: {key: v[key] for key in keys} for s, v in scen.items()}).T


def monte_carlo(A, years=1000, seed=SEED, sigma=0.35):
    df, _ = run_model(A)
    rng = np.random.default_rng(seed)
    k, p, R = A["k"], A["p"], int(A["R"])
    pu, pr = 1 - np.exp(-k * df.h_uniform.values), 1 - np.exp(-k * df.h_risk.values)
    rows = []
    for i in range(years * R):
        fu = fr = lu = lr = 0.0
        for j in range(len(df)):
            lam = df.D.values[j] * rng.lognormal(-sigma ** 2 / 2, sigma)
            nd = rng.poisson(lam)
            du, dr = rng.binomial(nd, pu[j]), rng.binomial(nd, pr[j])
            iu, ir = rng.binomial(nd - du, p), rng.binomial(nd - dr, p)
            fu += du; fr += dr; lu += iu * df.C.values[j]; lr += ir * df.C.values[j]
        rows.append((i + 1, i // R + 1, fu, fr, lu, lr))
    return pd.DataFrame(rows, columns=["release", "year", "found_u", "found_r", "loss_u", "loss_r"])

# =====================================================================================
#                                   STREAMLIT USER INTERFACE
# =====================================================================================
st.set_page_config(page_title="BIS-TD-40-UP Risk-Based Testing", page_icon="🎓", layout="wide")


def egp(v):
    a = abs(v)
    if a >= 1e6: return f"EGP {v / 1e6:,.2f} M"
    if a >= 1e4: return f"EGP {v / 1e3:,.0f} K"
    return f"EGP {v:,.0f}"


st.title("Risk-Based Testing: Where to Test First - University Portal")
st.caption("BIS-TD-40-UP (No. 199) · BIS 602 Software & Systems Quality · Assoc. Prof. Mohamed Abd Elfattah · "
           "Ahmed Hussein Ali Mustafa · PBIS, Capital University · All money figures are illustrative teaching assumptions (EGP)")

# ---------------- sidebar: assumptions the IT Steering Committee can change ----------------
A = {key: v[0] for key, v in INPUTS.items()}
with st.sidebar:
    st.header("Assumptions")
    st.caption("Move a slider - every result updates.")
    A["budget"] = st.slider("Test budget per release (hours)", 200, 800, int(A["budget"]), 20)
    A["k"] = st.slider("Detection rate per test hour (k)", 0.010, 0.060, float(A["k"]), 0.001, format="%.3f")
    A["p"] = st.slider("P(escaped defect -> incident)", 0.10, 0.80, float(A["p"]), 0.05)
    A["R"] = st.slider("Releases per year", 1, 12, int(A["R"]))
    A["students"] = st.slider("Students affected per disruption hour", 200, 5000, int(A["students"]), 100)
    A["stud_cost"] = st.slider("Cost of one student-hour (EGP)", 5, 50, int(A["stud_cost"]))
    A["peak_mult"] = st.slider("Peak-week cost multiplier", 1.0, 5.0, float(A["peak_mult"]), 0.5)
    A["setup"] = st.number_input("One-off set-up cost (EGP)", 0, 2_000_000, int(A["setup"]), 10_000)
    A["r"] = st.slider("Discount rate", 0.05, 0.35, float(A["r"]), 0.01, format="%.2f")
    alpha = st.slider("Scoring accuracy (1 = expert scores fully right)", 0.0, 1.0, 1.0, 0.1)
    with st.expander("Module scores (Likelihood x Impact)"):
        mods = []
        for name, L, I in MODULES:
            c1, c2 = st.columns(2)
            mods.append((name, c1.number_input(f"{name[:18]} L", 1, 5, L, key=name + "L"),
                         c2.number_input("I", 1, 5, I, key=name + "I")))

reg, fin = run_model(A, mods, alpha=alpha)
go = fin["npv"] > 0

# ---------------- headline ----------------
c = st.columns(5)
c[0].metric("NPV (5 years)", egp(fin["npv"]))
c[1].metric("Payback", f"{fin['payback_m']:.1f} months" if fin["payback_m"] != float("inf") else "Never")
c[2].metric("ROI = ROSI", f"{fin['roi']:.1f}x")
c[3].metric("Loss avoided / year", egp(fin["ben"]))
c[4].metric("Decision", "GO" if go else "NO-GO")

tabs = st.tabs(["Risk register", "Allocation & detection", "Financials & TCO", "Cost of Quality",
                "Economic impact", "Sensitivity", "Monte Carlo", "Decision memo"])

with tabs[0]:
    left, right = st.columns([3, 2])
    left.dataframe(reg[["module", "L", "I", "score", "rank", "D_expert", "C_expert", "exposure"]].sort_values("rank")
                   .style.format({"D_expert": "{:.1f}", "C_expert": "{:,.0f}", "exposure": "{:,.0f}"}), width="stretch")
    fig, ax = plt.subplots(figsize=(4.4, 4))
    grid = np.array([[l * i for i in range(1, 6)] for l in range(5, 0, -1)])
    cmap = plt.matplotlib.colors.ListedColormap(["#7CB342", "#FDD835", "#FB8C00", "#E53935"])
    ax.imshow(grid, cmap=cmap, norm=plt.matplotlib.colors.BoundaryNorm([0, 5, 10, 15, 26], 4), alpha=0.85)
    cells = {}
    for idx, row in reg.iterrows(): cells.setdefault((row.L, row.I), []).append(str(idx + 1))
    for (L, I), ids in cells.items():
        ax.text(I - 1, 5 - L, ",".join(ids), ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="circle", fc="white", ec="black", lw=0.6))
    ax.set_xticks(range(5), [1, 2, 3, 4, 5]); ax.set_yticks(range(5), [5, 4, 3, 2, 1])
    ax.set(xlabel="Impact", ylabel="Likelihood", title="Risk heat map (module #)")
    right.pyplot(fig)

with tabs[1]:
    st.subheader("Where the test hours go")
    st.bar_chart(reg.set_index("module")[["h_uniform", "h_risk"]].rename(columns={"h_uniform": "Uniform", "h_risk": "Risk-based"}),
                 horizontal=True, stack=False, color=[GREY, BLUE])
    q = st.columns(4)
    q[0].metric("Defects found / test hour (uniform)", f"{fin['dph_u']:.4f}")
    q[1].metric("Defects found / test hour (risk-based)", f"{fin['dph_r']:.4f}")
    q[2].metric("Residual risk", f"{fin['resid']:.0%} of uniform")
    q[3].metric("ALE reduction per test hour", egp(fin["ale_per_hour"]))
    st.subheader("Expected annual loss by module (EGP)")
    st.bar_chart(pd.DataFrame({"Uniform": A["R"] * reg.loss_u.values, "Risk-based": A["R"] * reg.loss_r.values}, index=reg.module),
                 horizontal=True, stack=False, color=[GREY, BLUE])
    st.caption("Trade-off: below-average modules get slightly fewer hours, so their loss rises a little; the high-risk modules remove far more loss.")

with tabs[2]:
    k = st.columns(4)
    k[0].metric("TCO uniform (5 yrs)", egp(fin["tco_u"]))
    k[1].metric("TCO risk-based (5 yrs)", egp(fin["tco_r"]))
    k[2].metric("TCO saving", egp(fin["tco_u"] - fin["tco_r"]))
    k[3].metric("BCR", f"{fin['bcr']:.1f}x")
    st.dataframe(fin["cash_flow"].style.format({"net_flow": "{:,.0f}", "pv": "{:,.0f}", "cumulative": "{:,.0f}"}), width="stretch")
    st.bar_chart(fin["cash_flow"].set_index("year")["cumulative"], color=BLUE)
    st.info("ROI = ROSI here: with flat yearly benefit and cost, ROI over the horizon and annualised ROSI are algebraically the same ratio.")

with tabs[3]:
    coq = cost_of_quality(fin, A)
    tot = coq.copy(); tot.loc["Total CoQ"] = tot.sum(); tot["Difference (RB - U)"] = tot["Risk-based"] - tot["Uniform"]
    st.dataframe(tot.style.format("{:,.0f}"), width="stretch")
    st.bar_chart(coq.T, color=[GOLD, GREY, "#6C8EBF", BLUE])

with tabs[4]:
    eco = economic_impact(fin, A)
    e = st.columns(4)
    e[0].metric("Critical incidents avoided / yr", f"{eco.iloc[2, 2]:.1f}")
    e[1].metric("Disruption hours avoided / yr", f"{eco.iloc[3, 2]:.1f}")
    e[2].metric("Staff hours saved / yr", f"{eco.iloc[4, 2]:,.0f}")
    e[3].metric("Student-hours saved / yr", f"{eco.iloc[5, 2]:,.0f}")
    st.dataframe(eco.style.format("{:,.1f}"), width="stretch")

with tabs[5]:
    tor, scen = sensitivity(A)
    st.dataframe(scen.style.format({"npv": "{:,.0f}", "roi": "{:.2f}", "bcr": "{:.2f}", "payback_m": "{:.1f}", "ben": "{:,.0f}", "resid": "{:.1%}"}),
                 width="stretch")
    st.write(f"**Break-even:** NPV = 0 when each incident costs only **{fin['be_mult']:.1%}** of the assumed value.")
    st.bar_chart(tor.set_index("assumption")[["NPV low case", "NPV high case"]], horizontal=True, stack=False, color=[GREY, BLUE])
    st.caption("A slower detection rate gives a higher NPV: when hours find fewer defects, where they go matters more.")

with tabs[6]:
    years = st.select_slider("Simulated years", [100, 250, 500, 1000], 250)
    if st.button("Run Monte Carlo (seed 2026)"):
        mc = monte_carlo(A, years=years)
        yearly = mc.groupby("year")[["loss_u", "loss_r"]].sum()
        m = st.columns(3)
        m[0].metric("Releases: risk-based <= uniform", f"{(mc.loss_r <= mc.loss_u).mean():.0%}")
        m[1].metric("Years: risk-based <= uniform", f"{(yearly.loss_r <= yearly.loss_u).mean():.0%}")
        m[2].metric("Mean loss reduction", f"{1 - yearly.loss_r.mean() / yearly.loss_u.mean():.0%}")
        fig, ax = plt.subplots(figsize=(7, 3))
        bins = np.linspace(0, yearly.loss_u.max() / 1e6, 40)
        ax.hist(yearly.loss_u / 1e6, bins, color=GREY, alpha=0.8, label="Uniform")
        ax.hist(yearly.loss_r / 1e6, bins, color=BLUE, alpha=0.7, label="Risk-based")
        ax.legend(); ax.set(title="Simulated yearly loss (EGP million)", xlabel="EGP million", ylabel="Years")
        st.pyplot(fig)

with tabs[7]:
    tor, scen = sensitivity(A)
    cons = scen.loc["Conservative"]
    st.markdown(f"""
**To:** IT Steering Committee · **From:** Ahmed Hussein Ali Mustafa (BIS-TD-40-UP)
**Recommendation:** {"✅ GO - adopt risk-based testing from the next release" if go and cons['npv'] > 0 else "⚠️ REVIEW the assumptions"}

- NPV **{egp(fin['npv'])}** over {A['n']} years at {A['r']:.0%} (conservative case {egp(cons['npv'])})
- 5-year TCO lower by **{egp(fin['tco_u'] - fin['tco_r'])}**; payback **{fin['payback_m']:.1f} months**
- Residual risk **{fin['resid']:.0%}** of today; ALE reduction **{egp(fin['ale_per_hour'])} per test hour**
- **Risks:** expert scores may be wrong (see conservative case); Login and LMS get slightly fewer hours
- **Conditions:** re-score every release · keep the 10-hour floor · review after 2 releases with real defect data
- **Limitations:** expert judgement, illustrative data, simple detection model, flat yearly flows
""")
