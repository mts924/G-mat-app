#!/usr/bin/env python3
"""
Génère une banque JSON large et calibrée par difficulté (1 à 5)
pour le simulateur GMAT Focus Edition (Quant, Verbal CR, Data Insights).
"""

import argparse
import json
import random
import re
from pathlib import Path
from datasets import load_dataset

# Exclusion géométrie / schémas (hors programme GMAT Focus)
GEOMETRY_RE = re.compile(
    r"\b("
    r"triangle|triangles|circle|circles|radius|radii|diameter|circumference|"
    r"polygon|pentagon|hexagon|octagon|quadrilateral|trapezoid|parallelogram|rhombus|"
    r"rectangle|rectangular|hypotenuse|isosceles|equilateral|chord|tangent|arc|"
    r"angle|angles|degree|degrees|perpendicular|cylinder|sphere|cone|prism|"
    r"perimeter|diagonal|diagonals|figure above|figure below|diagram|shown above|shown below"
    r")\b",
    re.IGNORECASE,
)

HARD_QUANT_RE = re.compile(
    r"\b(probability|combination|permutation|remainder|divisible|prime|integer|"
    r"standard deviation|compound|rate|mixture|inequality|absolute value|sequence)\b",
    re.IGNORECASE,
)

HARD_VERBAL_RE = re.compile(
    r"\b(assumption|flaw|evaluate|paradox|discrepancy|parallel|principle|vulnerable|boldface)\b",
    re.IGNORECASE,
)

OPTION_PREFIX_RE = re.compile(r"^[A-Ea-e]\s*[\)\.\:]\s*")
LETTER_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def assign_quantile_difficulties(items: list[dict], score_key: str = "_score") -> None:
    """Répartit les items en 5 niveaux de difficulté équilibrés (1=Facile .. 5=Très difficile)."""
    if not items:
        return
    ordered = sorted(items, key=lambda x: x[score_key])
    n = len(ordered)
    for idx, item in enumerate(ordered):
        tier = min(5, max(1, int((idx / n) * 5) + 1))
        item["difficulty"] = tier
        item.pop(score_key, None)


def load_quant_aqua(limit: int, rng: random.Random) -> list[dict]:
    print("Téléchargement de deepmind/aqua_rat...")
    ds = load_dataset("deepmind/aqua_rat")
    items = []
    seen = set()

    for split in ("test", "validation", "train"):
        if split not in ds:
            continue
        for row in ds[split]:
            prompt = (row.get("question") or "").strip()
            options = row.get("options") or []
            correct_letter = (row.get("correct") or "").strip().upper()
            rationale = (row.get("rationale") or "").strip()

            if not prompt or len(options) != 5 or correct_letter not in LETTER_TO_IDX:
                continue
            if GEOMETRY_RE.search(prompt) or prompt in seen:
                continue
            seen.add(prompt)

            cleaned = [OPTION_PREFIX_RE.sub("", str(opt)).strip() for opt in options]
            if any(not c for c in cleaned):
                continue

            # Heuristique de complexité pour l'adaptativité
            score = (
                len(rationale) * 0.015
                + len(prompt) * 0.008
                + len(HARD_QUANT_RE.findall(prompt)) * 2.2
                + (1.5 if "^" in prompt or "/" in prompt or "%" in prompt else 0.0)
            )
            items.append({
                "id": f"Q_AQUA_{len(items) + 1}",
                "section": "Q",
                "type": "ps",
                "topic": "Quant — Problem Solving",
                "prompt": prompt,
                "choices": cleaned,
                "correct": LETTER_TO_IDX[correct_letter],
                "explanation": rationale or "Aucune explication fournie.",
                "_score": score,
            })

    rng.shuffle(items)
    selected = items[:limit]
    assign_quantile_difficulties(selected)
    print(f"  -> {len(selected)} questions Quant prêtes (niveaux 1 à 5).")
    return selected


def load_verbal_reclor(limit: int, rng: random.Random) -> list[dict]:
    print("Téléchargement de tasksource/reclor...")
    ds = load_dataset("tasksource/reclor")
    items = []
    seen = set()

    for split in ("validation", "train"):
        if split not in ds:
            continue
        for row in ds[split]:
            passage = (row.get("context") or "").strip()
            prompt = (row.get("question") or "").strip()
            answers = row.get("answers") or []
            label = row.get("label")

            if not passage or not prompt or not isinstance(label, int):
                continue
            if not (0 <= label < len(answers)):
                continue
            key = (passage, prompt)
            if key in seen:
                continue
            seen.add(key)

            avg_opt_len = sum(len(str(a)) for a in answers) / max(1, len(answers))
            score = (
                len(passage) * 0.01
                + avg_opt_len * 0.03
                + len(HARD_VERBAL_RE.findall(prompt)) * 2.5
            )
            items.append({
                "id": f"V_RECLOR_{len(items) + 1}",
                "section": "V",
                "type": "cr",
                "topic": "Verbal — Critical Reasoning",
                "passage": passage,
                "prompt": prompt,
                "choices": [str(a).strip() for a in answers],
                "correct": label,
                "explanation": "ReClor ne fournit pas d'explication rédigée : tu peux analyser ton erreur avec un LLM local.",
                "_score": score,
            })

    rng.shuffle(items)
    selected = items[:limit]
    assign_quantile_difficulties(selected)
    print(f"  -> {len(selected)} questions Verbal CR prêtes (niveaux 1 à 5).")
    return selected


# =============================================================================
# GÉNÉRATEURS DATA INSIGHTS (5 FORMATS OFFICIELS, CALCULS 100 % EXACTS)
# =============================================================================

DS_CHOICES = [
    "Statement (1) ALONE is sufficient, but statement (2) alone is not sufficient.",
    "Statement (2) ALONE is sufficient, but statement (1) alone is not sufficient.",
    "BOTH statements TOGETHER are sufficient, but NEITHER statement alone is sufficient.",
    "EACH statement ALONE is sufficient.",
    "Statements (1) and (2) TOGETHER are NOT sufficient.",
]

CITIES = [
    "Lyon", "Lille", "Bordeaux", "Nantes", "Marseille", "Strasbourg",
    "Toulouse", "Nice", "Rennes", "Montpellier", "Grenoble", "Dijon",
    "Zurich", "Milan", "Madrid", "Lisbon", "Munich", "Vienna", "Prague", "Dublin",
]


def gen_ds(idx: int, rng: random.Random) -> dict:
    variant = idx % 8
    if variant == 0:
        k = rng.choice([15, 21, 35, 45, 55, 63, 77])
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 3,
            "prompt": "If x and y are integers, is x + y odd?",
            "statements": [f"(1) x² − y² = {k}", "(2) x is even"],
            "choices": DS_CHOICES, "correct": 0,
            "explanation": f"(1) (x − y)(x + y) = {k}. Since {k} is odd and x, y are integers, both factors must be odd, so x + y is odd (Sufficient). (2) Gives no info on y (Not sufficient). Answer: A.",
        }
    if variant == 1:
        a, b = rng.choice([(2, 5), (3, 4), (3, 7), (4, 5), (5, 2)])
        s, d = rng.randint(12, 30), rng.randint(2, 10)
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 1,
            "prompt": f"What is the value of {a}x + {b}y?",
            "statements": [f"(1) x + y = {s}", f"(2) x − y = {d}"],
            "choices": DS_CHOICES, "correct": 2,
            "explanation": f"Neither statement alone uniquely determines {a}x + {b}y (since {a} ≠ {b}). Together, the two independent linear equations uniquely determine x and y. Answer: C.",
        }
    if variant == 2:
        k = rng.choice([3, 4, 5, 6, 7])
        s, d = rng.randint(10, 25), rng.randint(2, 9)
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 2,
            "prompt": f"What is the value of {k}x + {k}y?",
            "statements": [f"(1) x + y = {s}", f"(2) x − y = {d}"],
            "choices": DS_CHOICES, "correct": 0,
            "explanation": f"(1) {k}x + {k}y = {k}(x + y) = {k} × {s} = {k*s} (Sufficient). (2) Knowing x − y does not fix x + y (Not sufficient). Answer: A.",
        }
    if variant == 3:
        c = rng.randint(2, 8)
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 2,
            "prompt": "Is x > y?",
            "statements": ["(1) x² > y²", f"(2) x − y > {c}"],
            "choices": DS_CHOICES, "correct": 1,
            "explanation": f"(1) Not sufficient: x = −5, y = 2 satisfies x² > y² with x < y. (2) x − y > {c} > 0 guarantees x > y (Sufficient). Answer: B.",
        }
    if variant == 4:
        m = rng.randint(4, 12)
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 3,
            "prompt": f"If x is a positive integer, is x > {m}?",
            "statements": [f"(1) x² > {m*m}", f"(2) 2x + 3 > {2*m + 3}"],
            "choices": DS_CHOICES, "correct": 3,
            "explanation": f"Since x > 0, (1) x² > {m*m} ⇔ x > {m} (Sufficient), and (2) 2x > {2*m} ⇔ x > {m} (Sufficient). Answer: D.",
        }
    if variant == 5:
        a = rng.randint(2, 6)
        b = a + rng.randint(2, 5)
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 4,
            "prompt": "Is x > 0?",
            "statements": [f"(1) x² > {a*a}", f"(2) x < {b}"],
            "choices": DS_CHOICES, "correct": 4,
            "explanation": f"Both statements allow x = −{a+1} (negative) and x = {a+1} (positive, since {a+1} < {b}). Together still not sufficient. Answer: E.",
        }
    if variant == 6:
        r = rng.choice([1, 2, 3])
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 4,
            "prompt": "If n is a positive integer, what is the remainder when n is divided by 4?",
            "statements": ["(1) n is odd", f"(2) n = 8k + {r} for some positive integer k"],
            "choices": DS_CHOICES, "correct": 1,
            "explanation": f"(1) Odd numbers leave remainder 1 or 3 mod 4 (Not sufficient). (2) 8k + {r} = 4(2k) + {r}, so the remainder is always {r} (Sufficient). Answer: B.",
        }
    return {
        "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 5,
        "prompt": "If x and y are integers, is x + y odd?",
        "statements": ["(1) x · y is even", "(2) x + 2y is even"],
        "choices": DS_CHOICES, "correct": 4,
        "explanation": "From (2), since 2y is always even, x must be even. That automatically makes x · y even in (1) regardless of whether y is even or odd. Thus x + y can be even or odd. Answer: E.",
    }


def gen_table(idx: int, rng: random.Random) -> dict:
    chosen = rng.sample(CITIES, 6)
    rows = []
    revs = rng.sample([round(x * 0.4, 1) for x in range(20, 48)], 6)
    orders = rng.sample(list(range(45, 115, 3)), 6)
    ontimes = rng.sample([round(86.0 + x * 0.5, 1) for x in range(24)], 6)

    for i in range(6):
        rev = revs[i]
        margin = rng.uniform(0.18, 0.34)
        cost = round(rev * (1 - margin), 1)
        rows.append([chosen[i], rev, cost, orders[i], ontimes[i]])

    max_rev_row = max(rows, key=lambda r: r[1])
    max_ord_row = max(rows, key=lambda r: r[3])
    s1_ans = "Yes" if max_rev_row[0] == max_ord_row[0] else "No"

    sorted_ot = sorted(r[4] for r in rows)
    median_ot = (sorted_ot[2] + sorted_ot[3]) / 2
    delta = rng.choice([-0.8, 0.8])
    thresh_ot = round(median_ot + delta, 1)
    s2_ans = "Yes" if median_ot > thresh_ot else "No"

    # Statement 3: margin threshold on top-2 revenue rows
    top2 = sorted(rows, key=lambda r: r[1], reverse=True)[:2]
    margins = [(r[1] - r[2]) / r[1] * 100 for r in top2]
    min_m = min(margins)
    thresh_m = round(min_m + rng.choice([-2.5, 2.5]), 1)
    s3_ans = "Yes" if all(m >= thresh_m for m in margins) else "No"

    diff = rng.choice([2, 3, 4, 5])
    return {
        "id": f"DI_TBL_{idx}", "section": "DI", "type": "table", "topic": "Table Analysis", "difficulty": diff,
        "prompt": "The table below shows quarterly operational data for 6 regional hubs. Click any column header to sort. Select Yes if the statement is verified as true from the table; otherwise select No.",
        "columns": ["Hub", "Revenue ($M)", "Cost ($M)", "Orders (k)", "On-Time (%)"],
        "rows": rows,
        "subStatements": [
            {"text": "The hub with the highest Revenue also recorded the highest number of Orders.", "answer": s1_ans},
            {"text": f"The median On-Time (%) across the 6 hubs is strictly greater than {thresh_ot}%.", "answer": s2_ans},
            {"text": f"Both of the two highest-Revenue hubs achieved a profit margin ((Revenue − Cost) / Revenue) of at least {thresh_m}%.", "answer": s3_ans},
        ],
        "explanation": (
            f"1) {s1_ans}: Highest Revenue is {max_rev_row[0]} (${max_rev_row[1]}M); highest Orders is {max_ord_row[0]} ({max_ord_row[3]}k). "
            f"2) {s2_ans}: Median On-Time = ({sorted_ot[2]} + {sorted_ot[3]}) / 2 = {median_ot:.2f}% vs {thresh_ot}%. "
            f"3) {s3_ans}: Top-2 hubs are {top2[0][0]} ({margins[0]:.1f}%) and {top2[1][0]} ({margins[1]:.1f}%) vs {thresh_m}%."
        ),
    }


def gen_graph(idx: int, rng: random.Random) -> dict:
    q1_a = rng.choice([20, 25, 40])
    pct_inc = rng.choice([40, 60, 80, 100, 120, 140])
    q4_a = int(q1_a * (1 + pct_inc / 100))
    q2_a = rng.randint(q1_a + 2, max(q1_a + 4, q4_a - 4))
    q3_a = rng.randint(q2_a, max(q2_a + 2, q4_a - 2))
    vals_a = [q1_a, q2_a, q3_a, q4_a]
    vals_b = [rng.randint(20, 55) for _ in range(4)]

    sum_a, sum_b = sum(vals_a), sum(vals_b)
    share_a = round(100 * sum_a / (sum_a + sum_b), 1)
    y_max = int(((max(vals_a + vals_b) // 10) + 2) * 10)

    opts1 = sorted({str(pct_inc), str(pct_inc + 20), str(max(10, pct_inc - 20)), str(pct_inc + 40)})
    opts2 = sorted({
        f"{share_a:.1f}",
        f"{max(5.0, share_a - 4.2):.1f}",
        f"{min(95.0, share_a + 4.2):.1f}",
        f"{min(95.0, share_a + 8.5):.1f}",
    })

    diff = rng.choice([1, 2, 3, 4])
    return {
        "id": f"DI_GRP_{idx}", "section": "DI", "type": "graph", "topic": "Graphics Interpretation", "difficulty": diff,
        "prompt": "The chart displays quarterly unit sales (in thousands) for Division Alpha and Division Beta. Use the chart to complete both statements.",
        "chartData": {
            "labels": ["Q1", "Q2", "Q3", "Q4"],
            "seriesA": {"name": "Division Alpha", "values": vals_a, "color": "#0f3d75"},
            "seriesB": {"name": "Division Beta", "values": vals_b, "color": "#0284c7"},
            "yMax": y_max,
        },
        "dropdowns": [
            {
                "prefix": "From Q1 to Q4, Division Alpha's quarterly sales increased by",
                "suffix": "percent.",
                "options": opts1,
                "answer": str(pct_inc),
            },
            {
                "prefix": "Across all four quarters combined, Division Alpha accounted for approximately",
                "suffix": "percent of total combined sales (Alpha + Beta).",
                "options": opts2,
                "answer": f"{share_a:.1f}",
            },
        ],
        "explanation": f"1) ({q4_a} − {q1_a}) / {q1_a} = {pct_inc}%. 2) Alpha = {sum_a}k, Beta = {sum_b}k, Total = {sum_a + sum_b}k → {sum_a}/{sum_a + sum_b} ≈ {share_a:.1f}%.",
    }


def gen_twopart(idx: int, rng: random.Random) -> dict:
    pool_vals = [3, 4, 5, 6, 7, 8, 9, 10]
    x, y = rng.sample(pool_vals, 2)
    r1, r2 = rng.choice([(50, 30), (60, 35), (45, 25), (70, 40), (80, 50)])
    budget = (x + y) * 1000
    leads = r1 * x + r2 * y

    distractors = [v for v in pool_vals if v not in (x, y)]
    chosen = sorted([x, y] + rng.sample(distractors, 3))
    rows = [f"${v:,}" for v in [c * 1000 for c in chosen]]
    ix, iy = chosen.index(x), chosen.index(y)

    diff = rng.choice([2, 3, 4, 5])
    return {
        "id": f"DI_TPA_{idx}", "section": "DI", "type": "twopart", "topic": "Two-Part Analysis", "difficulty": diff,
        "prompt": (
            f"A marketing team allocates a total monthly budget of ${budget:,} between Search Ads and Social Ads. "
            f"Search Ads generate {r1} leads per $1,000 spent, while Social Ads generate {r2} leads per $1,000 spent. "
            f"To generate exactly {leads} leads while spending the full ${budget:,}, select the monthly spending for Search Ads and for Social Ads."
        ),
        "colHeaders": ["Search Ads", "Social Ads"],
        "rows": rows,
        "correct": [ix, iy],
        "explanation": f"Let x, y be spending in $k: x + y = {x + y} and {r1}x + {r2}y = {leads}. Solving gives x = {x} (${x*1000:,} Search) and y = {y} (${y*1000:,} Social).",
    }


MSR_BANK = [
    {
        "id": "DI_MSR_1", "section": "DI", "type": "msr", "topic": "Multi-Source Reasoning", "difficulty": 4,
        "tabs": [
            {"title": "Email — Product Lead", "html": "<p><strong>Subject:</strong> Solar Battery Pack Supplier</p><p>For an order of <strong>2,000 units</strong>, our three hard requirements are:</p><ul><li>Effective unit cost ≤ <strong>$145.00</strong></li><li>Defect rate < <strong>1.5%</strong></li><li>Lead time ≤ <strong>6 weeks</strong></li></ul>"},
            {"title": "Supplier Specs", "html": "<table class='di-table'><thead><tr><th>Supplier</th><th>Base Cost</th><th>Bulk Discount</th><th>Defect Rate</th><th>Lead Time</th></tr></thead><tbody><tr><td>Helios Corp</td><td>$155</td><td>10% (≥ 1,500)</td><td>1.2%</td><td>5 weeks</td></tr><tr><td>VoltaTech</td><td>$140</td><td>None</td><td>1.6%</td><td>4 weeks</td></tr><tr><td>NordicCell</td><td>$150</td><td>5% (≥ 2,000)</td><td>0.9%</td><td>7 weeks</td></tr></tbody></table>"},
            {"title": "Logistics Memo", "html": "<p><strong>Expedited Freight:</strong> NordicCell can cut lead time from <strong>7 weeks to 4 weeks</strong> for a flat surcharge of <strong>$6,000</strong> on any order up to 2,500 units.</p>"},
        ],
        "prompt": "Using the three tabs, select Yes if the statement is supported; otherwise select No.",
        "subStatements": [
            {"text": "For 2,000 units, Helios Corp satisfies all three hard requirements.", "answer": "Yes"},
            {"text": "With expedited freight, NordicCell's effective unit cost for 2,000 units is at or below $145.00.", "answer": "No"},
            {"text": "VoltaTech offers the lowest effective unit cost for 2,000 units among the three suppliers.", "answer": "No"},
        ],
        "explanation": "1) Yes: Helios = $155×0.90 = $139.50, 1.2%, 5 wks. 2) No: NordicCell = $150×0.95 + $6,000/2,000 = $142.50 + $3 = $145.50. 3) No: Helios ($139.50) < VoltaTech ($140).",
    },
    {
        "id": "DI_MSR_2", "section": "DI", "type": "msr", "topic": "Multi-Source Reasoning", "difficulty": 5,
        "tabs": [
            {"title": "CFO Memo", "html": "<p><strong>Cloud Migration Cap:</strong> Total <strong>Year-1 cost</strong> (migration fee + 12 months of hosting) must not exceed <strong>$240,000</strong>, and guaranteed uptime must be at least <strong>99.95%</strong>.</p>"},
            {"title": "Vendor Bids", "html": "<table class='di-table'><thead><tr><th>Vendor</th><th>Migration Fee</th><th>Monthly Hosting</th><th>Uptime SLA</th></tr></thead><tbody><tr><td>StratosCloud</td><td>$36,000</td><td>$16,500</td><td>99.99%</td></tr><tr><td>NimbusOps</td><td>$18,000</td><td>$18,000</td><td>99.95%</td></tr><tr><td>AeroHost</td><td>$24,000</td><td>$15,000</td><td>99.90%</td></tr></tbody></table>"},
            {"title": "IT Audit Note", "html": "<p>StratosCloud requires an additional <strong>$12,000</strong> third-party security certification in Year 1. NimbusOps includes security certification at no extra cost.</p>"},
        ],
        "prompt": "Using the three tabs, evaluate each statement below (Yes / No).",
        "subStatements": [
            {"text": "Including the security certification, StratosCloud exceeds the CFO's Year-1 budget cap.", "answer": "Yes"},
            {"text": "NimbusOps meets both the Year-1 budget cap and the uptime requirement.", "answer": "Yes"},
            {"text": "AeroHost meets the CFO's uptime requirement.", "answer": "No"},
        ],
        "explanation": "1) Yes: Stratos = $36k + 12×$16.5k ($198k) + $12k = $246k (> $240k). 2) Yes: Nimbus = $18k + 12×$18k ($216k) = $234k (≤ $240k) and 99.95% SLA. 3) No: AeroHost is 99.90% (< 99.95%).",
    },
    {
        "id": "DI_MSR_3", "section": "DI", "type": "msr", "topic": "Multi-Source Reasoning", "difficulty": 3,
        "tabs": [
            {"title": "Operations Brief", "html": "<p>Our airline is choosing one new European route for Summer. A route is approved only if projected <strong>monthly net profit</strong> (Revenue − Operating Cost) is at least <strong>€90,000</strong> and average load factor is at least <strong>80%</strong>.</p>"},
            {"title": "Route Projections", "html": "<table class='di-table'><thead><tr><th>Route</th><th>Monthly Revenue</th><th>Operating Cost</th><th>Load Factor</th></tr></thead><tbody><tr><td>Paris–Porto</td><td>€420,000</td><td>€325,000</td><td>84%</td></tr><tr><td>Paris–Oslo</td><td>€510,000</td><td>€410,000</td><td>78%</td></tr><tr><td>Paris–Bari</td><td>€360,000</td><td>€275,000</td><td>82%</td></tr></tbody></table>"},
            {"title": "Airport Fee Update", "html": "<p>Porto airport will apply a temporary summer landing surcharge of <strong>€8,000 per month</strong> starting June 1, not yet included in the Operating Cost column.</p>"},
        ],
        "prompt": "Using all three tabs, indicate whether each statement is supported (Yes / No).",
        "subStatements": [
            {"text": "After the Porto surcharge, Paris–Porto still meets the €90,000 monthly profit target.", "answer": "No"},
            {"text": "Paris–Oslo has the highest projected monthly net profit among the three routes.", "answer": "Yes"},
            {"text": "At least one of the three routes satisfies both approval criteria.", "answer": "No"},
        ],
        "explanation": "1) No: Porto profit = €420k − €325k − €8k = €87k (< €90k). 2) Yes: Oslo = €100k > Porto (€87k) > Bari (€85k). 3) No: Porto fails profit (€87k), Oslo fails load factor (78%), Bari fails profit (€85k).",
    },
]


def build_data_insights(limit: int, rng: random.Random) -> list[dict]:
    items = list(MSR_BANK)
    i = 1
    while len(items) < limit:
        items.append(gen_ds(i, rng))
        if len(items) < limit:
            items.append(gen_table(i, rng))
        if len(items) < limit:
            items.append(gen_graph(i, rng))
        if len(items) < limit:
            items.append(gen_twopart(i, rng))
        i += 1
    rng.shuffle(items)
    print(f"  -> {len(items)} questions Data Insights générées (5 formats, niveaux 1 à 5).")
    return items[:limit]


def main():
    parser = argparse.ArgumentParser(description="Génère une banque JSON adaptative pour GMAT Focus.")
    parser.add_argument("--quant", type=int, default=400, help="Nombre de questions Quant (défaut: 400)")
    parser.add_argument("--verbal", type=int, default=400, help="Nombre de questions Verbal CR (défaut: 400)")
    parser.add_argument("--di", type=int, default=120, help="Nombre de questions Data Insights (défaut: 120)")
    parser.add_argument("--seed", type=int, default=None, help="Graine aléatoire optionnelle")
    parser.add_argument("--out", type=str, default="gmat_focus_bank.json", help="Fichier JSON de sortie")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    bank = {
        "Q": load_quant_aqua(args.quant, rng),
        "V": load_verbal_reclor(args.verbal, rng),
        "DI": build_data_insights(args.di, rng),
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"\nFichier généré : {out_path.resolve()} ({size_kb:.1f} Ko)")


if __name__ == "__main__":
    main()
