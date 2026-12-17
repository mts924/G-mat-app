#!/usr/bin/env python3
"""
Génère une banque JSON compatible avec le simulateur GMAT Focus Edition
à partir des datasets Hugging Face deepmind/aqua_rat (Quant) et tasksource/reclor (Verbal CR).
"""

import argparse
import json
import random
import re
from pathlib import Path
from datasets import load_dataset

# Mots-clés de géométrie / schémas exclus du GMAT Focus Edition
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

OPTION_PREFIX_RE = re.compile(r"^[A-Ea-e]\s*[\)\.\:]\s*")
LETTER_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}

# Questions Data Insights conservées par défaut (non présentes dans AQuA-RAT / ReClor)
DEFAULT_DI = [
    {
        "id": "DI1",
        "section": "DI",
        "type": "ds",
        "topic": "Data Sufficiency",
        "prompt": "If x and y are integers, is x + y odd?",
        "statements": ["(1) x² − y² = 15", "(2) x is even"],
        "choices": [
            "Statement (1) ALONE is sufficient, but statement (2) alone is not sufficient.",
            "Statement (2) ALONE is sufficient, but statement (1) alone is not sufficient.",
            "BOTH statements TOGETHER are sufficient, but NEITHER statement alone is sufficient.",
            "EACH statement ALONE is sufficient.",
            "Statements (1) and (2) TOGETHER are NOT sufficient.",
        ],
        "correct": 0,
        "explanation": "(1) (x − y)(x + y) = 15. Both integer factors must be odd, so x + y is odd (Sufficient). (2) Gives no info on y (Not sufficient).",
    },
    {
        "id": "DI2",
        "section": "DI",
        "type": "table",
        "topic": "Table Analysis",
        "prompt": "The table below shows quarterly operational data for 6 regional warehouses. Click any column header to sort. For each statement, select Yes if it can be verified as true from the table; otherwise select No.",
        "columns": ["Warehouse", "Revenue ($M)", "Cost ($M)", "Orders (k)", "On-Time (%)"],
        "rows": [
            ["Lyon", 14.2, 10.6, 85, 94.0],
            ["Lille", 11.8, 9.4, 72, 91.5],
            ["Bordeaux", 9.5, 7.1, 60, 96.2],
            ["Nantes", 12.6, 9.8, 80, 89.0],
            ["Marseille", 16.0, 12.8, 95, 92.5],
            ["Strasbourg", 8.4, 6.3, 50, 95.0],
        ],
        "subStatements": [
            {"text": "The warehouse with the highest Revenue also has the highest number of Orders.", "answer": "Yes"},
            {"text": "The median On-Time (%) across the 6 warehouses is greater than 93.5%.", "answer": "No"},
            {"text": "Every warehouse with an On-Time rate of at least 94.0% achieved a profit margin ((Revenue − Cost) / Revenue) of at least 25%.", "answer": "Yes"},
        ],
        "explanation": "1) Yes: Marseille leads both Revenue ($16.0M) and Orders (95k). 2) No: median = (92.5 + 94.0)/2 = 93.25%. 3) Yes: Lyon (25.35%), Strasbourg (25.0%), Bordeaux (25.26%) are all >= 25%.",
    },
    {
        "id": "DI3",
        "section": "DI",
        "type": "graph",
        "topic": "Graphics Interpretation",
        "prompt": "The chart displays quarterly electric vehicle (EV) sales (in thousands of units) for Region North and Region South. Use the chart to complete both statements.",
        "chartData": {
            "labels": ["Q1", "Q2", "Q3", "Q4"],
            "seriesA": {"name": "Region North", "values": [20, 28, 36, 48], "color": "#0f3d75"},
            "seriesB": {"name": "Region South", "values": [30, 32, 34, 42], "color": "#0284c7"},
            "yMax": 55,
        },
        "dropdowns": [
            {"prefix": "From Q1 to Q4, Region North's quarterly EV sales increased by", "suffix": "percent.", "options": ["40", "110", "140", "240"], "answer": "140"},
            {"prefix": "Across all four quarters combined, Region North accounted for approximately", "suffix": "percent of total EV sales (North + South).", "options": ["44.4", "48.9", "51.1", "53.3"], "answer": "48.9"},
        ],
        "explanation": "1) (48 − 20)/20 = 140%. 2) North = 132k, South = 138k, Total = 270k → 132/270 ≈ 48.9%.",
    },
    {
        "id": "DI4",
        "section": "DI",
        "type": "twopart",
        "topic": "Two-Part Analysis",
        "prompt": "A startup allocates a total monthly marketing budget of $12,000 between two channels: Search Ads and Social Ads. Search Ads yield an average of 50 leads per $1,000 spent, while Social Ads yield an average of 30 leads per $1,000 spent. The startup wants to generate exactly 500 leads in the month while spending the entire $12,000 budget. Select the monthly spending for Search Ads and for Social Ads.",
        "colHeaders": ["Search Ads", "Social Ads"],
        "rows": ["$3,000", "$5,000", "$6,000", "$7,000", "$9,000"],
        "correct": [3, 1],
        "explanation": "x + y = 12 and 50x + 30y = 500 → 20x = 140 → x = 7 ($7,000 Search) and y = 5 ($5,000 Social).",
    },
    {
        "id": "DI5",
        "section": "DI",
        "type": "msr",
        "topic": "Multi-Source Reasoning",
        "tabs": [
            {"title": "Email — Product Lead", "html": "<p><strong>Subject:</strong> Solar Battery Pack Supplier Selection</p><p>Our <strong>three hard requirements</strong> for an order of <strong>2,000 units</strong> are:</p><ul><li>Effective unit cost at or below <strong>$145.00</strong></li><li>Defect rate strictly below <strong>1.5%</strong></li><li>Delivery lead time of no more than <strong>6 weeks</strong></li></ul>"},
            {"title": "Supplier Specs", "html": "<table class='di-table'><thead><tr><th>Supplier</th><th>Base Unit Cost</th><th>Bulk Discount</th><th>Defect Rate</th><th>Lead Time</th></tr></thead><tbody><tr><td>Helios Corp</td><td>$155</td><td>10% (≥ 1,500 units)</td><td>1.2%</td><td>5 weeks</td></tr><tr><td>VoltaTech</td><td>$140</td><td>None</td><td>1.6%</td><td>4 weeks</td></tr><tr><td>NordicCell</td><td>$150</td><td>5% (≥ 2,000 units)</td><td>0.9%</td><td>7 weeks</td></tr></tbody></table>"},
            {"title": "Logistics Memo", "html": "<p><strong>Expedited Freight Option:</strong> NordicCell offers expedited air-freight cutting lead time from <strong>7 weeks to 4 weeks</strong> for a flat surcharge of <strong>$6,000</strong> on any order up to 2,500 units.</p>"},
        ],
        "prompt": "Using the three tabs, evaluate each statement below. Select Yes if the statement is supported by the information provided; otherwise select No.",
        "subStatements": [
            {"text": "For an order of 2,000 units, Helios Corp satisfies all three hard requirements.", "answer": "Yes"},
            {"text": "With the expedited air-freight option, NordicCell's effective unit cost for 2,000 units meets the Product Lead's cost requirement.", "answer": "No"},
            {"text": "VoltaTech offers the lowest effective unit cost for a 2,000-unit order among the three suppliers.", "answer": "No"},
        ],
        "explanation": "1) Yes: Helios = $139.50, 1.2%, 5 wks. 2) No: NordicCell = $142.50 + $3.00 = $145.50 (> $145). 3) No: Helios ($139.50) < VoltaTech ($140).",
    },
]


def load_quant_aqua(limit: int, rng: random.Random) -> list[dict]:
    print("Téléchargement de deepmind/aqua_rat...")
    ds = load_dataset("deepmind/aqua_rat")
    items = []
    seen = set()

    # On privilégie validation/test (souvent plus propres) puis train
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
            if GEOMETRY_RE.search(prompt):
                continue
            if prompt in seen:
                continue
            seen.add(prompt)

            cleaned_choices = [OPTION_PREFIX_RE.sub("", str(opt)).strip() for opt in options]
            if any(not c for c in cleaned_choices):
                continue

            items.append({
                "id": f"Q_AQUA_{len(items) + 1}",
                "section": "Q",
                "type": "ps",
                "topic": "Quant — Problem Solving",
                "prompt": prompt,
                "choices": cleaned_choices,
                "correct": LETTER_TO_IDX[correct_letter],
                "explanation": rationale or "Aucune explication fournie.",
            })

    rng.shuffle(items)
    selected = items[:limit]
    print(f"  -> {len(selected)} questions Quant sélectionnées (sur {len(items)} filtrées hors géométrie).")
    return selected


def load_verbal_reclor(limit: int, rng: random.Random) -> list[dict]:
    print("Téléchargement de tasksource/reclor...")
    ds = load_dataset("tasksource/reclor")
    items = []
    seen = set()

    # Uniquement train et validation (le split test a label = -1)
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

            items.append({
                "id": f"V_RECLOR_{len(items) + 1}",
                "section": "V",
                "type": "cr",
                "topic": "Verbal — Critical Reasoning",
                "passage": passage,
                "prompt": prompt,
                "choices": [str(a).strip() for a in answers],
                "correct": label,
                "explanation": "ReClor ne contient pas d'explication rédigée : tu peux copier la question dans un LLM local pour débriefer ton erreur.",
            })

    rng.shuffle(items)
    selected = items[:limit]
    print(f"  -> {len(selected)} questions Verbal CR sélectionnées (sur {len(items)} disponibles).")
    return selected


def main():
    parser = argparse.ArgumentParser(description="Génère une banque JSON pour le simulateur GMAT Focus.")
    parser.add_argument("--quant", type=int, default=200, help="Nombre de questions Quant (défaut: 200)")
    parser.add_argument("--verbal", type=int, default=200, help="Nombre de questions Verbal CR (défaut: 200)")
    parser.add_argument("--seed", type=int, default=None, help="Graine aléatoire optionnelle")
    parser.add_argument("--out", type=str, default="gmat_focus_bank.json", help="Fichier JSON de sortie")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    bank = {
        "Q": load_quant_aqua(args.quant, rng),
        "V": load_verbal_reclor(args.verbal, rng),
        "DI": DEFAULT_DI,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"\nFichier généré : {out_path.resolve()} ({size_kb:.1f} Ko)")
    print("Tu peux maintenant le charger via 'Importer une banque JSON' sur ton simulateur.")


if __name__ == "__main__":
    main()