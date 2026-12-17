#!/usr/bin/env python3
"""
build_gmat_bank.py — Générateur de banque GMAT Focus Edition (Haute Fidélité, 0 % AQuA-RAT).

Principes de qualité :
- Quant (Problem Solving) : 100 % généré et vérifié mathématiquement en Python sur
  18 archétypes officiels GMAT Focus (niveaux 1 à 5 équilibrés), zéro bruit crowdsourcé,
  énoncés propres en anglais GMAT, choix numériques strictement triés par ordre croissant
  avec espacement crédible des distracteurs.
- Verbal : 6 passages Reading Comprehension de style GMAT (18 questions liées par passageId
  à 5 choix A–E) + Critical Reasoning issu de tasksource/reclor (splits validation/train
  uniquement, filtré et dédoublonné).
- Data Insights : 5 formats officiels 100 % exacts mathématiquement :
  * Data Sufficiency (14 archétypes hors géométrie, réponses A–E équilibrées)
  * Table Analysis (4 contextes variés, colonnes triables)
  * Graphics Interpretation (4 contextes variés, menus déroulants triés)
  * Two-Part Analysis (3 archétypes : budgets marketing, portefeuille financier, production)
  * Multi-Source Reasoning (6 scénarios business complets à 3 onglets)
"""

import argparse
import json
import math
import random
import re
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


def make_sorted_choices(correct_val, distractors, fmt=str, allow_negative=False, min_val=None, fallback_step=None):
    """Construit exactement 5 choix distincts, strictement triés par ordre croissant, avec espacement crédible."""
    vals = [correct_val]
    for d in distractors:
        if d is None:
            continue
        if not allow_negative and d <= 0:
            continue
        if min_val is not None and d < min_val:
            continue
        if all(abs(d - v) > 1e-9 for v in vals):
            vals.append(d)

    if fallback_step is not None:
        step = fallback_step
    elif isinstance(correct_val, int):
        if correct_val % 50 == 0 and correct_val >= 100:
            step = 50
        elif correct_val % 25 == 0 and correct_val >= 50:
            step = 25
        elif correct_val % 10 == 0 and correct_val >= 40:
            step = 10
        elif correct_val % 5 == 0 and correct_val >= 15:
            step = 5
        elif correct_val >= 40:
            step = 2
        else:
            step = 1
    else:
        step = 0.5

    k = 1
    while len(vals) < 5:
        for sign in (1, -1):
            cand = correct_val + sign * k * step
            if not allow_negative and cand <= 0:
                continue
            if min_val is not None and cand < min_val:
                continue
            if all(abs(cand - v) > 1e-9 for v in vals):
                vals.append(cand)
                if len(vals) == 5:
                    break
        k += 1

    vals = sorted(vals[:5])
    choices = [fmt(v) for v in vals]
    correct_idx = next(i for i, v in enumerate(vals) if abs(v - correct_val) <= 1e-9)
    assert len(set(choices)) == 5, f"Choix dupliqués détectés: {choices}"
    return choices, correct_idx


def make_sorted_fraction_choices(fav: int, den: int, offsets=(-6, -3, 3, 6)):
    """Construit 5 fractions irréductibles distinctes, triées par ordre croissant."""
    nums = [fav]
    for off in offsets:
        cand = fav + off
        if 1 <= cand < den and cand not in nums:
            nums.append(cand)
    step = 1
    while len(nums) < 5:
        for cand in (fav + step, fav - step):
            if 1 <= cand < den and cand not in nums:
                nums.append(cand)
                if len(nums) == 5:
                    break
        step += 1
    nums = sorted(nums[:5])
    choices = []
    for n in nums:
        g = math.gcd(n, den)
        choices.append(f"{n // g}/{den // g}")
    return choices, nums.index(fav)


def assign_quantile_difficulties(items: list[dict], score_key: str = "_score") -> None:
    if not items:
        return
    ordered = sorted(items, key=lambda x: x[score_key])
    n = len(ordered)
    for idx, item in enumerate(ordered):
        item["difficulty"] = min(5, max(1, int((idx / n) * 5) + 1))
        item.pop(score_key, None)


# =============================================================================
# 1. GÉNÉRATEUR QUANT GMAT FOCUS (18 ARCHÉTYPES OFFICIELS, NIVEAUX 1 À 5)
# =============================================================================
def gen_quant_item(arch: int, rng: random.Random) -> dict | None:
    # --- NIVEAU 1 ---
    if arch == 0:
        fixed = rng.choice([240, 300, 360, 420, 480, 600])
        unit_cost = rng.choice([12, 15, 18, 20, 25])
        price = unit_cost + rng.choice([8, 10, 12, 15, 20])
        qty = rng.choice([40, 50, 60, 80, 100])
        profit = (price - unit_cost) * qty - fixed
        if profit <= 0:
            return None
        distractors = [price * qty - fixed, (price - unit_cost) * qty, profit - fixed // 2, profit + fixed]
        choices, cidx = make_sorted_choices(profit, distractors, lambda v: f"${v:,}")
        return {
            "topic": "Quant — Algebra & Profit", "difficulty": 1,
            "prompt": f"A small manufacturer has fixed weekly operating costs of ${fixed:,} and variable costs of ${unit_cost} per unit produced. If each unit is sold for ${price}, what is the manufacturer's weekly profit when {qty} units are produced and sold?",
            "choices": choices, "correct": cidx,
            "explanation": f"Contribution margin per unit = ${price} − ${unit_cost} = ${price - unit_cost}. Weekly profit = {qty} × ${price - unit_cost} − ${fixed:,} = ${profit:,}.",
        }

    if arch == 1:
        base = rng.choice([80, 120, 150, 200, 250, 400])
        pct = rng.choice([15, 20, 25, 30, 40])
        if (base * (100 + pct)) % 100 != 0:
            return None
        new_val = base * (100 + pct) // 100
        disc = rng.choice([5, 10, 20])
        final_val = new_val * (100 - disc) / 100
        if abs(final_val - round(final_val)) > 1e-9:
            return None
        final_val = int(round(final_val))
        distractors = [int(round(base * (1 + (pct - disc) / 100))), new_val, final_val - 10, final_val + 10]
        choices, cidx = make_sorted_choices(final_val, distractors, lambda v: f"${v:,}")
        return {
            "topic": "Quant — Percentages", "difficulty": 1,
            "prompt": f"The price of a software license was initially ${base}. After a {pct}% price increase, the company offered a {disc}% loyalty discount on the increased price. What was the final discounted price?",
            "choices": choices, "correct": cidx,
            "explanation": f"After the {pct}% increase: ${base} × {1 + pct/100:.2f} = ${new_val}. After the {disc}% discount: ${new_val} × {1 - disc/100:.2f} = ${final_val}.",
        }

    if arch == 2:
        r1, r2, r3 = rng.choice([(2, 3, 5), (1, 3, 4), (2, 5, 7), (3, 4, 5), (1, 2, 5)])
        k = rng.choice([15, 20, 25, 30, 40, 50])
        total = (r1 + r2 + r3) * k
        ans = (r3 - r1) * k
        distractors = [r1 * k, r2 * k, r3 * k, (r3 - r2) * k, (r2 + r3) * k]
        choices, cidx = make_sorted_choices(ans, distractors, lambda v: f"${v:,}", fallback_step=k)
        return {
            "topic": "Quant — Ratios", "difficulty": 1,
            "prompt": f"A bonus pool of ${total:,} is divided among three departments—Operations, Marketing, and Engineering—in the ratio {r1} : {r2} : {r3}, respectively. How much more does Engineering receive than Operations?",
            "choices": choices, "correct": cidx,
            "explanation": f"Total parts = {r1} + {r2} + {r3} = {r1+r2+r3}, so 1 part = ${total:,} / {r1+r2+r3} = ${k:,}. Engineering − Operations = ({r3} − {r1}) × ${k:,} = ${ans:,}.",
        }

    # --- NIVEAU 2 ---
    if arch == 3:
        cost = rng.choice([60, 80, 120, 150, 200, 240])
        markup = rng.choice([25, 40, 50, 60, 80])
        disc = rng.choice([10, 20, 25])
        mult = (1 + markup / 100) * (1 - disc / 100)
        profit_pct = round((mult - 1) * 100)
        if abs((mult - 1) * 100 - profit_pct) > 1e-9 or profit_pct <= 0:
            return None
        distractors = [markup - disc, profit_pct - 5, profit_pct + 5, profit_pct + 10]
        choices, cidx = make_sorted_choices(profit_pct, distractors, lambda v: f"{v}%", fallback_step=5)
        return {
            "topic": "Quant — Percentages", "difficulty": 2,
            "prompt": f"A merchant buys a coat for ${cost} and marks it up by {markup}% to set the retail price. During a clearance sale, the merchant offers a {disc}% discount off the retail price. What is the merchant's percent profit on the purchase cost?",
            "choices": choices, "correct": cidx,
            "explanation": f"Final multiplier = (1 + {markup/100:.2f})(1 − {disc/100:.2f}) = {mult:.2f}, corresponding to a {profit_pct}% profit on cost.",
        }

    if arch == 4:
        v1 = rng.choice([45, 50, 55, 60, 65])
        diff_v = rng.choice([10, 15, 20, 25])
        v2 = v1 + diff_v
        head_start_hr = rng.choice([1, 2])
        if (v1 * head_start_hr) % diff_v != 0:
            return None
        catch_hr = (v1 * head_start_hr) // diff_v
        if catch_hr < 2 or catch_hr > 12:
            return None
        distractors = [catch_hr - 1, catch_hr + head_start_hr, catch_hr + 1, catch_hr + 2]
        choices, cidx = make_sorted_choices(catch_hr, distractors, lambda v: f"{v} hours", fallback_step=1)
        return {
            "topic": "Quant — Rates & Distance", "difficulty": 2,
            "prompt": f"Train A departs Station X traveling east at a constant speed of {v1} km/h. Exactly {head_start_hr} hour(s) later, Train B departs Station X along a parallel track traveling east at a constant speed of {v2} km/h. How many hours after Train B departs will Train B overtake Train A?",
            "choices": choices, "correct": cidx,
            "explanation": f"When Train B leaves, Train A has a {v1 * head_start_hr} km head start. Train B closes the gap at {v2} − {v1} = {diff_v} km/h, taking {v1 * head_start_hr} / {diff_v} = {catch_hr} hours.",
        }

    if arch == 5:
        rA = rng.choice([30, 40, 45, 50, 60])
        rB = rng.choice([40, 50, 60, 75, 80])
        if rA == rB:
            return None
        t_alone = rng.choice([2, 3])
        t_together = rng.choice([2, 3, 4])
        total_units = rA * t_alone + (rA + rB) * t_together
        ans = t_alone + t_together
        distractors = [t_together, ans - 1, ans + 1, ans + 2]
        choices, cidx = make_sorted_choices(ans, distractors, lambda v: f"{v} hours", fallback_step=1)
        return {
            "topic": "Quant — Work & Rates", "difficulty": 2,
            "prompt": f"Machine A produces widgets at a constant rate of {rA} per hour, and Machine B produces widgets at a constant rate of {rB} per hour. If Machine A runs alone for {t_alone} hours and Machine B then joins it until {total_units} widgets have been produced in total, for how many total hours does Machine A operate?",
            "choices": choices, "correct": cidx,
            "explanation": f"Machine A produces {rA*t_alone} widgets alone, leaving {(rA+rB)*t_together}. Together at {rA+rB}/hr they need {t_together} hours. Total time for A = {t_alone} + {t_together} = {ans} hours.",
        }

    if arch == 6:
        a, b = rng.choice([(12, 18), (15, 20), (14, 21), (16, 24), (18, 24), (20, 30), (12, 15)])
        lcm = math.lcm(a, b)
        cycles = rng.choice([2, 3, 4])
        ans = lcm * cycles
        distractors = [lcm, a * b, lcm * (cycles - 1), lcm * (cycles + 1)]
        choices, cidx = make_sorted_choices(ans, distractors, lambda v: f"{v} minutes", fallback_step=lcm // 2)
        return {
            "topic": "Quant — Number Properties", "difficulty": 2,
            "prompt": f"Two automated quality-control sensors run on repeating cycles: Sensor X triggers every {a} minutes and Sensor Y triggers every {b} minutes. If both sensors trigger simultaneously at 8:00 AM, after how many minutes will they trigger simultaneously for the {cycles}th time after 8:00 AM?",
            "choices": choices, "correct": cidx,
            "explanation": f"LCM({a}, {b}) = {lcm} minutes. The {cycles}th simultaneous trigger after 8:00 AM occurs at {cycles} × {lcm} = {ans} minutes.",
        }

    # --- NIVEAU 3 ---
    if arch == 7:
        n1 = rng.choice([8, 10, 12, 15])
        n2 = rng.choice([4, 6, 8, 10])
        avg1 = rng.choice([60, 65, 70, 75])
        avg2 = avg1 + rng.choice([15, 20, 25, 30])
        total_sum = n1 * avg1 + n2 * avg2
        if total_sum % (n1 + n2) != 0:
            return None
        avg_all = total_sum // (n1 + n2)
        distractors = [avg2 - 6, avg2 - 3, avg2 + 3, avg2 + 6]
        choices, cidx = make_sorted_choices(avg2, distractors, lambda v: f"${v:,},000", fallback_step=3)
        return {
            "topic": "Quant — Weighted Averages", "difficulty": 3,
            "prompt": f"A consulting firm employs {n1} analysts and {n2} associates. If the arithmetic mean annual salary of the analysts is ${avg1:,},000 and the arithmetic mean annual salary of all {n1 + n2} employees is ${avg_all:,},000, what is the arithmetic mean annual salary of the associates?",
            "choices": choices, "correct": cidx,
            "explanation": f"Total payroll = {n1+n2} × ${avg_all}k = ${total_sum:,}k. Analysts = {n1} × ${avg1}k = ${n1*avg1:,}k. Associates average = (${total_sum - n1*avg1:,}k) / {n2} = ${avg2:,},000.",
        }

    if arch == 8:
        total = rng.choice([80, 100, 120, 150, 200])
        a = int(total * rng.choice([0.55, 0.60, 0.65]))
        b = int(total * rng.choice([0.45, 0.50, 0.55]))
        neither = int(total * rng.choice([0.10, 0.15, 0.20]))
        both = a + b + neither - total
        if both <= 0 or both >= min(a, b):
            return None
        only_a = a - both
        distractors = [both, b - both, only_a + 5, only_a - 5]
        choices, cidx = make_sorted_choices(only_a, distractors, fallback_step=5)
        return {
            "topic": "Quant — Overlapping Sets", "difficulty": 3,
            "prompt": f"In a survey of {total} MBA applicants, {a} applied to European programs, {b} applied to North American programs, and {neither} applied to neither region. How many applicants applied to European programs but NOT to North American programs?",
            "choices": choices, "correct": cidx,
            "explanation": f"Total = Euro + NA − Both + Neither ⇒ {total} = {a} + {b} − Both + {neither} ⇒ Both = {both}. European only = {a} − {both} = {only_a}.",
        }

    if arch == 9:
        r1, r2 = rng.choice([(2, 3), (3, 4), (3, 5), (4, 5)])
        k = rng.choice([4, 5, 6, 8, 9])
        a, b = r1 * k, r2 * k
        add = rng.choice([6, 8, 10, 12, 15])
        new_a = a + add
        g = math.gcd(new_a, b)
        nr1, nr2 = new_a // g, b // g
        if (nr1 == r1 and nr2 == r2) or nr1 > 12 or nr2 > 12:
            return None
        distractors = [a, a + b, b - 4, b + 6]
        choices, cidx = make_sorted_choices(b, distractors, fallback_step=4)
        return {
            "topic": "Quant — Ratios", "difficulty": 3,
            "prompt": f"In a distribution fleet, the ratio of electric vans to diesel vans is {r1} to {r2}. After {add} new electric vans are added (with no change to the diesel vans), the ratio becomes {nr1} to {nr2}. How many diesel vans are in the fleet?",
            "choices": choices, "correct": cidx,
            "explanation": f"Let electric = {r1}k and diesel = {r2}k. Then ({r1}k + {add})/({r2}k) = {nr1}/{nr2} ⇒ k = {k}, so diesel = {r2} × {k} = {b}.",
        }

    if arch == 10:
        v1, v2 = rng.choice([(30, 60), (40, 60), (40, 120), (45, 90), (50, 75), (60, 90), (60, 120)])
        if (2 * v1 * v2) % (v1 + v2) != 0:
            return None
        avg_v = (2 * v1 * v2) // (v1 + v2)
        arith_trap = (v1 + v2) // 2
        distractors = [arith_trap, avg_v - 4, avg_v + 4, v1 + 10]
        choices, cidx = make_sorted_choices(avg_v, distractors, lambda v: f"{v} km/h", fallback_step=4)
        return {
            "topic": "Quant — Rates & Distance", "difficulty": 3,
            "prompt": f"A courier drives from City A to City B at an average speed of {v1} km/h and returns along the exact same route from City B to City A at an average speed of {v2} km/h. What is the courier's average speed for the entire round trip?",
            "choices": choices, "correct": cidx,
            "explanation": f"For equal distances out and back, average speed = 2·v₁·v₂ / (v₁ + v₂) = 2({v1})({v2}) / ({v1 + v2}) = {avg_v} km/h (not the simple average {arith_trap} km/h).",
        }

    # --- NIVEAU 4 ---
    if arch == 11:
        mod = rng.choice([7, 8, 9, 11, 12, 13])
        r = rng.randint(2, mod - 2)
        a = rng.randint(2, 5)
        ans = (r * r + a * r) % mod
        if ans == 0:
            return None
        distractors = [(r + a) % mod or mod - 1, (r * r) % mod or 1, (ans + 1) % mod or 2, (ans + 2) % mod or 3]
        choices, cidx = make_sorted_choices(ans, distractors, fallback_step=1)
        return {
            "topic": "Quant — Number Properties", "difficulty": 4,
            "prompt": f"If n is a positive integer and the remainder when n is divided by {mod} is {r}, what is the remainder when n² + {a}n is divided by {mod}?",
            "choices": choices, "correct": cidx,
            "explanation": f"Since n ≡ {r} (mod {mod}), n² + {a}n ≡ {r}² + {a}({r}) = {r*r + a*r} ≡ {ans} (mod {mod}).",
        }

    if arch == 12:
        c1 = rng.choice([10, 15, 20])
        c2 = rng.choice([40, 50, 60])
        v1 = rng.choice([10, 15, 20, 30])
        v2 = rng.choice([10, 15, 20, 30])
        if (c1 * v1 + c2 * v2) % (v1 + v2) != 0:
            return None
        target = (c1 * v1 + c2 * v2) // (v1 + v2)
        distractors = [v2 - 5, v2 + 5, v2 + 10, (v1 + v2) // 2]
        choices, cidx = make_sorted_choices(v2, distractors, lambda v: f"{v} liters", fallback_step=5)
        return {
            "topic": "Quant — Mixtures", "difficulty": 4,
            "prompt": f"How many liters of a {c2}% saline solution must be mixed with {v1} liters of a {c1}% saline solution to produce a resulting mixture that is {target}% saline?",
            "choices": choices, "correct": cidx,
            "explanation": f"Concentration equation: {c1}({v1}) + {c2}x = {target}({v1} + x) ⇒ {c2 - target}x = {(target - c1)*v1} ⇒ x = {v2} liters.",
        }

    if arch == 13:
        nA = rng.choice([4, 5, 6])
        nB = rng.choice([3, 4, 5])
        total_ways = math.comb(nA + nB, 3)
        fav = math.comb(nA, 2) * math.comb(nB, 1)
        choices, cidx = make_sorted_fraction_choices(fav, total_ways)
        g = math.gcd(fav, total_ways)
        return {
            "topic": "Quant — Probability & Combinatorics", "difficulty": 4,
            "prompt": f"A committee of 3 people is selected at random from a group of {nA} engineers and {nB} designers. What is the probability that the committee consists of exactly 2 engineers and 1 designer?",
            "choices": choices, "correct": cidx,
            "explanation": f"C({nA},2)·C({nB},1) / C({nA+nB},3) = {math.comb(nA,2)}×{nB} / {total_ways} = {fav}/{total_ways} = {fav//g}/{total_ways//g}.",
        }

    if arch == 14:
        n = rng.choice([5, 6, 7, 8, 9])
        old_mean = rng.choice([68, 72, 74, 76, 78, 80])
        inc = rng.choice([2, 3, 4])
        new_val = old_mean + (n + 1) * inc
        distractors = [old_mean + inc, old_mean + n * inc, new_val - 2 * inc, new_val + inc, new_val + 2 * inc]
        choices, cidx = make_sorted_choices(new_val, distractors, fallback_step=inc)
        return {
            "topic": "Quant — Statistics", "difficulty": 4,
            "prompt": f"The arithmetic mean of {n} exam scores is {old_mean}. What score must a student earn on the next exam to raise the overall arithmetic mean across all {n + 1} exams by exactly {inc} points?",
            "choices": choices, "correct": cidx,
            "explanation": f"New mean = {old_mean + inc}. New sum = {n + 1} × {old_mean + inc} = {(n+1)*(old_mean+inc)}. Old sum = {n} × {old_mean} = {n*old_mean}. Required score = {new_val}.",
        }

    # --- NIVEAU 5 ---
    if arch == 15:
        base = rng.choice([2, 3, 5])
        p = rng.randint(12, 22)
        diff_p = rng.choice([2, 3, 4])
        factor = base ** diff_p - 1
        tmp, lpf, d = factor, base, 2
        while d * d <= tmp:
            while tmp % d == 0:
                lpf = max(lpf, d)
                tmp //= d
            d += 1
        if tmp > 1:
            lpf = max(lpf, tmp)
        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
        if lpf not in primes:
            return None
        idx_p = primes.index(lpf)
        start = max(0, min(len(primes) - 5, idx_p - rng.choice([1, 2, 3])))
        cand_primes = primes[start: start + 5]
        if lpf not in cand_primes:
            return None
        return {
            "topic": "Quant — Exponents & Primes", "difficulty": 5,
            "prompt": f"What is the greatest prime factor of {base}^{p} − {base}^{p - diff_p}?",
            "choices": [str(x) for x in cand_primes], "correct": cand_primes.index(lpf),
            "explanation": f"Factor out {base}^{p - diff_p}: {base}^{p - diff_p}({base}^{diff_p} − 1) = {base}^{p - diff_p} × {factor}. The greatest prime factor is {lpf}.",
        }

    if arch == 16:
        good = rng.choice([5, 6, 7, 8])
        bad = rng.choice([3, 4, 5])
        tot = good + bad
        total_pairs = math.comb(tot, 2)
        none_bad = math.comb(good, 2)
        at_least_one_bad = total_pairs - none_bad
        choices, cidx = make_sorted_fraction_choices(at_least_one_bad, total_pairs, offsets=(-5, -2, 2, 5))
        g = math.gcd(at_least_one_bad, total_pairs)
        return {
            "topic": "Quant — Probability", "difficulty": 5,
            "prompt": f"A shipment contains {tot} microchips, of which {bad} are defective and {good} are non-defective. If 2 microchips are selected at random without replacement, what is the probability that at least 1 of the selected microchips is defective?",
            "choices": choices, "correct": cidx,
            "explanation": f"Use the complement: P(0 defective) = C({good},2)/C({tot},2) = {none_bad}/{total_pairs}. Thus P(at least 1 defective) = 1 − {none_bad}/{total_pairs} = {at_least_one_bad}/{total_pairs} = {at_least_one_bad//g}/{total_pairs//g}.",
        }

    # arch == 17: Quadratic Inequalities — Integer count (Diff 5)
    a = rng.choice([2, 3, 4, 5])
    b = rng.choice([4, 5, 6, 7, 8])
    ans = a + b - 1
    distractors = [ans - 2, ans - 1, ans + 1, ans + 2]
    choices, cidx = make_sorted_choices(ans, distractors, fallback_step=1)
    if b > a:
        expr = f"x² + {b - a}x − {a * b} < 0"
    elif a > b:
        expr = f"x² − {a - b}x − {a * b} < 0"
    else:
        expr = f"x² − {a * b} < 0"
    return {
        "topic": "Quant — Inequalities", "difficulty": 5,
        "prompt": f"How many integers x satisfy the inequality {expr}?",
        "choices": choices, "correct": cidx,
        "explanation": f"Factor: (x − {a})(x + {b}) < 0, which holds strictly for −{b} < x < {a}. The integer solutions run from −{b - 1} to {a - 1}, giving ({a - 1}) − (−{b - 1}) + 1 = {ans} integers.",
    }


def build_balanced_quant(total_count: int, rng: random.Random) -> list[dict]:
    tier_archs = {1: [0, 1, 2], 2: [3, 4, 5, 6], 3: [7, 8, 9, 10], 4: [11, 12, 13, 14], 5: [15, 16, 17]}
    per_tier = total_count // 5
    remainder = total_count % 5
    items = []
    seen_prompts = set()

    for tier in range(1, 6):
        target = per_tier + (1 if tier <= remainder else 0)
        tier_items = []
        attempts = 0
        archs = tier_archs[tier]
        while len(tier_items) < target and attempts < target * 40:
            attempts += 1
            arch = archs[attempts % len(archs)]
            q = gen_quant_item(arch, rng)
            if not q or q["prompt"] in seen_prompts:
                continue
            seen_prompts.add(q["prompt"])
            q["id"] = f"Q_GMAT_T{tier}_{len(tier_items) + 1}"
            q["section"] = "Q"
            q["type"] = "ps"
            tier_items.append(q)
        items.extend(tier_items)

    rng.shuffle(items)
    dist = {d: sum(1 for x in items if x["difficulty"] == d) for d in range(1, 6)}
    print(f"  -> {len(items)} questions Quant 100 % vérifiées (niveaux 1–5 : {dist}).")
    return items


# =============================================================================
# 2. VERBAL : 6 PASSAGES RC (18 QUESTIONS) + RECLOR (CRITICAL REASONING)
# =============================================================================
HARD_VERBAL_RE = re.compile(
    r"\b(assumption|flaw|evaluate|paradox|discrepancy|parallel|principle|vulnerable|boldface)\b",
    re.IGNORECASE,
)

RC_PASSAGES = [
    (
        "RC1",
        "For decades, economists assumed that the introduction of dynamic pricing algorithms in retail markets would "
        "inevitably intensify price competition by enabling firms to match rivals' discounts instantaneously. "
        "Empirical studies of European online marketplaces between 2018 and 2024, however, reveal a counterintuitive pattern: "
        "in categories where a majority of sellers adopted autonomous reinforcement-learning pricing software, average retail "
        "margins actually widened by 4 to 7 percentage points compared with categories priced manually.\n\n"
        "Researchers attribute this outcome to tacit algorithmic coordination. Unlike human managers, who may cut prices "
        "aggressively to capture short-term market share, well-trained algorithms rapidly learn that undercutting triggers "
        "immediate retaliation from competing bots, eroding profits for all participants. Consequently, the software converges "
        "on supra-competitive prices without any explicit communication or unlawful agreement among competing firms. "
        "Antitrust regulators now face a doctrinal dilemma: existing competition statutes require evidence of concerted intent, "
        "which is absent when independent algorithms independently discover the profitability of restraint.",
        [
            ("RC — Main Idea", 3, "The primary purpose of the passage is to", [
                "argue that antitrust authorities should ban reinforcement-learning software in retail markets.",
                "explain why autonomous pricing algorithms can produce higher rather than lower retail prices and note the resulting regulatory challenge.",
                "compare the profitability of European online marketplaces with that of traditional brick-and-mortar retailers.",
                "demonstrate that human managers are more effective than algorithms at maximizing short-term market share.",
                "trace the historical evolution of competition statutes in Europe."
            ], 1, "Paragraph 1 presents the empirical finding of higher margins; Paragraph 2 explains tacit algorithmic coordination and the resulting antitrust dilemma."),
            ("RC — Inference", 4, "It can be inferred from the passage that existing antitrust laws are poorly equipped to address algorithmic pricing because", [
                "online retailers are legally exempt from European competition statutes.",
                "algorithms frequently erase their own transaction logs before regulators can inspect them.",
                "elevated prices can emerge without deliberate collusion or communication between competing companies.",
                "retail margin increases of less than 10 percentage points do not qualify as anticompetitive.",
                "human managers are legally responsible only for prices set manually."
            ], 2, "Statutes require evidence of concerted intent, which is absent when independent algorithms converge on restraint without communication."),
            ("RC — Function", 3, "The author mentions 'human managers' in the second paragraph primarily in order to", [
                "criticize retail executives for failing to adopt modern pricing software.",
                "provide a contrast that illustrates why algorithms are less likely to initiate price wars.",
                "suggest that human oversight is required to prevent illegal agreements among firms.",
                "explain why manually priced categories experienced declining market share.",
                "argue that short-term market share is more valuable than long-term profit margins."
            ], 1, "Human managers serve as a contrast ('Unlike human managers...') highlighting algorithms' learned aversion to price wars."),
        ],
    ),
    (
        "RC2",
        "Deep-sea hydrothermal vents, discovered along mid-ocean ridges in 1977, overturned the long-standing biological "
        "axiom that all complex ecosystems ultimately depend on sunlight and photosynthesis. Around these fissures, "
        "chemosynthetic bacteria oxidize hydrogen sulfide dissolved in superheated mineral plumes to synthesize organic "
        "compounds, forming the base of a food web that sustains giant tube worms, blind shrimp, and vent crabs.\n\n"
        "Yet recent isotopic analyses complicate the view that vent communities are wholly isolated from the sunlit ocean "
        "above. While carbon fixation at vents is overwhelmingly chemosynthetic, dissolved oxygen required by vent animals "
        "to metabolize those compounds is still supplied by deep ocean currents originating at the surface—oxygen produced "
        "by photosynthetic phytoplankton. Moreover, larval dispersal studies show that vent species rely on background "
        "deep-sea currents to colonize newly formed vents hundreds of kilometers away when older vents extinguish. "
        "Hydrothermal ecosystems are therefore better understood not as hermetically sealed biospheres, but as hybrid "
        "systems powered locally by geothermal chemistry yet tethered to planetary ocean circulation.",
        [
            ("RC — Main Idea", 3, "Which of the following best summarizes the central idea of the passage?", [
                "Hydrothermal vent ecosystems are completely independent of biological processes occurring at the ocean surface.",
                "Chemosynthetic bacteria produce more organic carbon globally than surface phytoplankton do.",
                "Although hydrothermal vent communities generate energy without sunlight, they remain indirectly dependent on surface-driven ocean processes.",
                "Giant tube worms and vent crabs are threatened by the rapid extinction of mid-ocean hydrothermal vents.",
                "Isotopic analyses have disproved the theory that vent bacteria oxidize hydrogen sulfide."
            ], 2, "Paragraph 1 establishes chemosynthesis; Paragraph 2 demonstrates indirect dependence on surface-produced oxygen and ocean currents."),
            ("RC — Detail", 2, "According to the passage, how do vent animals remain linked to surface photosynthesis?", [
                "They migrate periodically to shallow waters to feed on phytoplankton.",
                "They rely on dissolved oxygen produced by phytoplankton and transported downward by currents.",
                "Their larvae require sunlight to trigger metamorphosis before colonizing new vents.",
                "They consume organic carbon that sinks directly from surface kelp forests.",
                "Hydrogen sulfide plumes cannot form without solar warming of surface waters."
            ], 1, "Dissolved oxygen needed by vent animals originates from surface phytoplankton and arrives via deep ocean currents."),
            ("RC — Inference", 4, "If planetary ocean circulation were to halt permanently, which of the following would most likely occur according to the passage?", [
                "Chemosynthetic bacteria would immediately switch to photosynthesis.",
                "Vent animals would face both oxygen deprivation and greater difficulty colonizing new vents.",
                "Mid-ocean ridges would stop emitting hydrogen sulfide plumes.",
                "Surface phytoplankton populations would expand into the deep sea.",
                "Existing hydrothermal vents would remain active indefinitely."
            ], 1, "Deep ocean currents supply both dissolved oxygen and larval transport to newly formed vents."),
        ],
    ),
    (
        "RC3",
        "Historians of technology have frequently portrayed the standardization of railway track gauges in the nineteenth "
        "century as an inevitable triumph of engineering efficiency. According to this conventional narrative, narrow and "
        "broad regional gauges persisted only because early builders lacked foresight, and unification occurred once "
        "industrialists recognized the prohibitive cost of transshipping freight between incompatible lines.\n\n"
        "Recent archival work on municipal chambers of commerce in the American Midwest and southern Germany challenges "
        "this purely technical account. In several cities located at gauge breaks—points where freight had to be unloaded "
        "from one train and reloaded onto another—local merchants, warehouse owners, and drayage guilds actively lobbied "
        "against standardization for decades. To them, the friction of transshipment was not an inefficiency to be eliminated "
        "but an economic moat that guaranteed local employment and commercial rents. Standardization succeeded only when "
        "long-distance trunk lines consolidated enough political leverage to override these entrenched municipal coalitions.",
        [
            ("RC — Main Idea", 4, "The passage is primarily concerned with", [
                "proving that narrow-gauge railways were technically superior to broad-gauge railways.",
                "revising a conventional explanation for the delay in railway gauge standardization by highlighting local economic interests.",
                "comparing the political structures of the American Midwest and southern Germany in the nineteenth century.",
                "quantifying the financial losses caused by freight transshipment before 1880.",
                "arguing that municipal chambers of commerce hindered all forms of industrial progress."
            ], 1, "The passage revises the purely technical narrative by showing how local coalitions profited from gauge breaks."),
            ("RC — Detail", 2, "According to the passage, why did certain local groups oppose standardizing railway gauges?", [
                "They feared that standardized tracks would be unable to support heavy freight locomotives.",
                "They profited from the storage, handling, and transfer services required at points where gauges changed.",
                "They believed that long-distance trunk lines would refuse to serve rural agricultural regions.",
                "They lacked the engineering expertise needed to convert existing tracks.",
                "They wanted to preserve regional cultural identities associated with local railway companies."
            ], 1, "Merchants, warehouse owners, and drayage guilds relied on transshipment friction for local employment and commercial rents."),
            ("RC — Application", 5, "Which of the following situations is most analogous to the opposition described in the second paragraph?", [
                "Consumers refusing to buy a new smartphone because its battery life is shorter than that of older models.",
                "Regional customs brokers lobbying against a bilateral trade treaty that would automate border clearances and eliminate manual paperwork.",
                "Scientists debating which measurement scale is most accurate for recording atmospheric pressure.",
                "Airlines adopting a shared boarding-pass barcode to reduce passenger wait times.",
                "A city council building a new bridge to relieve traffic congestion between two suburbs."
            ], 1, "Customs brokers profiting from border friction mirror warehouse owners and drayage guilds profiting from gauge breaks."),
        ],
    ),
    (
        "RC4",
        "In corporate finance, stock buybacks have long been defended as a tax-efficient alternative to cash dividends for "
        "returning surplus capital to shareholders when a firm lacks high-return internal investment opportunities. "
        "Critics, however, contend that repurchases systematically starve research and development (R&D) budgets in order "
        "to inflate short-term earnings per share (EPS) and boost executive compensation tied to EPS targets.\n\n"
        "A longitudinal analysis of 1,400 publicly traded industrial firms across North America and Europe suggests that both "
        "camps oversimplify corporate behavior. Among firms with abundant cash reserves and slow core-market growth, buybacks "
        "showed no statistically significant correlation with subsequent reductions in R&D intensity; in fact, capital returned "
        "to institutional investors was largely reallocated to younger, faster-growing firms within the same sectors. "
        "Conversely, among highly leveraged firms that borrowed specifically to finance repurchases just prior to executive "
        "bonus measurement dates, R&D expenditure fell by an average of 9% over the following two years. The economic impact "
        "of a buyback therefore depends less on the mechanism itself than on its financing source and governance context.",
        [
            ("RC — Main Idea", 3, "Which of the following best describes the author's conclusion regarding stock buybacks?", [
                "Stock buybacks should be prohibited for all publicly traded industrial firms.",
                "Stock buybacks consistently increase R&D spending across both cash-rich and leveraged companies.",
                "Whether stock buybacks harm R&D investment depends primarily on how they are financed and governed.",
                "Cash dividends are always superior to stock buybacks from an institutional investor's perspective.",
                "Executive compensation should never be linked to earnings per share."
            ], 2, "The final sentence summarizes the study: impact depends less on buybacks themselves than on financing source and governance context."),
            ("RC — Detail", 2, "According to the study cited in the passage, what typically happened to capital returned via buybacks by cash-rich, slow-growth firms?", [
                "It was held indefinitely in money-market accounts by retail shareholders.",
                "It triggered a 9% decline in those firms' R&D expenditure over two years.",
                "It was largely reinvested by institutional investors into younger, faster-growing firms in the same sectors.",
                "It was used to pay down corporate debt before executive bonus measurement dates.",
                "It was taxed at a significantly higher rate than equivalent cash dividends."
            ], 2, "Paragraph 2 states that capital returned to institutional investors was largely reallocated to younger, faster-growing firms within the same sectors."),
            ("RC — Inference", 4, "Based on the passage, a regulator seeking to prevent buybacks from crowding out R&D would have the strongest empirical basis for scrutinizing", [
                "cash-rich companies operating in mature, slow-growing industries.",
                "debt-financed buybacks executed shortly before EPS-linked executive bonus deadlines.",
                "institutional investors who allocate capital across multiple industrial sectors.",
                "young, high-growth firms that pay cash dividends instead of repurchasing shares.",
                "European firms that maintain higher cash reserves than North American competitors."
            ], 1, "Only leveraged firms borrowing to fund repurchases right before executive bonus measurement dates showed the 9% drop in R&D."),
        ],
    ),
    (
        "RC5",
        "Urban planners increasingly promote '15-minute cities'—neighborhoods designed so that residents can reach workplaces, "
        "groceries, healthcare, and parks within a 15-minute walk or bicycle ride—as a dual remedy for carbon emissions and "
        "social isolation. Early evaluations of pilot districts in Paris and Melbourne documented meaningful declines in "
        "short-distance automobile trips and higher foot traffic for independent neighborhood merchants.\n\n"
        "Urban economists warn, however, that localized accessibility gains can inadvertently worsen metropolitan-scale "
        "inequality if housing supply remains rigid. When historic central districts receive concentrated investments in "
        "pedestrian plazas, bike infrastructure, and local amenities without commensurate zoning reform to allow higher-density "
        "housing, residential rents rise sharply. Lower-income households are then displaced to car-dependent outer suburbs, "
        "lengthening their commutes and partially offsetting the citywide emissions reductions achieved in the core. "
        "Without pairing amenity investments with expanded housing supply and metropolitan transit links, neighborhood-level "
        "walkability risks becoming an exclusive privilege rather than a citywide climate solution.",
        [
            ("RC — Main Idea", 2, "The passage primarily serves to", [
                "dismiss the 15-minute city concept as ineffective at reducing automobile trips.",
                "highlight a potential unintended consequence of 15-minute city initiatives and identify conditions needed to avoid it.",
                "compare pedestrian infrastructure budgets in Paris and Melbourne.",
                "argue that outer suburbs produce lower per-capita carbon emissions than central districts.",
                "explain why independent neighborhood merchants oppose zoning reform."
            ], 1, "Paragraph 1 notes pilot successes; Paragraph 2 explains rent-driven displacement under rigid housing supply and the need for zoning reform and transit."),
            ("RC — Inference", 4, "According to the urban economists cited in the passage, why might a 15-minute city pilot fail to achieve its expected citywide emissions reduction?", [
                "Independent merchants require more frequent freight deliveries than suburban supermarkets.",
                "Rising rents in upgraded central neighborhoods can push lower-income residents into car-dependent suburbs with longer commutes.",
                "Bicycling infrastructure increases traffic congestion on arterial roads.",
                "Residents of walkable neighborhoods take more long-distance flights for leisure.",
                "Historic districts cannot legally install pedestrian plazas."
            ], 1, "Displacement of lower-income households to car-dependent suburbs lengthens their commutes and offsets core emissions reductions."),
            ("RC — Strengthen", 5, "Which of the following policy measures would most directly address the urban economists' primary concern?", [
                "Replacing independent neighborhood shops with larger regional shopping malls.",
                "Allowing mid-rise residential construction and subsidized affordable housing in newly upgraded walkable districts.",
                "Banning private automobiles from outer suburbs during weekend hours.",
                "Reducing public transit frequency between outer suburbs and the city center.",
                "Restricting pedestrian plazas exclusively to commercial office zones."
            ], 1, "Expanding housing supply and affordability in upgraded districts directly counters rent spikes and displacement."),
        ],
    ),
    (
        "RC6",
        "For much of the twentieth century, paleoclimatologists relied on ice cores drilled from Greenland and Antarctica to "
        "reconstruct atmospheric carbon dioxide levels over the past 800,000 years. Because air bubbles trapped in glacial ice "
        "provide direct physical samples of ancient atmospheres, ice cores remain the gold standard for late-Pleistocene climate "
        "records. Yet ice sheets continuously flow under their own weight, and basal geothermal heat melts the oldest ice layers, "
        "creating a practical ceiling of roughly 1.5 million years for continuous ice-core archives.\n\n"
        "To peer deeper into Earth's climatic past—such as the mid-Pliocene warm period 3 million years ago, when atmospheric "
        "CO₂ concentrations resembled modern levels—researchers turn to boron isotopes preserved in the calcium carbonate shells "
        "of fossilized marine foraminifera. Because the ratio of boron-11 to boron-10 incorporated into these shells varies "
        "predictably with seawater pH, and seawater pH is tightly coupled to atmospheric CO₂, boron records extend climate "
        "reconstructions back tens of millions of years. Although boron proxies carry wider analytical uncertainty than trapped "
        "air bubbles and require careful calibration for ancient ocean alkalinity, cross-checking them against overlapping "
        "ice-core intervals has validated their reliability for capturing major long-term trends.",
        [
            ("RC — Main Idea", 3, "The primary purpose of the passage is to", [
                "argue that boron isotope proxies should replace ice cores for studying the past 800,000 years.",
                "explain the temporal limit of ice-core climate records and describe how marine boron proxies extend atmospheric CO₂ reconstructions further back in time.",
                "prove that mid-Pliocene global temperatures were higher than previously estimated.",
                "detail the chemical structure of calcium carbonate shells in modern marine organisms.",
                "criticize paleoclimatologists for ignoring basal geothermal heat in Antarctica."
            ], 1, "Paragraph 1 explains why ice cores top out around 1.5M years; Paragraph 2 explains how foraminifera boron isotopes extend the record further back."),
            ("RC — Detail", 2, "According to the passage, what prevents ice cores from providing continuous atmospheric records beyond roughly 1.5 million years?", [
                "Air bubbles escape from ice crystals after 800,000 years.",
                "Glacial ice flow and geothermal melting at the base of ice sheets destroy the oldest layers.",
                "Atmospheric CO₂ concentrations were too low to measure prior to the Pleistocene.",
                "Drilling equipment cannot penetrate below the depth of late-Pleistocene snow.",
                "Greenland and Antarctica had no ice sheets during the past 1.5 million years."
            ], 1, "Paragraph 1 cites ice flow under its own weight and basal geothermal melting."),
            ("RC — Function", 4, "The author mentions 'overlapping ice-core intervals' in the final sentence primarily to", [
                "show that ice cores and boron isotopes yield contradictory estimates of ancient ocean alkalinity.",
                "explain how scientists verify the accuracy of boron isotope proxies despite their higher analytical uncertainty.",
                "argue that the mid-Pliocene warm period can be studied directly using Antarctic ice cores.",
                "demonstrate that seawater pH has remained constant over the past 3 million years.",
                "indicate that foraminifera shells are preserved inside glacial ice layers."
            ], 1, "Cross-checking boron proxies against overlapping ice-core intervals validates their reliability."),
        ],
    ),
]


def build_rc_items() -> list[dict]:
    items = []
    for pid, passage, qs in RC_PASSAGES:
        for idx, (topic, diff, prompt, choices, correct, expl) in enumerate(qs, 1):
            items.append({
                "id": f"V_{pid}_Q{idx}",
                "section": "V",
                "type": "rc",
                "passageId": pid,
                "topic": topic,
                "difficulty": diff,
                "passage": passage,
                "prompt": prompt,
                "choices": choices,
                "correct": correct,
                "explanation": expl,
            })
    return items


def load_verbal_reclor(limit: int, rng: random.Random) -> list[dict]:
    if load_dataset is None or limit <= 0:
        return []
    print("Téléchargement de tasksource/reclor (Critical Reasoning)...")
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
            if not (0 <= label < len(answers)) or len(answers) < 4:
                continue
            if len(passage) < 80 or len(prompt) < 25:
                continue
            key = (passage, prompt)
            if key in seen:
                continue
            seen.add(key)

            cleaned_ans = [str(a).strip() for a in answers]
            if any(not a for a in cleaned_ans):
                continue

            avg_opt_len = sum(len(a) for a in cleaned_ans) / len(cleaned_ans)
            score = len(passage) * 0.01 + avg_opt_len * 0.03 + len(HARD_VERBAL_RE.findall(prompt)) * 2.5
            items.append({
                "id": f"V_RECLOR_{len(items) + 1}",
                "section": "V",
                "type": "cr",
                "topic": "Verbal — Critical Reasoning",
                "passage": passage,
                "prompt": prompt,
                "choices": cleaned_ans,
                "correct": label,
                "explanation": "ReClor (issu d'examens GMAT/LSAT) ne fournit pas d'explication rédigée : identifie la conclusion, les prémisses et le lien logique manquant.",
                "_score": score,
            })

    rng.shuffle(items)
    selected = items[:limit]
    assign_quantile_difficulties(selected)
    print(f"  -> {len(selected)} questions Verbal CR (ReClor) sélectionnées.")
    return selected


# =============================================================================
# 3. DATA INSIGHTS (5 FORMATS OFFICIELS, CONTEXTES VARIÉS, 100 % EXACTS)
# =============================================================================
DS_CHOICES = [
    "Statement (1) ALONE is sufficient, but statement (2) alone is not sufficient.",
    "Statement (2) ALONE is sufficient, but statement (1) alone is not sufficient.",
    "BOTH statements TOGETHER are sufficient, but NEITHER statement alone is sufficient.",
    "EACH statement ALONE is sufficient.",
    "Statements (1) and (2) TOGETHER are NOT sufficient.",
]


def gen_ds(idx: int, rng: random.Random) -> dict:
    variant = idx % 14
    if variant == 0:
        k = rng.choice([15, 21, 35, 45, 55, 63, 77])
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 3,
            "prompt": "If x and y are integers, is x + y odd?",
            "statements": [f"(1) x² − y² = {k}", "(2) x is even"],
            "choices": DS_CHOICES, "correct": 0,
            "explanation": f"(1) (x − y)(x + y) = {k}. Since {k} is odd and x, y are integers, both factors must be odd, so x + y is odd (Sufficient). (2) Gives no info on y. Answer: A.",
        }
    if variant == 1:
        a, b = rng.choice([(2, 5), (3, 4), (3, 7), (4, 5), (5, 2)])
        s, d = rng.randint(12, 30), rng.randint(2, 10)
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 1,
            "prompt": f"What is the value of {a}x + {b}y?",
            "statements": [f"(1) x + y = {s}", f"(2) x − y = {d}"],
            "choices": DS_CHOICES, "correct": 2,
            "explanation": f"Neither equation alone fixes {a}x + {b}y (since {a} ≠ {b}). Together, the two independent linear equations uniquely determine x and y. Answer: C.",
        }
    if variant == 2:
        k = rng.choice([3, 4, 5, 6, 7])
        s, d = rng.randint(10, 25), rng.randint(2, 9)
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 2,
            "prompt": f"What is the value of {k}x + {k}y?",
            "statements": [f"(1) x + y = {s}", f"(2) x − y = {d}"],
            "choices": DS_CHOICES, "correct": 0,
            "explanation": f"(1) {k}x + {k}y = {k}(x + y) = {k * s} (Sufficient). (2) Does not determine x + y. Answer: A.",
        }
    if variant == 3:
        c = rng.randint(2, 8)
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 2,
            "prompt": "Is x > y?",
            "statements": ["(1) x² > y²", f"(2) x − y > {c}"],
            "choices": DS_CHOICES, "correct": 1,
            "explanation": f"(1) Not sufficient (e.g., x = −5, y = 2). (2) x − y > {c} > 0 guarantees x > y (Sufficient). Answer: B.",
        }
    if variant == 4:
        m = rng.randint(4, 12)
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 3,
            "prompt": f"If x is a positive integer, is x > {m}?",
            "statements": [f"(1) x² > {m * m}", f"(2) 2x + 3 > {2 * m + 3}"],
            "choices": DS_CHOICES, "correct": 3,
            "explanation": f"Because x > 0, both (1) and (2) independently simplify to x > {m}. Answer: D.",
        }
    if variant == 5:
        a = rng.randint(2, 6)
        b = a + rng.randint(2, 5)
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 4,
            "prompt": "Is x > 0?",
            "statements": [f"(1) x² > {a * a}", f"(2) x < {b}"],
            "choices": DS_CHOICES, "correct": 4,
            "explanation": f"Both statements allow x = −{a + 1} (negative) and x = {a + 1} (positive). Together not sufficient. Answer: E.",
        }
    if variant == 6:
        r = rng.choice([1, 2, 3])
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 4,
            "prompt": "If n is a positive integer, what is the remainder when n is divided by 4?",
            "statements": ["(1) n is odd", f"(2) n = 8k + {r} for some positive integer k"],
            "choices": DS_CHOICES, "correct": 1,
            "explanation": f"(1) Remainder could be 1 or 3. (2) 8k + {r} = 4(2k) + {r}, so remainder is always {r}. Answer: B.",
        }
    if variant == 7:
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 5,
            "prompt": "If x and y are integers, is x + y odd?",
            "statements": ["(1) x · y is even", "(2) x + 2y is even"],
            "choices": DS_CHOICES, "correct": 4,
            "explanation": "(2) forces x to be even, which automatically makes x·y even regardless of y's parity. Thus x + y can be even or odd. Answer: E.",
        }
    if variant == 8:
        k = rng.choice([3, 5, 7])
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 4,
            "prompt": "Is x · y > 0?",
            "statements": [f"(1) x / y > {k}", "(2) x + y > 0"],
            "choices": DS_CHOICES, "correct": 0,
            "explanation": f"(1) x/y > {k} > 0 means x and y share the same sign, so x·y > 0 (Sufficient). (2) x = 5, y = −1 vs x = 5, y = 1. Answer: A.",
        }
    if variant == 9:
        tot = rng.choice([60, 80, 100, 120])
        p = rng.choice([25, 30, 40])
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 2,
            "prompt": f"A conference has {tot} attendees, each of whom is either a speaker or a guest (not both). How many speakers attended?",
            "statements": [f"(1) Exactly {p}% of the attendees are speakers.", "(2) The ratio of speakers to guests is 2 to 3."],
            "choices": DS_CHOICES, "correct": 3,
            "explanation": f"Each statement alone determines the exact number of speakers among the {tot} attendees. Answer: D.",
        }
    if variant == 10:
        m = rng.choice([12, 15, 18, 20])
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 5,
            "prompt": "In a set of 5 distinct positive integers, is the median greater than the arithmetic mean?",
            "statements": [f"(1) The sum of the 5 integers is {5 * m}.", f"(2) The 3 largest integers in the set are all greater than {m}."],
            "choices": DS_CHOICES, "correct": 2,
            "explanation": f"(1) Gives mean = {m}. (2) Gives median > {m}. Together, median > {m} = mean. Answer: C.",
        }
    if variant == 11:
        p = rng.choice([20, 25, 30])
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 3,
            "prompt": "What was the percent increase in Company Z's revenue from 2024 to 2025?",
            "statements": ["(1) Revenue in 2025 was $1.5 million greater than in 2024.", f"(2) Revenue in 2024 was {100 - p}% of revenue in 2025."],
            "choices": DS_CHOICES, "correct": 1,
            "explanation": f"(1) Dollar increase alone cannot give percent increase without the 2024 base. (2) R_2024 = {(100-p)/100:.2f}·R_2025 fixes the ratio and thus the percent increase. Answer: B.",
        }
    if variant == 12:
        k = rng.choice([2, 3, 4])
        return {
            "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 1,
            "prompt": "What is the value of integer n?",
            "statements": [f"(1) 3n − 4 = {3 * k - 4}", f"(2) n² = {k * k}"],
            "choices": DS_CHOICES, "correct": 0,
            "explanation": f"(1) Unique solution n = {k}. (2) Allows n = {k} or n = −{k}. Answer: A.",
        }
    return {
        "id": f"DI_DS_{idx}", "section": "DI", "type": "ds", "topic": "Data Sufficiency", "difficulty": 5,
        "prompt": "If p is a prime number, what is the value of p?",
        "statements": ["(1) p + 2 is a prime number.", "(2) p < 10 and p is odd."],
        "choices": DS_CHOICES, "correct": 4,
        "explanation": "Even together, both p = 3 (3+2=5 prime) and p = 5 (5+2=7 prime) satisfy both statements. Answer: E.",
    }


TABLE_THEMES = [
    ("regional logistics hubs", ["Hub", "Revenue ($M)", "Cost ($M)", "Orders (k)", "On-Time (%)"],
     ["Lyon", "Lille", "Bordeaux", "Nantes", "Marseille", "Strasbourg", "Toulouse", "Nice", "Rennes", "Dijon"]),
    ("European SaaS startups", ["Company", "ARR ($M)", "Burn ($M)", "Clients", "Retention (%)"],
     ["VeloceAI", "Kinetix", "NordStack", "Lumina", "ArgoData", "SolisPay", "Boreal", "Quantra", "Calypso", "Nexora"]),
    ("regional power plants", ["Plant", "Revenue ($M)", "OpEx ($M)", "Output (GWh)", "Uptime (%)"],
     ["Rhone-1", "Alps-East", "Loire-2", "Seine-West", "Garonne", "Vosges", "Jura-3", "Bretagne", "Alsace", "Camargue"]),
    ("flagship retail stores", ["Store", "Sales ($M)", "Cost ($M)", "Visits (k)", "CSAT (%)"],
     ["Zurich", "Milan", "Madrid", "Lisbon", "Munich", "Vienna", "Prague", "Dublin", "Brussels", "Amsterdam"]),
]


def gen_table(idx: int, rng: random.Random) -> dict:
    theme_name, cols, names_pool = TABLE_THEMES[idx % len(TABLE_THEMES)]
    chosen = rng.sample(names_pool, 6)
    revs = rng.sample([round(x * 0.4, 1) for x in range(20, 48)], 6)
    vols = rng.sample(list(range(45, 125, 4)), 6)
    rates = rng.sample([round(86.0 + x * 0.5, 1) for x in range(24)], 6)

    rows = []
    for i in range(6):
        rev = revs[i]
        cost = round(rev * (1 - rng.uniform(0.18, 0.34)), 1)
        rows.append([chosen[i], rev, cost, vols[i], rates[i]])

    max_rev_row = max(rows, key=lambda r: r[1])
    max_vol_row = max(rows, key=lambda r: r[3])
    s1_ans = "Yes" if max_rev_row[0] == max_vol_row[0] else "No"

    sorted_r = sorted(r[4] for r in rows)
    median_r = (sorted_r[2] + sorted_r[3]) / 2
    thresh_r = round(median_r + rng.choice([-0.8, 0.8]), 1)
    s2_ans = "Yes" if median_r > thresh_r else "No"

    top2 = sorted(rows, key=lambda r: r[1], reverse=True)[:2]
    margins = [(r[1] - r[2]) / r[1] * 100 for r in top2]
    thresh_m = round(min(margins) + rng.choice([-2.5, 2.5]), 1)
    s3_ans = "Yes" if all(m >= thresh_m for m in margins) else "No"

    return {
        "id": f"DI_TBL_{idx}", "section": "DI", "type": "table", "topic": "Table Analysis",
        "difficulty": (idx % 4) + 2,
        "prompt": f"The table below presents quarterly data for 6 {theme_name}. Click any column header to sort. Select Yes if the statement is verified from the table; otherwise select No.",
        "columns": cols,
        "rows": rows,
        "subStatements": [
            {"text": f"The entry with the highest {cols[1]} also recorded the highest {cols[3]}.", "answer": s1_ans},
            {"text": f"The median {cols[4]} across the 6 entries is strictly greater than {thresh_r}%.", "answer": s2_ans},
            {"text": f"Both of the two highest-{cols[1]} entries achieved a net margin (({cols[1]} − {cols[2]}) / {cols[1]}) of at least {thresh_m}%.", "answer": s3_ans},
        ],
        "explanation": (
            f"1) {s1_ans}: Highest {cols[1]} = {max_rev_row[0]}; highest {cols[3]} = {max_vol_row[0]}. "
            f"2) {s2_ans}: Median {cols[4]} = {median_r:.2f}% vs {thresh_r}%. "
            f"3) {s3_ans}: Top-2 margins = {margins[0]:.1f}% and {margins[1]:.1f}% vs {thresh_m}%."
        ),
    }


GRAPH_THEMES = [
    ("electric vehicle sales (in thousands)", "Region North", "Region South"),
    ("quarterly cloud subscriptions (in thousands)", "Enterprise", "SMB"),
    ("renewable energy generation (in GWh)", "Solar Grid", "Wind Grid"),
    ("quarterly smartphone shipments (in thousands)", "Model Pro", "Model Lite"),
]


def gen_graph(idx: int, rng: random.Random) -> dict:
    metric, nameA, nameB = GRAPH_THEMES[idx % len(GRAPH_THEMES)]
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

    opts1 = sorted({str(pct_inc), str(pct_inc + 20), str(max(10, pct_inc - 20)), str(pct_inc + 40)}, key=float)
    opts2 = sorted({
        f"{share_a:.1f}",
        f"{max(5.0, share_a - 4.2):.1f}",
        f"{min(95.0, share_a + 4.2):.1f}",
        f"{min(95.0, share_a + 8.5):.1f}",
    }, key=float)

    return {
        "id": f"DI_GRP_{idx}", "section": "DI", "type": "graph", "topic": "Graphics Interpretation",
        "difficulty": (idx % 4) + 1,
        "prompt": f"The chart displays quarterly {metric} for {nameA} and {nameB}. Use the chart to complete both statements.",
        "chartData": {
            "labels": ["Q1", "Q2", "Q3", "Q4"],
            "seriesA": {"name": nameA, "values": vals_a, "color": "#0f3d75"},
            "seriesB": {"name": nameB, "values": vals_b, "color": "#0284c7"},
            "yMax": y_max,
        },
        "dropdowns": [
            {"prefix": f"From Q1 to Q4, {nameA}'s quarterly figure increased by", "suffix": "percent.", "options": opts1, "answer": str(pct_inc)},
            {"prefix": f"Across all four quarters combined, {nameA} accounted for approximately", "suffix": f"percent of the combined total ({nameA} + {nameB}).", "options": opts2, "answer": f"{share_a:.1f}"},
        ],
        "explanation": f"1) ({q4_a} − {q1_a}) / {q1_a} = {pct_inc}%. 2) {nameA} = {sum_a}, Combined = {sum_a + sum_b} → {share_a:.1f}%.",
    }


def gen_twopart(idx: int, rng: random.Random) -> dict:
    variant = idx % 3
    pool_vals = [3, 4, 5, 6, 7, 8, 9, 10]
    x, y = rng.sample(pool_vals, 2)
    distractors = [v for v in pool_vals if v not in (x, y)]
    chosen = sorted([x, y] + rng.sample(distractors, 3))

    if variant == 0:
        r1, r2 = rng.choice([(50, 30), (60, 35), (45, 25), (70, 40)])
        budget = (x + y) * 1000
        leads = r1 * x + r2 * y
        rows = [f"${c * 1000:,}" for c in chosen]
        return {
            "id": f"DI_TPA_{idx}", "section": "DI", "type": "twopart", "topic": "Two-Part Analysis", "difficulty": 3,
            "prompt": f"A marketing team allocates a monthly budget of ${budget:,} between Search Ads ({r1} leads per $1,000) and Social Ads ({r2} leads per $1,000). To generate exactly {leads} leads while spending the full ${budget:,}, select the monthly spending for each channel.",
            "colHeaders": ["Search Ads", "Social Ads"], "rows": rows, "correct": [chosen.index(x), chosen.index(y)],
            "explanation": f"x + y = {x + y} and {r1}x + {r2}y = {leads} ⇒ Search = ${x*1000:,}, Social = ${y*1000:,}.",
        }
    if variant == 1:
        r1, r2 = rng.choice([(8, 5), (9, 4), (7, 3), (10, 6)])
        total_inv = (x + y) * 10000
        annual_ret = (r1 * x + r2 * y) * 100
        rows = [f"${c * 10000:,}" for c in chosen]
        return {
            "id": f"DI_TPA_{idx}", "section": "DI", "type": "twopart", "topic": "Two-Part Analysis", "difficulty": 4,
            "prompt": f"An endowment invests ${total_inv:,} split between Corporate Bonds (yielding {r1}% annually) and Treasury Bills (yielding {r2}% annually). If the combined annual interest income is exactly ${annual_ret:,}, select the amount invested in each asset class.",
            "colHeaders": ["Corporate Bonds", "Treasury Bills"], "rows": rows, "correct": [chosen.index(x), chosen.index(y)],
            "explanation": f"Let x, y be investments in $10k units: x + y = {x+y} and {r1}x + {r2}y = {r1*x+r2*y} ⇒ Bonds = ${x*10000:,}, T-Bills = ${y*10000:,}.",
        }
    r1, r2 = rng.choice([(40, 25), (35, 20), (50, 30)])
    total_hrs = x + y
    total_units = r1 * x + r2 * y
    rows = [f"{c} hours" for c in chosen]
    return {
        "id": f"DI_TPA_{idx}", "section": "DI", "type": "twopart", "topic": "Two-Part Analysis", "difficulty": 5,
        "prompt": f"A factory schedules {total_hrs} total machine-hours across Line A ({r1} units/hour) and Line B ({r2} units/hour) to produce exactly {total_units} units. Select the scheduled hours for Line A and Line B.",
        "colHeaders": ["Line A", "Line B"], "rows": rows, "correct": [chosen.index(x), chosen.index(y)],
        "explanation": f"x + y = {total_hrs} and {r1}x + {r2}y = {total_units} ⇒ Line A = {x} hours, Line B = {y} hours.",
    }


MSR_BANK = [
    {
        "id": "DI_MSR_1", "section": "DI", "type": "msr", "topic": "Multi-Source Reasoning", "difficulty": 4,
        "tabs": [
            {"title": "Email — Product Lead", "html": "<p><strong>Subject:</strong> Solar Battery Pack Supplier</p><p>For an order of <strong>2,000 units</strong>, our three hard requirements are:</p><ul><li>Effective unit cost ≤ <strong>$145.00</strong></li><li>Defect rate &lt; <strong>1.5%</strong></li><li>Lead time ≤ <strong>6 weeks</strong></li></ul>"},
            {"title": "Supplier Specs", "html": "<table class='di-table'><thead><tr><th>Supplier</th><th>Base Cost</th><th>Bulk Discount</th><th>Defect Rate</th><th>Lead Time</th></tr></thead><tbody><tr><td>Helios Corp</td><td>$155</td><td>10% (≥ 1,500)</td><td>1.2%</td><td>5 weeks</td></tr><tr><td>VoltaTech</td><td>$140</td><td>None</td><td>1.6%</td><td>4 weeks</td></tr><tr><td>NordicCell</td><td>$150</td><td>5% (≥ 2,000)</td><td>0.9%</td><td>7 weeks</td></tr></tbody></table>"},
            {"title": "Logistics Memo", "html": "<p><strong>Expedited Freight:</strong> NordicCell can cut lead time from <strong>7 weeks to 4 weeks</strong> for a flat surcharge of <strong>$6,000</strong> on any order up to 2,500 units.</p>"},
        ],
        "prompt": "Using the three tabs, select Yes if the statement is supported; otherwise select No.",
        "subStatements": [
            {"text": "For 2,000 units, Helios Corp satisfies all three hard requirements.", "answer": "Yes"},
            {"text": "With expedited freight, NordicCell's effective unit cost for 2,000 units is at or below $145.00.", "answer": "No"},
            {"text": "VoltaTech offers the lowest effective unit cost for 2,000 units among the three suppliers.", "answer": "No"},
        ],
        "explanation": "1) Yes: Helios = $139.50, 1.2%, 5 wks. 2) No: NordicCell = $142.50 + $3 = $145.50. 3) No: Helios ($139.50) < VoltaTech ($140).",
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
        "explanation": "1) Yes: Stratos = $246k (> $240k). 2) Yes: Nimbus = $234k (≤ $240k) and 99.95%. 3) No: AeroHost is 99.90%.",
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
        "explanation": "1) No: Porto = €87k (< €90k). 2) Yes: Oslo = €100k. 3) No: Porto fails profit, Oslo fails load factor, Bari fails profit (€85k).",
    },
    {
        "id": "DI_MSR_4", "section": "DI", "type": "msr", "topic": "Multi-Source Reasoning", "difficulty": 4,
        "tabs": [
            {"title": "HR Policy", "html": "<p><strong>Executive MBA Sponsorship:</strong> Employees qualify for full tuition reimbursement (up to <strong>€50,000</strong>) only if they have at least <strong>4 years of tenure</strong>, a performance rating of <strong>4.2 or higher</strong>, and commit to remaining at the firm for 24 months post-graduation.</p>"},
            {"title": "Applicant Roster", "html": "<table class='di-table'><thead><tr><th>Employee</th><th>Tenure</th><th>Rating</th><th>Program Tuition</th></tr></thead><tbody><tr><td>Claire M.</td><td>5.0 yrs</td><td>4.4</td><td>€48,000</td></tr><tr><td>David K.</td><td>3.5 yrs</td><td>4.7</td><td>€45,000</td></tr><tr><td>Sofia R.</td><td>6.0 yrs</td><td>4.3</td><td>€56,000</td></tr></tbody></table>"},
            {"title": "Exception Addendum", "html": "<p>Applicants whose tuition exceeds the €50,000 cap may still receive the maximum €50,000 grant provided they self-fund the remaining balance. Tenure requirements cannot be waived.</p>"},
        ],
        "prompt": "Using the three tabs, determine whether each statement is supported (Yes / No).",
        "subStatements": [
            {"text": "Claire M. is eligible to have 100% of her program tuition reimbursed, assuming she signs the 24-month commitment.", "answer": "Yes"},
            {"text": "David K. can receive a tenure waiver because his performance rating exceeds 4.5.", "answer": "No"},
            {"text": "If Sofia R. signs the 24-month commitment and pays €6,000 herself, she qualifies for the €50,000 grant.", "answer": "Yes"},
        ],
        "explanation": "1) Yes: Claire meets tenure (5≥4), rating (4.4≥4.2), and tuition (€48k≤€50k). 2) No: Tenure cannot be waived. 3) Yes: Sofia meets tenure/rating and self-funds €56k−€50k = €6k.",
    },
    {
        "id": "DI_MSR_5", "section": "DI", "type": "msr", "topic": "Multi-Source Reasoning", "difficulty": 5,
        "tabs": [
            {"title": "Investment Mandate", "html": "<p>Our Green Bond Fund can purchase a municipal bond only if its <strong>net yield</strong> (coupon yield minus annual custody fee) is at least <strong>4.20%</strong> and its credit rating is <strong>AA− or higher</strong> (AAA > AA+ > AA > AA− > A+).</p>"},
            {"title": "Bond Candidates", "html": "<table class='di-table'><thead><tr><th>Issuer</th><th>Coupon Yield</th><th>Credit Rating</th><th>Maturity</th></tr></thead><tbody><tr><td>City of Lyon</td><td>4.45%</td><td>AA</td><td>8 years</td></tr><tr><td>Region Bavaria</td><td>4.30%</td><td>AAA</td><td>10 years</td></tr><tr><td>City of Lisbon</td><td>4.75%</td><td>A+</td><td>7 years</td></tr></tbody></table>"},
            {"title": "Custody Fee Schedule", "html": "<p>Annual custody fees are <strong>0.15%</strong> for AAA-rated bonds and <strong>0.25%</strong> for all bonds rated below AAA.</p>"},
        ],
        "prompt": "Using all three tabs, evaluate each statement (Yes / No).",
        "subStatements": [
            {"text": "City of Lyon's net yield meets the fund's minimum yield requirement.", "answer": "Yes"},
            {"text": "Region Bavaria's net yield meets the fund's minimum yield requirement.", "answer": "No"},
            {"text": "City of Lisbon is eligible for purchase by the Green Bond Fund.", "answer": "No"},
        ],
        "explanation": "1) Yes: Lyon = 4.45% − 0.25% = 4.20% (meets ≥4.20% and AA ≥ AA−). 2) No: Bavaria = 4.30% − 0.15% = 4.15% (< 4.20%). 3) No: Lisbon is rated A+ (< AA−).",
    },
    {
        "id": "DI_MSR_6", "section": "DI", "type": "msr", "topic": "Multi-Source Reasoning", "difficulty": 3,
        "tabs": [
            {"title": "Clinical Trial Brief", "html": "<p>To advance to Phase III, a candidate formulation must achieve a <strong>symptom-reduction rate ≥ 65%</strong> and a <strong>severe adverse-event rate ≤ 2.0%</strong> across a cohort of at least <strong>200 patients</strong>.</p>"},
            {"title": "Phase II Data", "html": "<table class='di-table'><thead><tr><th>Formulation</th><th>Cohort Size</th><th>Symptom Reduction</th><th>Severe Adverse Events (count)</th></tr></thead><tbody><tr><td>RX-101</td><td>250</td><td>68%</td><td>4</td></tr><tr><td>RX-204</td><td>180</td><td>74%</td><td>2</td></tr><tr><td>RX-309</td><td>300</td><td>66%</td><td>7</td></tr></tbody></table>"},
            {"title": "Biostats Note", "html": "<p>Severe adverse-event rate is calculated as (Severe Adverse Events count / Cohort Size) × 100%. No rounding is applied before comparing to the 2.0% threshold.</p>"},
        ],
        "prompt": "Using the three tabs, indicate whether each statement is supported (Yes / No).",
        "subStatements": [
            {"text": "RX-101 satisfies all three Phase III advancement criteria.", "answer": "Yes"},
            {"text": "RX-204 fails the advancement criteria solely because of its cohort size.", "answer": "Yes"},
            {"text": "RX-309 satisfies the severe adverse-event rate threshold.", "answer": "No"},
        ],
        "explanation": "1) Yes: RX-101 has 250≥200, 68%≥65%, and 4/250 = 1.6% ≤ 2.0%. 2) Yes: RX-204 has 74% and 2/180 = 1.11%, failing only cohort size (180 < 200). 3) No: RX-309 has 7/300 = 2.33% (> 2.0%).",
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
    dist = {d: sum(1 for x in items if x["difficulty"] == d) for d in range(1, 6)}
    print(f"  -> {len(items)} questions Data Insights vérifiées (5 formats, niveaux 1–5 : {dist}).")
    return items[:limit]


def validate_bank(bank: dict) -> None:
    """Validation automatique complète avant écriture du JSON."""
    for sec, items in bank.items():
        ids = set()
        for q in items:
            assert q["id"] not in ids, f"ID dupliqué : {q['id']}"
            ids.add(q["id"])
            assert q["section"] == sec
            assert 1 <= q["difficulty"] <= 5
            t = q["type"]
            if t in ("ps", "cr", "rc", "ds"):
                assert len(q["choices"]) >= 4
                assert len(set(q["choices"])) == len(q["choices"]), f"Choix dupliqués dans {q['id']}"
                assert 0 <= q["correct"] < len(q["choices"])
            elif t in ("table", "msr"):
                assert all(s["answer"] in ("Yes", "No") for s in q["subStatements"])
            elif t == "graph":
                assert all(d["answer"] in d["options"] for d in q["dropdowns"])
            elif t == "twopart":
                assert 0 <= q["correct"][0] < len(q["rows"]) and 0 <= q["correct"][1] < len(q["rows"])
    print("  -> Validation réussie : 0 erreur, 0 doublon, 0 choix invalide.")


def main():
    parser = argparse.ArgumentParser(description="Génère une banque JSON haute fidélité GMAT Focus (0 % AQuA-RAT).")
    parser.add_argument("--quant", type=int, default=350, help="Nombre de questions Quant (défaut: 350)")
    parser.add_argument("--verbal", type=int, default=350, help="Nombre de questions Verbal (défaut: 350)")
    parser.add_argument("--di", type=int, default=150, help="Nombre de questions Data Insights (défaut: 150)")
    parser.add_argument("--seed", type=int, default=None, help="Graine aléatoire optionnelle")
    parser.add_argument("--out", type=str, default="gmat_focus_bank.json", help="Fichier JSON de sortie")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    quant_items = build_balanced_quant(args.quant, rng)
    rc_items = build_rc_items()
    cr_items = load_verbal_reclor(max(0, args.verbal - len(rc_items)), rng)
    verbal_items = rc_items + cr_items
    rng.shuffle(verbal_items)
    print(f"  -> Total Verbal : {len(verbal_items)} questions ({len(rc_items)} RC + {len(cr_items)} CR).")

    di_items = build_data_insights(args.di, rng)

    bank = {"Q": quant_items, "V": verbal_items, "DI": di_items}
    validate_bank(bank)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"\nBanque générée : {out_path.resolve()} ({size_kb:.1f} Ko)")


if __name__ == "__main__":
    main()
