"""Scenes that are numbers in places: matrices, tables that are filled step by step, counts."""

from __future__ import annotations

import math
import random

from qwen_rl.generator.pictures.core import Scene, n4, picture, table

ML, DS, LA = "machine_learning_ai", "programming_algorithms", "linear_algebra"


def _mul(a, b):
    return [[sum(x * y for x, y in zip(r, c)) for c in zip(*b)] for r in a]


def _dot_line(xs, ys, total) -> str:
    return " + ".join(f"{_s(x)} \\times {_s(y)}" for x, y in zip(xs, ys)) + f" = {n4(total)}"


def _s(x) -> str:
    return n4(x) if x >= 0 else f"({n4(x)})"


def _rows(m) -> str:
    return "; ".join("(" + ", ".join(n4(x) for x in r) + ")" for r in m)


def _grid(rows, title, **kw) -> dict:
    return {"grid": {"rows": [[n4(x) for x in r] for r in rows], "title": title, **kw}}


def _cell(r: int, c: int, line: str, value: float, terms: list[float]) -> dict:
    return {"q": f"How did you get the number in row {r}, column {c}?", "mark": [f"r{r}c{c}"], "lines": [line], "works": [(value, terms)]}


@picture("matrix_product", LA, "undergraduate")
def matrix_product(rng):
    n, k, m = rng.randint(2, 3), rng.randint(2, 3), rng.randint(2, 3)
    a = [[rng.randint(-3, 6) for _ in range(k)] for _ in range(n)]
    b = [[rng.randint(-3, 6) for _ in range(m)] for _ in range(k)]
    c = _mul(a, b)
    i, j = rng.randrange(n), rng.randrange(m)
    col = [r[j] for r in b]
    qi, qj = rng.randrange(n), rng.randrange(m)
    qc = [r[qj] for r in b]
    return table("AB", f"A is the matrix with the rows {_rows(a)}. B is the matrix with the rows {_rows(b)}.", f"A, B and the product AB, which is filled in while you explain it. Work out the entry in row {i + 1}, column {j + 1} of AB with every product written down.",
                 c, lines=[_dot_line(a[i], col, c[i][j])], works=[(c[i][j], [*a[i], *col])], beside=[("ma", _grid(a, "A")), ("mb", _grid(b, "B"))], questions=[_cell(qi + 1, qj + 1, _dot_line(a[qi], qc, c[qi][qj]), c[qi][qj], [*a[qi], *qc])])


@picture("attention_scores", ML, "undergraduate")
def attention_scores(rng):
    words = rng.choice([["the", "cat", "sat"], ["she", "sold", "shells"], ["rain", "falls", "again"], ["we", "met", "him"], ["birds", "fly", "south"]])
    q = [[rng.randint(-2, 3) for _ in range(2)] for _ in words]
    k = [[rng.randint(-2, 3) for _ in range(2)] for _ in words]
    s = _mul(q, [list(c) for c in zip(*k)])
    i, j = rng.randrange(3), rng.randrange(3)
    x, y = rng.randrange(3), rng.randrange(3)
    facts = f"A sentence starts with the words {', '.join(words)}. Their query vectors are {_rows(q)} and their key vectors are {_rows(k)}, in the same order. The score of one word for another is the dot product of the first word's query with the second word's key."
    return table("scores", facts, f"the table of all nine scores, one row for each query word and one column for each key word, with the words as names of rows and columns. Work out the score of \"{words[i]}\" for \"{words[j]}\" in full.", s, row_names=words, col_names=words,
                 lines=[_dot_line(q[i], k[j], s[i][j])], works=[(s[i][j], [*q[i], *k[j]])], questions=[_cell(x + 1, y + 1, _dot_line(q[x], k[y], s[x][y]), s[x][y], [*q[x], *k[y]])])


@picture("attention_weights", ML, "masters_phd")
def attention_weights(rng):
    n = 3
    s = [[rng.randint(0, 3) for _ in range(n)] for _ in range(n)]
    w = []
    for i, r in enumerate(s):
        z = sum(math.exp(x) for x in r[:i + 1])
        w.append([f"{math.exp(x) / z:.2f}" if j <= i else "0" for j, x in enumerate(r)])
    r = [math.exp(x) for x in s[2]]
    z = sum(r)
    j = rng.randrange(3)
    facts = f"Three tokens have the attention scores {_rows(s)}, one row for each token. A token may look at itself and at earlier tokens, never at later ones. The weights of a row are the softmax over the scores it may use."
    line = f"\\frac{{{r[j]:.3f}}}{{{r[0]:.3f} + {r[1]:.3f} + {r[2]:.3f}}} \\approx {r[j] / z:.3f}"
    qz = sum(math.exp(x) for x in s[1][:2])
    qj = rng.randrange(2)
    qe = [math.exp(x) for x in s[1][:2]]
    return table("weights", facts, f"the table of weights with two decimals, 0 where a token may not look. Work out the weight in row 3, column {j + 1}: write the three powers of e and the division.", w, row_names=["t1", "t2", "t3"], col_names=["t1", "t2", "t3"],
                 lines=[line], works=[(r[j] / z, r)], beside=[("sc", _grid(s, "scores"))], questions=[_cell(2, qj + 1, f"\\frac{{{qe[qj]:.3f}}}{{{qe[0]:.3f} + {qe[1]:.3f}}} \\approx {qe[qj] / qz:.3f}", qe[qj] / qz, qe)])


@picture("convolution", ML, "undergraduate")
def convolution(rng):
    n = rng.randint(4, 5)
    img = [[rng.randint(0, 5) for _ in range(n)] for _ in range(n)]
    f = [[rng.choice([-1, 0, 1, 2]) for _ in range(2)] for _ in range(2)]
    if sum(x != 0 for r in f for x in r) < 3:
        return None
    m = n - 1

    def at(r, c):
        return [img[r + i][c + j] for i in range(2) for j in range(2)], [x for row in f for x in row]
    out = [[sum(x * y for x, y in zip(*at(r, c))) for c in range(m)] for r in range(m)]
    r, c, a, b = (rng.randrange(m) for _ in range(4))
    facts = f"An image of {n} by {n} pixels has the rows {_rows(img)}. A filter of 2 by 2 has the rows {_rows(f)}. The filter slides one pixel at a time without padding. Each result is the sum of pixel times filter value."
    return table("result", facts, f"the image, the filter and the result, which is filled in while you explain it. Work out the result in row {r + 1}, column {c + 1} with all four products.", out, lines=[_dot_line(*at(r, c), out[r][c])], works=[(out[r][c], [x for x in at(r, c)[0]])],
                 beside=[("im", _grid(img, "image")), ("fi", _grid(f, "filter"))], questions=[_cell(a + 1, b + 1, _dot_line(*at(a, b), out[a][b]), out[a][b], at(a, b)[0])])


@picture("max_pooling", ML, "class_12")
def max_pooling(rng):
    img = [[rng.randint(0, 20) for _ in range(6)] for _ in range(4)]
    out = [[max(img[2 * r + i][2 * c + j] for i in range(2) for j in range(2)) for c in range(3)] for r in range(2)]
    total, mean = sum(map(sum, out)), sum(map(sum, out)) / 6
    facts = f"A layer gives 4 rows of 6 numbers: {_rows(img)}. Pooling cuts them into blocks of 2 by 2 and keeps the largest number of each block."
    flat = [x for r in out for x in r]
    return table("pooled", facts, "the 4 by 6 numbers and beside them the pooled result, which is filled in while you explain it. At the end work out the mean of the pooled numbers.", out, lines=[f"\\frac{{{' + '.join(map(str, flat))}}}{{6}} \\approx {n4(mean)}"], works=[(mean, [*flat, 6])],
                 beside=[("im", _grid(img, "layer"))])


@picture("edit_distance", DS, "undergraduate")
def edit_distance(rng):
    a, b = rng.choice([("cat", "cut"), ("cat", "coat"), ("book", "back"), ("lawn", "flaw"), ("sun", "sand"), ("ride", "bird"), ("plan", "lane"), ("stone", "tone"), ("river", "rover"), ("spam", "maps"), ("leaf", "leaves"), ("north", "forth"), ("bread", "bear"), ("mist", "stem")])
    if rng.random() < 0.5:
        a, b = b, a
    n, m = len(a), len(b)
    d = [[max(i, j) if 0 in (i, j) else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    x, y = rng.randint(1, n), rng.randint(1, m)

    def line(i, j):
        k = int(a[i - 1] != b[j - 1])
        opts = [(d[i - 1][j], 1), (d[i][j - 1], 1), (d[i - 1][j - 1], k)]
        best = {o for o in opts if sum(o) == d[i][j]}
        base, plus = min(best)
        return (f"{base} + {plus} = {d[i][j]}", (d[i][j], [base, plus])) if len(best) == 1 else None
    if not line(n, m) or not line(x, y):  # two neighbours are equally good: more than one right calculation
        return None
    (ln, w), (ql, qw) = line(n, m), line(x, y)
    facts = f"We want to turn \"{a}\" into \"{b}\". One step inserts a letter, deletes a letter or replaces a letter. In the table, the entry for a start of \"{a}\" (row) and a start of \"{b}\" (column) is the smallest number of steps between them. Row and column \"-\" stand for the empty word."
    return table("steps", facts, "the whole table with the letters as names of rows and columns, filled in while you explain the rule. At the end write how the last entry comes from its best neighbour.", d, row_names=["-", *a], col_names=["-", *b], given_rows=1, given_cols=1, lines=[ln], works=[w],
                 questions=[{**_cell(x + 1, y + 1, ql, qw[0], qw[1]), "q": f"How did you get the number in the row of the {_ord(x)} letter of \"{a}\" and the column of the {_ord(y)} letter of \"{b}\"?"}])


def _ord(n: int) -> str:
    return ["first", "second", "third", "fourth", "fifth", "sixth"][n - 1]


@picture("common_letters", DS, "undergraduate")
def common_letters(rng):
    a, b = ("".join(rng.choice("ABCD") for _ in range(rng.randint(4, 5))) for _ in range(2))
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = d[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(d[i - 1][j], d[i][j - 1])
    hits = [(i, j) for i in range(1, n + 1) for j in range(1, m + 1) if a[i - 1] == b[j - 1]]
    if len(hits) < 3:
        return None
    i, j = hits[-1]
    x, y = hits[0]
    facts = f"We look for the longest row of letters that appears in both {a} and {b} in the same order, with gaps allowed. The entry for a start of {a} (row) and a start of {b} (column) is the length for these two starts. If the two last letters are equal, it is one more than the entry diagonally before. If not, it is the larger of the entry above and the entry to the left."
    return table("length", facts, f"the whole table, with \"-\" for the empty start, filled in while you explain the rule. Then write the calculation for the {_ord(i)} letter of {a} and the {_ord(j)} letter of {b}.", d, row_names=["-", *a], col_names=["-", *b], given_rows=1, given_cols=1,
                 lines=[f"{d[i - 1][j - 1]} + 1 = {d[i][j]}"], works=[(d[i][j], [d[i - 1][j - 1], 1])], questions=[_cell(x + 1, y + 1, f"{d[x - 1][y - 1]} + 1 = {d[x][y]}", d[x][y], [d[x - 1][y - 1], 1])])


@picture("rucksack", DS, "undergraduate")
def rucksack(rng):
    cap, things = rng.randint(5, 8), rng.sample(["tent", "lamp", "rope", "stove", "map", "radio", "camera"], 3)
    w = [rng.randint(1, 4) for _ in things]
    v = [rng.randint(2, 15) for _ in things]
    d = [[0] * (cap + 1)]
    for a, b in zip(w, v):
        p = d[-1]
        d.append([max(p[c], p[c - a] + b if c >= a else 0) for c in range(cap + 1)])
    took = [(i, c) for i in range(1, 4) for c in range(w[i - 1], cap + 1) if d[i][c] > d[i - 1][c] and d[i - 1][c - w[i - 1]] > 0]
    if not took:
        return None
    i, c = took[-1]
    x, y = took[0]

    def ln(i, c):
        return f"{d[i - 1][c - w[i - 1]]} + {v[i - 1]} = {d[i][c]}"
    facts = f"A rucksack carries at most {cap} kg. " + " ".join(f"The {t} weighs {a} kg and is worth {b} points." for t, a, b in zip(things, w, v)) + " Each thing can be taken once. The entry in a row and column is the best worth when only the things down to this row may be used and the rucksack carries that many kg."
    return table("best worth", facts, f"the table with the rows \"none\", {', '.join(things)} and the columns 0 to {cap}, filled in while you explain it. Write the calculation for the row {things[i - 1]} and {c} kg.", d, row_names=["none", *things], col_names=[str(k) for k in range(cap + 1)], given_rows=1,
                 lines=[ln(i, c)], works=[(d[i][c], [d[i - 1][c - w[i - 1]], v[i - 1]])], questions=[{**_cell(x + 1, y + 1, ln(x, y), d[x][y], [d[x - 1][y - w[x - 1]], v[x - 1]]), "q": f"Why is it {d[x][y]} in the row {things[x - 1]} at {y} kg?"}])


@picture("coins", DS, "undergraduate")
def coins(rng):
    cs = rng.choice([[1, 3, 4], [1, 4, 5], [1, 5, 6], [1, 4, 6], [1, 3, 5], [1, 5, 7]])
    top = rng.randint(8, 12)
    best = [0]
    for a in range(1, top + 1):
        best.append(1 + min(best[a - c] for c in cs if c <= a))
    c = min((c for c in cs if c <= top), key=lambda c: best[top - c])
    a = rng.randint(6, top - 1)
    q = min((x for x in cs if x <= a), key=lambda x: best[a - x])
    facts = f"There are coins of {cs[0]}, {cs[1]} and {cs[2]}. For every amount we want the smallest number of coins. For an amount, try each coin as the last one, look up the amount that is left, and add one."
    return table("fewest coins", facts, f"a table with one row for the amounts 0 to {top} and one row below it for the fewest coins, the second row filled in while you explain it. Write the calculation for {top}.", [list(range(top + 1)), best], row_names=["amount", "coins"], given_rows=1, given_cols=1,
                 lines=[f"{best[top - c]} + 1 = {best[top]}"], works=[(best[top], [best[top - c], 1])], questions=[{**_cell(2, a + 1, f"{best[a - q]} + 1 = {best[a]}", best[a], [best[a - q], 1]), "q": f"Why are {best[a]} coins enough for {a}?"}])


@picture("shortest_rounds", DS, "undergraduate")
def shortest_rounds(rng):
    ns = ["S", "A", "B", "C"]
    es = [("S", "A", rng.randint(1, 9)), ("S", "B", rng.randint(1, 9)), ("A", "B", rng.randint(-3, 5)), ("A", "C", rng.randint(1, 9)), ("B", "C", rng.randint(-3, 6))]
    d = {n: math.inf for n in ns} | {"S": 0}
    rows = [d]
    for _ in range(3):
        rows.append({n: min([rows[-1][n], *(rows[-1][a] + w for a, b, w in es if b == n)]) for n in ns})
    if rows[1] == rows[2] or rows[1]["C"] == rows[2]["C"]:
        return None
    into = sorted(((a, w) for a, b, w in es if b == "C"), key=lambda e: rows[1][e[0]] + e[1])
    a, w = into[0]
    if rows[1][a] + w == rows[1][into[1][0]] + into[1][1]:
        return None
    show = [["-" if v == math.inf else v for v in r.values()] for r in rows]
    facts = "A graph has the arrows " + ", ".join(f"{a} to {b} with length {w}" for a, b, w in es) + ". We look for the shortest way from S to every node. In every round each node looks at all arrows that end in it, takes the distance of the other end from the round before, adds the length, and keeps the smallest value, its old one included."
    return table("distance", facts, "the table of distances with one row for the start and one for each of three rounds, and the columns S, A, B, C. Write \"-\" where no way is known yet. Write the calculation for C in round 2.", show, row_names=["start", "round 1", "round 2", "round 3"], col_names=ns, given_rows=1,
                 lines=[f"{_s(rows[1][a])} + {_s(w)} = {rows[2]['C']}"], works=[(rows[2]["C"], [rows[1][a], w])], questions=[{**_cell(3, 4, f"{_s(rows[1][a])} + {_s(w)} = {rows[2]['C']}", rows[2]["C"], [rows[1][a], w]), "q": "Where does the distance of C in round 2 come from?"}])


@picture("running_sums", DS, "class_12")
def running_sums(rng):
    n = rng.randint(6, 8)
    a = [rng.randint(-5, 9) for _ in range(n)]
    p = [sum(a[:i + 1]) for i in range(n)]
    i = rng.randint(1, n - 3)
    j = rng.randint(i + 1, n - 1)
    s = p[j] - p[i - 1]
    q = rng.randint(1, n - 1)
    facts = f"A list holds the numbers {', '.join(map(str, a))}. Below each number we write the sum of all numbers up to there. With these sums, the sum of any stretch is one subtraction."
    return table("running sums", facts, f"a table with the numbers in the first row and the running sums in the second, which is filled in while you explain it. Then get the sum of the {_nth(i + 1)} to the {_nth(j + 1)} number with one subtraction.", [a, p], row_names=["list", "sums"], given_rows=1,
                 lines=[f"{_s(p[j])} - {_s(p[i - 1])} = {s}"], works=[(s, [p[j], p[i - 1]])], questions=[_cell(2, q + 1, f"{_s(p[q - 1])} + {_s(a[q])} = {p[q]}", p[q], [p[q - 1], a[q]])])


def _nth(n: int) -> str:
    return ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"][n - 1]


@picture("row_reduction", LA, "undergraduate")
def row_reduction(rng):
    x = [rng.randint(-3, 4) for _ in range(3)]
    a1, b1, b2 = rng.randint(1, 3), rng.randint(-3, 3), rng.randint(-3, 3)
    m, k = rng.randint(2, 3), rng.choice([-2, -1, 1, 2, 3])
    c2, c3 = rng.randint(1, 3), rng.randint(-3, 3)
    r1 = [a1, b1, b2]
    r2 = [m * a1, m * b1 + c2, m * b2 + c3]
    r3 = [k * a1, k * b1 + rng.randint(-2, 3), k * b2 + rng.randint(1, 4)]
    full = [[*r, sum(p * q for p, q in zip(r, x))] for r in (r1, r2, r3)]
    out = [full[0], [p - m * q for p, q in zip(full[1], full[0])], [p - k * q for p, q in zip(full[2], full[0])]]
    c = rng.randint(1, 3)
    d = rng.randint(1, 3)
    facts = f"Three equations are written as rows of numbers, with the right side as the last column: {_rows(full)}. The first step of elimination makes the first column zero below the first row: subtract {m} times row 1 from row 2, and {k} times row 1 from row 3."
    return table("after the step", facts, f"the rows before and beside or below them the rows after the step, filled in while you explain it. Write the calculation for row 2, column {c + 1}.", out, given_rows=1, beside=[("be", _grid(full, "before"))],
                 lines=[f"{_s(full[1][c])} - {m} \\times {_s(full[0][c])} = {out[1][c]}"], works=[(out[1][c], [full[1][c], m, full[0][c]])],
                 questions=[_cell(3, d + 1, f"{_s(full[2][d])} - {_s(k)} \\times {_s(full[0][d])} = {out[2][d]}", out[2][d], [full[2][d], k, full[0][d]])])


@picture("weather_steps", "probability_statistics", "undergraduate")
def weather_steps(rng):
    names = rng.choice([["sun", "rain"], ["free", "busy"], ["calm", "windy"], ["up", "down"]])
    p, q = rng.randint(2, 9) / 10, rng.randint(1, 8) / 10
    if abs(p - q) < 0.15:
        return None
    rows, s = [["1", "0"]], 1.0
    vals = [1.0]
    for _ in range(3):
        s = s * p + (1 - s) * q
        vals.append(s)
        rows.append([n4(round(s, 4)), n4(round(1 - s, 4))])
    facts = f"Every day is either \"{names[0]}\" or \"{names[1]}\". After a day of \"{names[0]}\" the next one is \"{names[0]}\" with probability {p}. After \"{names[1]}\" the next one is \"{names[0]}\" with probability {q}. Day 0 is \"{names[0]}\"."
    return table("chances", facts, "the table of probabilities for the days 0 to 3 (one row a day, one column for each state), filled in day by day with at least three decimals. Write the calculation of day 2 for the first state.", rows, row_names=[f"day {i}" for i in range(4)], col_names=names, given_rows=1,
                 lines=[f"{n4(vals[1])} \\times {p} + {n4(1 - vals[1])} \\times {q} \\approx {n4(round(vals[2], 4))}"], works=[(vals[2], [vals[1], p, 1 - vals[1], q])],
                 questions=[_cell(4, 1, f"{n4(round(vals[2], 4))} \\times {p} + {n4(round(1 - vals[2], 4))} \\times {q} \\approx {n4(round(vals[3], 4))}", vals[3], [vals[2], p, 1 - vals[2], q])])


@picture("test_result_counts", "medicine_health", "undergraduate")
def test_result_counts(rng):
    n, prev, sens, spec = rng.choice([1000, 2000, 5000, 10000]), rng.choice([1, 2, 4, 5, 10, 20]), rng.choice([80, 90, 95]), rng.choice([80, 90, 95])
    ill = n * prev // 100
    tp, tn = ill * sens / 100, (n - ill) * spec / 100
    if tp != int(tp) or tn != int(tn):
        return None
    tp, tn = int(tp), int(tn)
    fp = n - ill - tn
    ppv = tp / (tp + fp)
    facts = f"{n} people are tested for an illness. {prev} percent of them have it. The test finds {sens} percent of the people who have it, and it is negative for {spec} percent of those who do not."
    return table("people", facts, "a table of two by two with the rows \"ill\" and \"not ill\" and the columns \"positive\" and \"negative\", filled in while you explain it. Work out which share of the positive tests is right.", [[tp, ill - tp], [fp, tn]], row_names=["ill", "not ill"], col_names=["positive", "negative"],
                 lines=[f"\\frac{{{tp}}}{{{tp} + {fp}}} \\approx {n4(ppv)}"], works=[(ppv, [tp, fp])], questions=[_cell(1, 1, f"{ill} \\times {sens / 100:g} = {tp}", tp, [ill, sens / 100])])


@picture("two_habits", "psychology_social_science", "undergraduate")
def two_habits(rng):
    r = [rng.randint(4, 16) * 10 for _ in range(2)]
    n = sum(r)
    c = rng.randint(3, n // 10 - 3) * 10
    exp = [[x * c / n, x * (n - c) / n] for x in r]
    if any(round(v, 2) != v for row in exp for v in row):
        return None
    topic = rng.choice([("students", "adults", "read daily", "do not"), ("cyclists", "drivers", "sleep well", "sleep badly"), ("town", "village", "for it", "against it")])
    facts = f"A survey asked {r[0]} people of the group \"{topic[0]}\" and {r[1]} of the group \"{topic[1]}\". In all, {c} answered \"{topic[2]}\" and {n - c} answered \"{topic[3]}\". If the group made no difference, every group would answer like all people together."
    i = rng.randrange(2)
    return table("expected", facts, f"the table of the numbers we would expect if the group made no difference, groups as rows and answers as columns, filled in while you explain it. Write the calculation for \"{topic[i]}\" and \"{topic[2]}\".", exp, row_names=list(topic[:2]), col_names=list(topic[2:]),
                 lines=[f"\\frac{{{r[i]} \\times {c}}}{{{n}}} = {n4(exp[i][0])}"], works=[(exp[i][0], [r[i], c, n])], questions=[_cell(2 - i, 2, f"\\frac{{{r[1 - i]} \\times {n - c}}}{{{n}}} = {n4(exp[1 - i][1])}", exp[1 - i][1], [r[1 - i], n - c, n])])


@picture("pea_square", "biology", "class_12")
def pea_square(rng):
    a, b = rng.choice([("Aa", "Aa"), ("Aa", "aa"), ("AA", "Aa"), ("AA", "aa")])
    if rng.random() < 0.5:
        a, b = b, a
    n = rng.randint(3, 40) * 20
    rows = [["".join(sorted(x + y)) for y in b] for x in a]
    low = sum(v == "aa" for r in rows for v in r)
    facts = f"Two pea plants are crossed. One has the gene pair {a}, the other {b}. Each gives one of its two genes to a young plant. A is stronger than a: only plants with aa have white flowers. They have {n} young plants."
    return table("young plants", facts, "the square of the crossing: the genes of the first plant name the rows, those of the second the columns, and the pairs are filled in while you explain it (the capital letter first). Work out how many of the young plants we expect to have white flowers.", rows, row_names=list(a), col_names=list(b),
                 lines=[f"\\frac{{{low}}}{{4}} \\times {n} = {n4(low * n / 4)}"], works=[(low * n / 4, [low, 4, n])])


@picture("small_whole_numbers", ML, "professional")
def small_whole_numbers(rng):
    scale = rng.choice([0.1, 0.2, 0.25, 0.5])
    w = [round(rng.uniform(-7, 7) * scale, 2) for _ in range(6)]
    if any(abs(x / scale * 2 - round(x / scale * 2)) < 1e-6 and round(x / scale * 2) % 2 for x in w) or len(set(w)) < 6:
        return None
    ints = [round(x / scale) for x in w]
    back = [round(i * scale, 3) for i in ints]
    k = max(range(6), key=lambda i: abs(w[i] - back[i]))
    err = abs(w[k] - back[k])
    q = rng.randrange(6)
    if err < 0.01 or not ints[k] or not ints[q]:
        return None
    facts = f"Six weights of a model are {', '.join(n4(x) for x in w)}. To save memory they are stored as whole numbers: divide by the scale {scale} and round to the nearest whole number. To use them, multiply by the scale again."
    return table("weights", facts, "a table with three rows: the weights, the stored whole numbers and the values that come back, the last two filled in while you explain it. Work out the value that comes back for the weight with the largest error, and then that error.", [w, ints, back], row_names=["weight", "stored", "back"], given_rows=1,
                 lines=[f"{_s(ints[k])} \\times {scale} = {n4(back[k])}", f"{n4(max(w[k], back[k]))} - {_s(min(w[k], back[k]))} = {n4(round(err, 3))}"], works=[(back[k], [ints[k], scale]), (err, [w[k], back[k]])],
                 questions=[_cell(3, q + 1, f"{_s(ints[q])} \\times {scale} = {n4(back[q])}", back[q], [ints[q], scale])])


@picture("outer_product", ML, "undergraduate")
def outer_product(rng):
    n, m = rng.randint(3, 5), rng.randint(3, 5)
    b = [rng.choice([-2, -1, 1, 2, 3]) for _ in range(n)]
    a = [rng.choice([-2, -1, 1, 2, 4]) for _ in range(m)]
    out = [[x * y for y in a] for x in b]
    r, c = rng.randrange(n), rng.randrange(m)
    facts = f"A large change to a matrix can be written with few numbers: one column B = ({', '.join(map(str, b))}) and one row A = ({', '.join(map(str, a))}). Each entry of the change is the number of B in its row times the number of A in its column."
    return table("change", facts, "the whole matrix of the change, with the numbers of B as names of the rows and those of A as names of the columns, filled in while you explain it. Work out how many numbers must be stored with B and A, and how many the full matrix has.", out, row_names=[str(x) for x in b], col_names=[str(x) for x in a],
                 lines=[f"{n} + {m} = {n + m}", f"{n} \\times {m} = {n * m}"], works=[(n + m, [n, m]), (n * m, [n, m])], questions=[_cell(r + 1, c + 1, f"{_s(b[r])} \\times {_s(a[c])} = {out[r][c]}", out[r][c], [b[r], a[c]])])


@picture("loan_plan", "economics_finance", "undergraduate")
def loan_plan(rng):
    loan, rate, pay = rng.randint(4, 20) * 1000, rng.choice([5, 10, 20]), rng.choice([2000, 3000])
    rows, left = [], loan
    for _ in range(3):
        i = left * rate / 100
        rows.append([left, i, pay, left + i - pay])
        left += i - pay
        if left <= pay:
            return None
    if any(round(v, 1) != v for r in rows for v in r):
        return None
    r1, r2 = rows[1], rows[2]
    facts = f"A loan of {loan} rupees costs {rate} percent interest a year on what is still owed. At the end of every year {pay} rupees are paid back, after the interest is added."
    return table("loan", facts, "a table for three years with the columns \"start\", \"interest\", \"paid\" and \"end\", filled in year by year. Write the calculation of the interest and of the end in year 2.", rows, row_names=["year 1", "year 2", "year 3"], col_names=["start", "interest", "paid", "end"],
                 lines=[f"{n4(r1[0])} \\times {rate / 100:g} = {n4(r1[1])}", f"{n4(r1[0])} + {n4(r1[1])} - {pay} = {n4(r1[3])}"], works=[(r1[1], [r1[0], rate / 100]), (r1[3], [r1[0], r1[1], pay])],
                 questions=[_cell(3, 4, f"{n4(r2[0])} + {n4(r2[1])} - {pay} = {n4(r2[3])}", r2[3], [r2[0], r2[1], pay])])


@picture("stock_card", "business_accounting", "class_12")
def stock_card(rng):
    start, rows = rng.randint(20, 90), []
    left = start
    for _ in range(4):
        i, o = rng.randint(0, 40), rng.randint(5, 45)
        if left + i - o < 0:
            return None
        rows.append([left, i, o, left + i - o])
        left += i - o
    r, q = rng.sample(range(4), 2)

    def ln(k):
        return f"{rows[k][0]} + {rows[k][1]} - {rows[k][2]} = {rows[k][3]}"
    facts = f"A shop starts the week with {start} boxes. " + " ".join(f"On day {k + 1}, {x[1]} boxes come in and {x[2]} go out." for k, x in enumerate(rows))
    return table("stock", facts, f"a table with one row for each of the four days and the columns \"morning\", \"in\", \"out\" and \"evening\", filled in day by day. Write the calculation for the evening of day {r + 1}.", rows, row_names=[f"day {k}" for k in range(1, 5)], col_names=["morning", "in", "out", "evening"],
                 lines=[ln(r)], works=[(rows[r][3], rows[r][:3])], questions=[_cell(q + 1, 4, ln(q), rows[q][3], rows[q][:3])])


@picture("truth_table", "proof_discrete_maths", "undergraduate")
def truth_table(rng):
    forms = {"P and (not Q)": lambda p, q: p and not q, "(not P) or Q": lambda p, q: not p or q, "(P or Q) and not (P and Q)": lambda p, q: p != q, "not (P or Q)": lambda p, q: not (p or q), "(not P) or (not Q)": lambda p, q: not (p and q), "P or (not Q)": lambda p, q: p or not q}
    (f1, a), (f2, b) = rng.sample(list(forms.items()), 2)
    order = rng.choice([[(1, 1), (1, 0), (0, 1), (0, 0)], [(0, 0), (0, 1), (1, 0), (1, 1)]])
    rows = [[p, q, int(a(p, q)), int(b(p, q))] for p, q in order]
    same = sum(r[2] == r[3] for r in rows)
    facts = f"P and Q are two statements that are true (1) or false (0). The first formula is {f1}. The second formula is {f2}."
    return table("truth table", facts, f"the truth table with the columns P, Q, \"first\" and \"second\" and the rows (P, Q) in the order {', '.join(str(o) for o in order)}. Fill in the two formulas while you explain them. Then write the share of rows in which they agree as a fraction and as a decimal number.", rows, col_names=["P", "Q", "first", "second"], given_cols=2,
                 lines=[f"\\frac{{{same}}}{{4}} = {n4(same / 4)}"], works=[(same / 4, [same, 4])])


@picture("letter_pairs", "language_literature_writing", "undergraduate")
def letter_pairs(rng):
    words = rng.sample(["low", "lower", "slow", "glow", "new", "newer", "news", "wet", "wetter", "let", "letter", "better"], 3)
    n = [rng.randint(2, 9) for _ in words]
    count: dict[str, list[tuple[int, int]]] = {}
    for i, w in enumerate(words):
        for a, b in zip(w, w[1:]):
            count.setdefault(a + b, []).append((i, n[i]))
    rows, pairs = [], sorted(count, key=lambda p: (-sum(c for _, c in count[p]), p))[:4]
    for p in pairs:
        by = [sum(c for i, c in count[p] if i == k) for k in range(3)]
        rows.append([*by, sum(by)])
    if rows[0][3] == rows[1][3] or sum(x > 0 for x in rows[0][:3]) < 2:
        return None
    facts = f"A program learns which letters often stand together. In a text, " + ", ".join(f"\"{w}\" appears {k} times" for w, k in zip(words, n)) + ". For a pair of neighbouring letters it counts how often the pair appears in the whole text."
    return table("pairs", facts, f"a table with the rows {', '.join(pairs)}, one column for each of the three words and a last column \"all\", filled in while you count. Write the sum for the pair that is joined first, the most frequent one.", rows, row_names=pairs, col_names=[*words, "all"],
                 lines=[" + ".join(str(x) for x in rows[0][:3]) + f" = {rows[0][3]}"], works=[(rows[0][3], [x for x in rows[0][:3] if x])], questions=[{**_cell(1, 4, " + ".join(str(x) for x in rows[0][:3]) + f" = {rows[0][3]}", rows[0][3], [x for x in rows[0][:3] if x]), "q": f"Where does the number for \"{pairs[0]}\" in the last column come from?"}])


@picture("nearest_text", ML, "professional")
def nearest_text(rng):
    q = [rng.randint(1, 4), rng.randint(0, 4)]
    docs = [[rng.randint(0, 5), rng.randint(0, 5)] for _ in range(3)]
    if any(d == [0, 0] for d in docs):
        return None
    rows = []
    for d in docs:
        dot = sum(a * b for a, b in zip(q, d))
        ln = math.hypot(*q) * math.hypot(*d)
        rows.append([dot, f"{ln:.3f}", f"{dot / ln:.3f}"])
    sims = [float(r[2]) for r in rows]
    if len(set(sims)) < 3 or min(sims) < 0.05:
        return None
    k = sims.index(max(sims))
    j = rng.randrange(3)
    facts = f"A search system compares a question with three texts. The vector of the question is ({q[0]}, {q[1]}). " + " ".join(f"Text {i} has ({d[0]}, {d[1]})." for i, d in enumerate(docs, 1)) + " The similarity is the dot product divided by the product of the two lengths."
    return table("similarity", facts, "a table with one row for each text and the columns \"dot\", \"lengths\" (their product) and \"similarity\", with three decimals, filled in while you explain it. Write the division for the best text.", rows, row_names=["text 1", "text 2", "text 3"], col_names=["dot", "lengths", "similarity"],
                 lines=[f"\\frac{{{rows[k][0]}}}{{{rows[k][1]}}} \\approx {rows[k][2]}"], works=[(sims[k], [rows[k][0], float(rows[k][1])])], questions=[_cell(j + 1, 1, _dot_line(q, docs[j], rows[j][0]), rows[j][0], [*q, *docs[j]])])
