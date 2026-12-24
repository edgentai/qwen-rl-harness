"""Scenes that are schedules, networks and amounts."""

from __future__ import annotations

import heapq
import random

from qwen_rl.generator.pictures.core import Scene, amounts, n4, network, picture, schedule

ML, SYS, DS = "machine_learning_ai", "systems_engineering", "programming_algorithms"


# ── time ────────────────────────────────────────────────────────────────────

@picture("copies_answer", SYS, "professional")
def copies_answer(rng):
    n = 3
    t = [rng.randint(2, 12) * 5 for _ in range(n - 1)] + [rng.randint(16, 40) * 5]
    rng.shuffle(t)
    if len(set(t)) < 3:
        return None
    need = rng.choice([1, 2])
    done = sorted(t)[need - 1]
    names = ["copy A", "copy B", "copy C"]
    facts = f"A client writes a value to three copies of a database, to all of them at the same moment. " + " ".join(f"{a[0].upper() + a[1:]} confirms after {x} ms." for a, x in zip(names, t)) + f" The client goes on as soon as {need} of the three {'has' if need == 1 else 'have'} confirmed."
    return schedule("Who confirms when", facts, "one lane for each copy with its waiting time drawn to scale from 0, and a lane \"client\" with the time the client waits. Work out how much sooner the client goes on than if it had to wait for all three.", {**{a: [(0, x, f"{x} ms")] for a, x in zip(names, t)}, "client": [(0, done, "waits")]}, "ms",
                    lines=[f"{max(t)} - {done} = {max(t) - done}"], works=[(max(t) - done, [max(t), done])])


@picture("layers_in_line", ML, "masters_phd")
def layers_in_line(rng):
    k, m, t = rng.randint(3, 4), rng.randint(3, 4), rng.randint(2, 9)
    lanes = {f"chip {i + 1}": [((i + j) * t, (i + j + 1) * t, f"part {j + 1}") for j in range(m)] for i in range(k)}
    end = (k + m - 1) * t
    facts = f"A model is too large for one chip, so its layers are spread over {k} chips, one group of layers behind the other. A batch is cut into {m} parts. Every chip needs {t} ms for one part and hands it to the next chip at once. A chip works on one part at a time, and part 1 starts at 0 on chip 1."
    return schedule("Parts on their way", facts, f"one lane for each chip with all parts drawn to scale. Work out when the last part leaves the last chip, and how long it would take if only one part were in the machine at any time.", lanes, "ms",
                    lines=[f"({k} + {m} - 1) \\times {t} = {end}", f"{k} \\times {m} \\times {t} = {k * m * t}"], works=[(end, [k, m, t]), (k * m * t, [k, m, t])])


def _jobs(rng, n):
    return dict(zip(["job A", "job B", "job C", "job D"], [rng.randint(1, 9) for _ in range(n)]))


@picture("one_after_another", SYS, "undergraduate")
def one_after_another(rng):
    jobs = _jobs(rng, rng.randint(3, 4))
    short = rng.random() < 0.5
    if len(set(jobs.values())) < len(jobs):
        return None
    order = sorted(jobs, key=jobs.get) if short else list(jobs)
    at, lanes, ends = 0, {}, {}
    for j in order:
        lanes[j], at = [(at, at + jobs[j], j[-1])], at + jobs[j]
        ends[j] = at
    lanes = {j: lanes[j] for j in jobs}
    starts = [ends[j] - jobs[j] for j in order]
    mean = sum(starts) / len(jobs)
    facts = f"A processor runs one job at a time and never stops a job once it runs. All jobs are there at time 0: " + ", ".join(f"{j} needs {v} ms" for j, v in jobs.items()) + (". It always takes the shortest job that is left." if short else ". It takes them in this order.")
    return schedule("Jobs on one processor", facts, "one lane for each job, with the time in which it runs drawn to scale. Work out the mean waiting time before a job starts.", lanes, "ms",
                    lines=[f"\\frac{{{' + '.join(map(str, starts))}}}{{{len(jobs)}}} \\approx {n4(mean)}"], works=[(mean, [*starts, len(jobs)])])


@picture("taking_turns", SYS, "undergraduate")
def taking_turns(rng):
    q = rng.randint(2, 4)
    jobs = _jobs(rng, 3)
    left, at, lanes, line = dict(jobs), 0, {j: [] for j in jobs}, list(jobs)
    while line:
        j = line.pop(0)
        d = min(q, left[j])
        lanes[j].append((at, at + d, j[-1]))
        at += d
        left[j] -= d
        if left[j]:
            line.append(j)
    if sum(map(len, lanes.values())) < 5 or sum(map(len, lanes.values())) > 9:
        return None
    last = max(lanes, key=lambda j: lanes[j][-1][1])
    facts = f"A processor lets jobs take turns. All are there at time 0 in the order job A, job B, job C: " + ", ".join(f"{j} needs {v} ms" for j, v in jobs.items()) + f". A job runs for at most {q} ms and then goes to the end of the line if it is not finished. If a job finishes early, the next one starts at once."
    return schedule("Taking turns", facts, "one lane for each job, with every stretch in which it runs drawn to scale. Work out when everything is finished, from the times the jobs need.", lanes, "ms", lines=[f"{' + '.join(str(v) for v in jobs.values())} = {at}"], works=[(at, list(jobs.values()))],
                    questions=[{"q": "Which job is finished last, and how long was it in the system without running?", "mark": [last], "lines": [f"{at} - {jobs[last]} = {at - jobs[last]}"], "works": [(at - jobs[last], [at, jobs[last]])]}])


@picture("waiting_together", DS, "professional")
def waiting_together(rng):
    names = rng.choice([["weather", "news", "mail"], ["prices", "stock", "reviews"], ["map", "traffic", "photos"]])
    send, waits = rng.randint(1, 4), [rng.randint(8, 40) for _ in range(3)]
    lanes = {n: [(i * send, (i + 1) * send, "ask"), ((i + 1) * send, (i + 1) * send + w, "wait")] for i, (n, w) in enumerate(zip(names, waits))}
    end = max((i + 1) * send + w for i, w in enumerate(waits))
    one = 3 * send + sum(waits)
    facts = f"A program with a single thread needs answers from three servers, called {', '.join(names)}. Sending a request keeps the thread busy for {send} ms. Then the server needs {waits[0]}, {waits[1]} and {waits[2]} ms, in this order. The thread sends the second request as soon as the first is out, and then the third. It does not wait in between."
    return schedule("One thread, three answers", facts, "one lane for each server with two bars drawn to scale: \"ask\" while the thread sends, and \"wait\" until the answer is there. Work out how long it would take if the thread waited for each answer before it sent the next request.", lanes, "ms",
                    lines=[f"3 \\times {send} + {' + '.join(map(str, waits))} = {one}", f"{one} - {end} = {one - end}"], works=[(one, [3, send, *waits])])


@picture("cooking_plan", "practical_skills", "class_9_10")
def cooking_plan(rng):
    d = {"chop": rng.randint(5, 15), "boil water": rng.randint(6, 14), "cook pasta": rng.randint(8, 12), "make sauce": rng.randint(10, 25), "set table": rng.randint(3, 8)}
    s = {"chop": 0, "boil water": 0}
    s["cook pasta"], s["make sauce"] = d["boil water"], d["chop"]
    ready = max(s["cook pasta"] + d["cook pasta"], s["make sauce"] + d["make sauce"])
    s["set table"] = ready
    if s["cook pasta"] + d["cook pasta"] == s["make sauce"] + d["make sauce"]:
        return None
    end = ready + d["set table"]
    way = ["boil water", "cook pasta", "set table"] if ready == s["cook pasta"] + d["cook pasta"] else ["chop", "make sauce", "set table"]
    facts = "Friends cook together, and each task starts as early as it can. " + " ".join(f"\"{k}\" takes {v} minutes." for k, v in d.items()) + " The pasta can only go in when the water boils. The sauce needs the chopped vegetables. The table is set when both pasta and sauce are ready. Everything else can start at 0."
    return schedule("Cooking together", facts, "one lane for each of the five tasks, drawn to scale and as early as possible. Work out when the meal is on the table, from the tasks that nobody can hurry.", {k: [(s[k], s[k] + v, f"{v}")] for k, v in d.items()}, "min",
                    lines=[" + ".join(str(d[w]) for w in way) + f" = {end}"], works=[(end, [d[w] for w in way])])


@picture("building_plan", "business_accounting", "professional")
def building_plan(rng):
    d = {"plan": rng.randint(2, 6), "ground": rng.randint(2, 5), "walls": rng.randint(4, 9), "windows": rng.randint(1, 4), "roof": rng.randint(2, 5), "wiring": rng.randint(2, 8), "paint": rng.randint(1, 4)}
    before = {"plan": [], "ground": ["plan"], "walls": ["ground"], "windows": ["plan"], "roof": ["walls"], "wiring": ["walls", "windows"], "paint": ["roof", "wiring"]}
    s, e = {}, {}
    for k in d:
        s[k] = max([e[b] for b in before[k]], default=0)
        e[k] = s[k] + d[k]
    if d["roof"] == d["wiring"] or e["windows"] > e["walls"]:
        return None
    way = ["plan", "ground", "walls", max(("roof", "wiring"), key=d.get), "paint"]
    slack = abs(d["roof"] - d["wiring"])
    facts = "A small house is built in seven tasks. " + " ".join(f"\"{k}\" takes {v} weeks" + (f" and starts when {' and '.join(before[k])} {'are' if len(before[k]) > 1 else 'is'} done." if before[k] else " and comes first.") for k, v in d.items()) + " Every task starts as early as it can."
    return schedule("From plan to paint", facts, "one lane for each task, drawn to scale and as early as possible. Work out how many weeks the house takes, from the tasks that hold up everything after them.", {k: [(s[k], e[k], f"{v}")] for k, v in d.items()}, "weeks",
                    lines=[" + ".join(str(d[w]) for w in way) + f" = {e['paint']}", f"{max(d['roof'], d['wiring'])} - {min(d['roof'], d['wiring'])} = {slack}"], works=[(e["paint"], [d[w] for w in way])])


@picture("loader_and_chip", ML, "professional")
def loader_and_chip(rng):
    load, train = rng.randint(3, 9), rng.randint(2, 8)
    if load == train:
        return None
    n = 3
    ls, ts, end = [], [], 0
    for i in range(n):
        ls.append((i * load, (i + 1) * load, f"batch {i + 1}"))
        b = max(end, (i + 1) * load)
        ts.append((b, b + train, f"batch {i + 1}"))
        end = b + train
    facts = f"The loader prepares batches of data one after the other without a pause, and needs {load} ms for each. The chip trains on a batch as soon as the batch is ready and the chip is free, and needs {train} ms. The loader starts at 0. We look at three batches."
    line = f"3 \\times {load} + {train} = {end}" if load > train else f"{load} + 3 \\times {train} = {end}"
    return schedule("Who waits for whom", facts, "two lanes, \"loader\" and \"chip\", with the three batches drawn to scale. Work out when the third batch is trained.", {"loader": ls, "chip": ts}, "ms", lines=[line], works=[(end, [3, load, train])])


@picture("batch_in_step", ML, "professional")
def batch_in_step(rng):
    pre = rng.randint(2, 6)
    n = [rng.randint(3, 20) for _ in range(3)]
    if len(set(n)) < 3:
        return None
    names = ["user 1", "user 2", "user 3"]
    idle = sum(max(n) - x for x in n)
    facts = f"A server answers three users in one batch. First it reads all three prompts together, which takes {pre} steps. Then every step gives each user one more word. The answers have {n[0]}, {n[1]} and {n[2]} words. The batch is over when the longest answer is finished, and places that are done stay empty until then."
    return schedule("Three users in one batch", facts, "one lane for each user with two bars drawn to scale in steps: \"read\" for the prompt and \"write\" for the words. Work out how many places stay empty in all because the short answers must wait for the longest.", {a: [(0, pre, "read"), (pre, pre + x, "write")] for a, x in zip(names, n)}, "steps",
                    lines=[" + ".join(f"({max(n)} - {x})" for x in n if x != max(n)) + f" = {idle}"], works=[(idle, [max(n), *[x for x in n if x != max(n)]])])


@picture("reigns", "history_politics", "class_9_10")
def reigns(rng):
    y = rng.randint(1100, 1700)
    a, b, c = (rng.randint(8, 45) for _ in range(3))
    gap = rng.randint(2, 9)
    names = rng.sample(["Aldric", "Mirela", "Tovan", "Isande", "Berel", "Odila"], 3)
    war = (y + a - rng.randint(2, min(7, a - 1)), y + a + gap + rng.randint(2, b - 1))
    facts = f"In an invented kingdom, {names[0]} ruled from {y} to {y + a}. Then the throne was empty for {gap} years. {names[1]} ruled for the next {b} years, and {names[2]} followed at once for {c} years. A war lasted from {war[0]} to {war[1]}."
    return schedule("Who ruled when", facts, "one lane for each ruler and a lane \"war\", drawn to scale in years. Work out how long the war lasted.", {names[0]: [(y, y + a, f"{a}")], names[1]: [(y + a + gap, y + a + gap + b, f"{b}")], names[2]: [(y + a + gap + b, y + a + gap + b + c, f"{c}")], "war": [(*war, "war")]}, "years",
                    lines=[f"{war[1]} - {war[0]} = {war[1] - war[0]}"], works=[(war[1] - war[0], list(war))])


@picture("relay_race", "physics", "class_9_10")
def relay_race(rng):
    names = rng.sample(["Asha", "Ravi", "Noor", "Tom", "Wei", "Elena"], 3)
    v = [rng.choice([2, 4, 5, 8]) for _ in range(3)]
    dist = [rng.randint(2, 10) * 40 for _ in range(3)]
    t = [d // s for d, s in zip(dist, v)]
    at = [0, t[0], t[0] + t[1]]
    end = sum(t)
    mean = sum(dist) / end
    facts = " ".join(f"{n} runs {d} m at {s} m/s." for n, d, s in zip(names, dist, v)) + " They run one after the other and lose no time when they change."
    return schedule("The relay", facts, "one lane for each runner, drawn to scale in seconds. Work out the time of the first runner, and the mean speed of the whole team.", {n: [(a, a + x, f"{x} s")] for n, a, x in zip(names, at, t)}, "s",
                    lines=[f"\\frac{{{dist[0]}}}{{{v[0]}}} = {t[0]}", f"\\frac{{{' + '.join(map(str, dist))}}}{{{' + '.join(map(str, t))}}} \\approx {n4(mean)}"], works=[(t[0], [dist[0], v[0]]), (mean, [*dist, *t])])


# ── networks ────────────────────────────────────────────────────────────────

_AT = {"A": (0, 1), "B": (1.6, 0), "C": (1.6, 2), "D": (3.2, 0), "E": (3.2, 2), "F": (4.8, 1)}
_EDGES = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "E"), ("D", "F"), ("E", "F"), ("B", "C"), ("D", "E"), ("B", "E")]


def _roads(rng, lo=1, hi=12):
    keep = _EDGES[:6] + rng.sample(_EDGES[6:], rng.randint(1, 3))
    return [(a, b, rng.randint(lo, hi)) for a, b in keep]


def _near(edges):
    out: dict[str, list[tuple[str, int]]] = {}
    for a, b, w in edges:
        out.setdefault(a, []).append((b, w))
        out.setdefault(b, []).append((a, w))
    return {k: sorted(v) for k, v in out.items()}


def _say_edges(edges, word="km"):
    return ", ".join(f"{a} and {b} ({w} {word})" for a, b, w in edges)


@picture("shortest_way", DS, "undergraduate")
def shortest_way(rng):
    edges = _roads(rng)
    near = _near(edges)
    dist, back, heap = {"A": 0}, {}, [(0, "A")]
    ways = {"A": 1}
    while heap:
        d, n = heapq.heappop(heap)
        if d > dist[n]:
            continue
        for m, w in near[n]:
            if d + w < dist.get(m, 1e9):
                dist[m], back[m], ways[m] = d + w, n, ways[n]
                heapq.heappush(heap, (d + w, m))
            elif d + w == dist[m] and back.get(m) != n:
                ways[m] += ways[n]
    if ways["F"] != 1:
        return None
    path = ["F"]
    while path[-1] != "A":
        path.append(back[path[-1]])
    path.reverse()
    w = {frozenset(e[:2]): e[2] for e in edges}
    legs = [w[frozenset(p)] for p in zip(path, path[1:])]
    if len(legs) < 3:
        return None
    facts = f"Six towns are joined by roads: {_say_edges(edges)}. We want the shortest way from A to F."
    return network("The shortest way", facts, "all towns and roads, with the length on every road. Then go over the shortest way from A to F, road by road, and work out its length.", _AT, [(a, b, str(x)) for a, b, x in edges], walk=list(zip(path, path[1:])),
                   lines=[" + ".join(map(str, legs)) + f" = {sum(legs)}"], works=[(sum(legs), legs)], questions=_who_is_next(near))


def _who_is_next(near):
    n = min((k for k in near if len(near[k]) in (2, 3)), default=None)
    return [{"q": f"Which roads start at {n}?", "links": [[n, m] for m, _ in near[n]]}] if n else []


@picture("cheapest_cables", "proof_discrete_maths", "undergraduate")
def cheapest_cables(rng):
    edges = _roads(rng, 1, 20)
    if len({w for *_, w in edges}) < len(edges):
        return None
    root = {n: n for n in _AT}

    def top(n):
        while root[n] != n:
            n = root[n]
        return n
    tree = []
    for a, b, w in sorted(edges, key=lambda e: e[2]):
        if top(a) != top(b):
            root[top(a)] = top(b)
            tree.append((a, b, w))
    ws = [w for *_, w in tree]
    facts = f"Six houses can be joined by cables. These cables are possible, with their price: {_say_edges(edges, 'coins')}. All houses must be connected in the end, directly or over other houses, as cheaply as possible."
    return network("The cheapest net", facts, "all houses and all possible cables with their prices. Then go over the cables that are bought, one by one, starting with the cheapest, and work out the total price.", _AT, [(a, b, str(w)) for a, b, w in edges], walk=[(a, b) for a, b, _ in tree],
                   lines=[" + ".join(map(str, ws)) + f" = {sum(ws)}"], works=[(sum(ws), ws)], questions=_who_is_next(_near(edges)))


def _plain_graph(rng):
    keep = _EDGES[:6] + rng.sample(_EDGES[6:], rng.randint(1, 3))
    names = dict(zip("ABCDEF", rng.sample("ABCDEFGHKLMP", 6)))
    at = {names[k]: v for k, v in _AT.items()}
    edges = [(names[a], names[b]) for a, b in keep]
    near: dict[str, list[str]] = {}
    for a, b in edges:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    return at, edges, {k: sorted(v) for k, v in near.items()}, rng.choice([names["A"], names["C"], names["F"], names["B"]])


@picture("wide_search", DS, "undergraduate")
def wide_search(rng):
    at, edges, near, s = _plain_graph(rng)
    order, tree, line, depth = [s], [], [s], {s: 0}
    while line:
        n = line.pop(0)
        for m in near[n]:
            if m not in depth:
                depth[m] = depth[n] + 1
                order.append(m)
                line.append(m)
                tree.append((n, m))
    facts = f"A graph has the edges {', '.join(f'{a} and {b}' for a, b in edges)}. We search it level by level: from {s} first to all neighbours, then to their neighbours that are still new. Neighbours are always taken in the order of the alphabet."
    return network("Level by level", facts, "the graph, and over it the edges on which a new node is found, one after the other. At the end write one line with all nodes in the order in which they are found.", at, edges, walk=tree, order=order, lines=[f"\\text{{order: {' '.join(order)}}}"],
                   questions=[{"q": f"Who are the neighbours of {s}?", "links": [[s, m] for m in near[s]]}])


@picture("deep_search", DS, "undergraduate")
def deep_search(rng):
    at, edges, near, s = _plain_graph(rng)
    order, tree = [], []

    def go(n, came=None):
        order.append(n)
        if came:
            tree.append((came, n))
        for m in near[n]:
            if m not in order:
                go(m, n)
    go(s)
    facts = f"A graph has the edges {', '.join(f'{a} and {b}' for a, b in edges)}. We search it as deep as possible: from {s} always on to the first neighbour that is still new, and back only when there is none. Neighbours are always taken in the order of the alphabet."
    return network("As deep as possible", facts, "the graph, and over it the edges on which a new node is found, one after the other. At the end write one line with all nodes in the order in which they are found.", at, edges, walk=tree, order=order, lines=[f"\\text{{order: {' '.join(order)}}}"],
                   questions=[{"q": f"Who are the neighbours of {s}?", "links": [[s, m] for m in near[s]]}])


@picture("search_tree", DS, "undergraduate")
def search_tree(rng):
    keys = rng.sample(range(2, 99), rng.randint(6, 8))
    kids: dict[int, dict[str, int]] = {keys[0]: {}}
    up: dict[int, int] = {}
    for k in keys[1:]:
        n = keys[0]
        while True:
            side = "l" if k < n else "r"
            if side not in kids[n]:
                kids[n][side], kids[k], up[k] = k, {}, n
                break
            n = kids[n][side]
    x = keys[-1]
    path = [x]
    while path[-1] != keys[0]:
        path.append(up[path[-1]])
    path.reverse()
    depth = {keys[0]: 0}
    for k in keys[1:]:
        depth[k] = depth[up[k]] + 1
    if not 3 <= len(path) <= 5 or max(depth.values()) > 4:
        return None
    line = sorted(keys)
    at = {str(k): (line.index(k) * 0.9, depth[k] * 1.1) for k in keys}
    facts = f"The numbers {', '.join(map(str, keys))} are put into a binary search tree one after the other, in this order. Smaller numbers go to the left, larger ones to the right, and a number sits down at the first free place."
    return network("The search tree", facts, f"the finished tree, with arrows from a parent to its children. Then go over the way on which {x} is found, starting at the top.", at, [(str(up[k]), str(k)) for k in keys[1:]], directed=True, walk=[(str(a), str(b)) for a, b in zip(path, path[1:])],
                   questions=[{"q": f"What hangs directly below {n}?", "links": [[str(n), str(c)] for c in kids[n].values()]} for n in keys if len(kids[n]) == 2][:1])


@picture("greedy_neighbours", ML, "professional")
def greedy_neighbours(rng):
    base = {"A": 60, "B": 45, "C": 48, "D": 22, "E": 28, "F": 9}
    d = {k: max(1, v + rng.randint(-7, 7)) for k, v in base.items()}
    keep = _EDGES[:6] + rng.sample(_EDGES[6:], rng.randint(1, 3))
    if len(set(d.values())) < 6:
        return None
    near: dict[str, list[str]] = {}
    for a, b in keep:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    path = ["A"]
    while (m := min(near[path[-1]], key=d.get)) and d[m] < d[path[-1]]:
        path.append(m)
    if len(path) < 3:
        return None
    seen = sorted({x for p in path for x in near[p]} | {"A"})
    facts = f"To find the stored vector that is nearest to a question, a search walks through a graph of neighbours. The distances to the question are " + ", ".join(f"{k} {v}" for k, v in d.items()) + f". The neighbours are {', '.join(f'{a} and {b}' for a, b in keep)}. The search starts at A, always steps to the neighbour with the smallest distance, and stops when no neighbour is nearer than where it stands."
    return network("From neighbour to neighbour", facts, "the graph with the distance written at every node, and over it the steps of the search. Work out by how much the distance shrinks from the start to the end.", _AT, keep, notes={k: str(v) for k, v in d.items()}, need_notes={k: v for k, v in d.items()},
                   walk=list(zip(path, path[1:])), lines=[f"{d['A']} - {d[path[-1]]} = {d['A'] - d[path[-1]]}"], works=[(d["A"] - d[path[-1]], [d["A"], d[path[-1]]])], questions=[{"q": "Which nodes did the search compare at its first step?", "links": [["A", m] for m in near["A"]]}] if len(seen) else [])


@picture("values_and_slopes", "calculus_analysis", "undergraduate")
def values_and_slopes(rng):
    x, w, b, t = rng.choice([-3, -2, 2, 3, 4]), rng.choice([-2, -1, 2, 3]), rng.randint(-4, 5), rng.randint(-5, 9)
    p, s = w * x, w * x + b
    e = s - t
    if not e or not s:
        return None
    loss = e * e
    gw = 2 * e * x

    def f(v):
        return str(v) if v >= 0 else f"({v})"
    at = {"w": (0, 0), "x": (0, 1.6), "p": (1.5, 0.8), "b": (1.5, 2.2), "s": (3, 1.2), "t": (3, 2.6), "e": (4.5, 1.6), "L": (6, 1.6)}
    edges = [("w", "p"), ("x", "p"), ("p", "s"), ("b", "s"), ("s", "e"), ("t", "e"), ("e", "L")]
    vals = {"w": w, "x": x, "p": p, "b": b, "s": s, "t": t, "e": e, "L": loss}
    facts = f"A tiny model works in single steps: p = w times x, s = p plus b, e = s minus t, and the loss L is e squared. Now x = {x}, w = {w}, b = {b} and the target t = {t}."
    return network("Forward, then back", facts, "the steps as a graph, with an arrow from every value to what is made of it and the value written at every node. Then go back over the arrows from L to w (that is, over the arrows e to L, s to e, p to s and w to p), and work out the slope of L with respect to w by multiplying the slopes on the way.", at, edges, directed=True,
                   notes={k: str(v) for k, v in vals.items()}, need_notes={k: v for k, v in vals.items()}, walk=[("e", "L"), ("s", "e"), ("p", "s"), ("w", "p")],
                   lines=[f"{f(e)}^2 = {loss}", f"2 \\times {f(e)} \\times 1 \\times 1 \\times {f(x)} = {gw}"], works=[(gw, [2, e, x])], questions=[{"q": "What is e made of?", "links": [["s", "e"], ["t", "e"]]}])


@picture("chances_tree", "probability_statistics", "class_12")
def chances_tree(rng):
    a, b, c = rng.randint(1, 9) / 10, rng.randint(1, 9) / 10, rng.randint(1, 9) / 10
    if b == c:
        return None
    n1, n2, good, bad = rng.choice([("rain", "dry", "late", "on time"), ("new", "old", "fails", "works"), ("train", "bus", "seat", "stands")])
    p = a * b + (1 - a) * c
    at = {"start": (0, 1.5), n1: (1.8, 0.5), n2: (1.8, 2.5), f"{good} 1": (3.8, 0), f"{bad} 1": (3.8, 1), f"{good} 2": (3.8, 2), f"{bad} 2": (3.8, 3)}
    edges = [("start", n1, n4(a)), ("start", n2, n4(1 - a)), (n1, f"{good} 1", n4(b)), (n1, f"{bad} 1", n4(1 - b)), (n2, f"{good} 2", n4(c)), (n2, f"{bad} 2", n4(1 - c))]
    facts = f"A thing starts out as \"{n1}\" with probability {n4(a)}, otherwise as \"{n2}\". In the case \"{n1}\" the end is \"{good}\" with probability {n4(b)}, in the case \"{n2}\" with probability {n4(c)}. Otherwise the end is \"{bad}\". In the tree, the ends after \"{n1}\" are called \"{good} 1\" and \"{bad} 1\", those after \"{n2}\" \"{good} 2\" and \"{bad} 2\"."
    return network("Tree of chances", facts, f"the tree from start to the four ends, with the probability on every arrow. Go over the two ways that end in \"{good}\", and work out the probability of \"{good}\" from both of them.", at, edges, directed=True, walk=[("start", n1), (n1, f"{good} 1"), ("start", n2), (n2, f"{good} 2")],
                   lines=[f"{n4(a)} \\times {n4(b)} + {n4(1 - a)} \\times {n4(c)} = {n4(p)}"], works=[(p, [a, b, 1 - a, c])], questions=[{"q": f"What can happen after \"{n2}\"?", "links": [[n2, f"{good} 2"], [n2, f"{bad} 2"]]}])


@picture("course_order", "practical_skills", "undergraduate")
def course_order(rng):
    names = rng.choice([["algebra", "calculus", "statistics", "coding", "data", "project"], ["letters", "grammar", "reading", "essay", "speech", "exam"], ["notes", "chords", "rhythm", "songs", "band", "concert"]])
    t = [rng.randint(2, 9) for _ in names]
    a, b, c, d, e, f = names
    before = {b: [a], c: [a], d: [b], e: [c, b], f: [d, e]}
    end, back = {a: t[0]}, {}
    for n, w in zip(names[1:], t[1:]):
        m = max(before[n], key=end.get)
        if [end[x] for x in before[n]].count(end[m]) > 1:
            return None
        end[n], back[n] = end[m] + w, m
    path = [f]
    while path[-1] != a:
        path.append(back[path[-1]])
    path.reverse()
    w = dict(zip(names, t))
    at = dict(zip(names, [(0, 1.2), (2, 0.2), (2, 2.2), (4, 0.2), (4, 2.2), (6, 1.2)]))
    facts = " ".join(f"\"{n}\" takes {x} weeks" + (f" and needs {' and '.join(before[n])} first." if n in before else " and needs nothing.") for n, x in zip(names, t)) + " Several can be done at the same time."
    return network("What comes before what", facts, "the six courses as a graph, with an arrow from each course to those that need it and its weeks written at every node. Then go over the longest chain from the first to the last course, and work out the shortest time in which everything can be done.", at, [(x, n) for n in names[1:] for x in before[n]],
                   directed=True, notes={n: str(x) for n, x in w.items()}, need_notes=dict(w), walk=list(zip(path, path[1:])), lines=[" + ".join(str(w[n]) for n in path) + f" = {end[f]}"], works=[(end[f], [w[n] for n in path])], questions=[{"q": f"What must be done before {f}?", "links": [[d, f], [e, f]]}])


@picture("trade_routes", "geography_places", "class_9_10")
def trade_routes(rng):
    names = rng.sample(["Harbour", "Market", "Bridge", "Mill", "Castle", "Forest", "Quarry", "Monastery"], 5)
    a, b, c, d, e = names
    at = dict(zip(names, [(0, 1), (1.8, 0), (1.8, 2), (3.6, 1), (5.4, 1)]))
    ws = [rng.randint(3, 25) for _ in range(5)]
    edges = [(a, b, ws[0]), (a, c, ws[1]), (b, d, ws[2]), (c, d, ws[3]), (d, e, ws[4])]
    up, down = ws[0] + ws[2], ws[1] + ws[3]
    if up == down:
        return None
    path = [a, b if up < down else c, d, e]
    legs = [ws[0], ws[2], ws[4]] if up < down else [ws[1], ws[3], ws[4]]
    facts = f"A carrier takes goods from {a} to {e}. There are paths between " + ", ".join(f"{x} and {y} ({w} km)" for x, y, w in edges) + "."
    return network("The carrier's way", facts, f"the places and paths with their lengths. Then go over the shorter way from {a} to {e}, and work out its length and how much longer the other way is.", at, [(x, y, str(w)) for x, y, w in edges], walk=list(zip(path, path[1:])),
                   lines=[" + ".join(map(str, legs)) + f" = {sum(legs)}", f"{max(up, down) + ws[4]} - {sum(legs)} = {abs(up - down)}"], works=[(sum(legs), legs), (abs(up - down), [max(up, down) + ws[4], sum(legs)])], questions=[{"q": f"Which paths start at {a}?", "links": [[a, b], [a, c]]}])


# ── amounts ─────────────────────────────────────────────────────────────────

@picture("training_memory", ML, "masters_phd")
def training_memory(rng):
    p, act = rng.choice([1, 2, 3, 7, 8, 13]), rng.randint(3, 40)
    b = rng.choice([2, 4])
    w, g, o = p * b, p * b, p * 8
    total = w + g + o + act
    facts = f"A model with {p} billion parameters is trained on one chip. Weights and gradients take {b} bytes for each parameter. The optimizer keeps two numbers of 4 bytes for each parameter. The stored activations take {act} GB. One billion bytes is one GB."
    return amounts("What fills the memory", facts, "one bar each for weights, gradients, optimizer and activations, in GB, on an axis that starts at zero. Work out the bar of the optimizer and the total.", {"weights": w, "gradients": g, "optimizer": o, "activations": act}, "GB",
                   lines=[f"{p} \\times 2 \\times 4 = {o}", f"{w} + {g} + {o} + {act} = {total}"], works=[(o, [p, 2, 4]), (total, [w, g, o, act])])


@picture("cache_for_users", ML, "professional")
def cache_for_users(rng):
    per, toks = rng.choice([100, 125, 200, 250, 500]), [rng.randint(2, 32) * 1000 for _ in range(3)]
    if len(set(toks)) < 3:
        return None
    gb = [per * t / 1e6 for t in toks]
    free = rng.choice([12, 16, 24])
    if sum(gb) >= free:
        return None
    facts = f"A server that runs a language model keeps {per} KB for every token of a conversation. Three users talk to it at the same time: user 1 has {toks[0]} tokens, user 2 has {toks[1]} and user 3 has {toks[2]}. After the weights are loaded, {free} GB are free (1 GB = 1000000 KB)."
    return amounts("Memory for each user", facts, "one bar each for user 1, user 2 and user 3, in GB, on an axis that starts at zero. Work out the bar of user 1 and how many GB are still free.", {f"user {i + 1}": v for i, v in enumerate(gb)}, "GB",
                   lines=[f"\\frac{{{per} \\times {toks[0]}}}{{1000000}} = {n4(gb[0])}", f"{free} - ({' + '.join(n4(v) for v in gb)}) = {n4(free - sum(gb))}"], works=[(gb[0], [per, toks[0]]), (free - sum(gb), [free, *gb])])


@picture("bits_per_weight", ML, "professional")
def bits_per_weight(rng):
    p, chip = rng.choice([3, 7, 8, 13, 14, 32, 70]), rng.choice([8, 12, 16, 24, 48, 80])
    sizes = {"16 bit": 2 * p, "8 bit": p, "4 bit": p / 2}
    facts = f"A model has {p} billion weights. They can be stored with 16, 8 or 4 bits each. A byte has 8 bits, and one billion bytes is one GB. The chip has {chip} GB of memory."
    return amounts("The same model, stored smaller", facts, "one bar each for 16 bit, 8 bit and 4 bit, in GB, on an axis that starts at zero. Work out the bar for 4 bit, and how much memory it saves compared with 16 bit.", sizes, "GB",
                   lines=[f"\\frac{{{p} \\times 4}}{{8}} = {n4(p / 2)}", f"{2 * p} - {n4(p / 2)} = {n4(1.5 * p)}"], works=[(p / 2, [p, 4, 8]), (1.5 * p, [2 * p, p / 2])])


@picture("where_time_goes", SYS, "professional")
def where_time_goes(rng):
    t = {"network": rng.randint(5, 60), "search": rng.randint(10, 90), "model": rng.randint(100, 600), "drawing": rng.randint(5, 50)}
    total, k = sum(t.values()), rng.choice([2, 4, 5])
    if t["model"] % k:
        return None
    new = total - t["model"] + t["model"] // k
    facts = "A page takes a while to answer. " + " ".join(f"The part \"{n}\" takes {v} ms." for n, v in t.items()) + f" The parts run one after the other. Somebody offers to make the model {k} times as fast."
    return amounts("Where the time goes", facts, "one bar for each of the four parts, in ms, on an axis that starts at zero. Work out the total now and the total after the change.", t, "ms",
                   lines=[" + ".join(str(v) for v in t.values()) + f" = {total}", f"{total} - {t['model']} + \\frac{{{t['model']}}}{{{k}}} = {new}"], works=[(total, list(t.values())), (new, [total, t["model"], k])])


@picture("electricity_mix", "earth_environment", "class_9_10")
def electricity_mix(rng):
    v = {"sun": rng.randint(5, 40), "wind": rng.randint(5, 45), "water": rng.randint(3, 25), "coal": rng.randint(10, 60)}
    total = sum(v.values())
    clean = v["sun"] + v["wind"] + v["water"]
    facts = "A region makes its electricity from four sources. In one day " + ", ".join(f"{k} gives {x} GWh" for k, x in v.items()) + "."
    return amounts("Electricity in one day", facts, "one bar for each source, in GWh, on an axis that starts at zero. Work out the total, and the share of sun, wind and water together in percent.", v, "GWh",
                   lines=[" + ".join(str(x) for x in v.values()) + f" = {total}", f"\\frac{{100 \\times {clean}}}{{{total}}} \\approx {n4(100 * clean / total)}"], works=[(total, list(v.values())), (100 * clean / total, [100, clean, total])])


@picture("farm_harvest", "agriculture_food", "class_9_10")
def farm_harvest(rng):
    crops = rng.sample(["rice", "wheat", "maize", "beans", "potatoes"], 3)
    area, y = [rng.randint(2, 12) for _ in crops], [rng.randint(2, 9) for _ in crops]
    h = [a * b for a, b in zip(area, y)]
    mean = sum(h) / sum(area)
    facts = "A farm grows three crops. " + " ".join(f"It has {a} hectares of {c} with a harvest of {b} tonnes from each." for c, a, b in zip(crops, area, y))
    return amounts("The harvest", facts, "one bar for the whole harvest of each crop, in tonnes, on an axis that starts at zero. Work out the first bar, and the mean harvest of one hectare of the farm.", dict(zip(crops, h)), "tonnes",
                   lines=[f"{area[0]} \\times {y[0]} = {h[0]}", f"\\frac{{{' + '.join(map(str, h))}}}{{{' + '.join(map(str, area))}}} \\approx {n4(mean)}"], works=[(h[0], [area[0], y[0]]), (mean, [*h, *area])])


@picture("planet_weight", "astronomy_space", "class_9_10")
def planet_weight(rng):
    g = {"Moon": 1.6, "Mars": 3.7, "Earth": 9.8, "Jupiter": 24.8}
    names = ["Earth", *rng.sample(["Moon", "Mars", "Jupiter"], 2)]
    m = rng.randint(2, 90)
    w = {k: m * g[k] for k in names}
    facts = f"A case has a mass of {m} kg. On the surface, every kilogram is pulled with " + ", ".join(f"{g[k]} N on {'the ' if k == 'Moon' else ''}{k}" for k in names) + "."
    return amounts("The same case elsewhere", facts, f"one bar for the weight of the case on {', '.join(names)}, in N, on an axis that starts at zero. Work out the bar for {names[1]}, and how many times as heavy the case is on Earth as there.", w, "N",
                   lines=[f"{m} \\times {g[names[1]]} = {n4(w[names[1]])}", f"\\frac{{{n4(w['Earth'])}}}{{{n4(w[names[1]])}}} \\approx {n4(9.8 / g[names[1]])}"], works=[(w[names[1]], [m, g[names[1]]]), (9.8 / g[names[1]], [w["Earth"], w[names[1]]])])


@picture("energy_steps", "biology", "class_9_10")
def energy_steps(rng):
    base, pct = rng.randint(2, 50) * 1000, rng.choice([10, 20, 25])
    v = [base, base * pct / 100, base * pct * pct / 10000]
    names = ["plants", "plant eaters", "hunters"]
    facts = f"In a meadow the plants store {base} kJ in a week. The plant eaters get {pct} percent of that, and the hunters get {pct} percent of what the plant eaters have."
    return amounts("Less at every step", facts, "one bar each for plants, plant eaters and hunters, in kJ, on an axis that starts at zero. Work out the second and the third bar.", dict(zip(names, v)), "kJ",
                   lines=[f"{base} \\times {pct / 100:g} = {n4(v[1])}", f"{n4(v[1])} \\times {pct / 100:g} = {n4(v[2])}"], works=[(v[1], [base, pct / 100]), (v[2], [v[1], pct / 100])])


@picture("votes_and_seats", "history_politics", "class_12")
def votes_and_seats(rng):
    names = ["Red", "Blue", "Green"]
    seats, k = [rng.randint(2, 30) for _ in names], rng.choice([500, 1000, 2000])
    if len(set(seats)) < 3 or max(seats) * 2 == sum(seats):
        return None
    v = [s * k for s in seats]
    top = max(range(3), key=v.__getitem__)
    facts = f"In an election a party gets one seat for every {k} votes. Red has {v[0]} votes, Blue {v[1]} and Green {v[2]}."
    return amounts("Seats in the council", facts, f"one bar for the seats of each party on an axis that starts at zero. Work out the seats of {names[top]}, and its share of all seats in percent.", dict(zip(names, seats)), "seats",
                   lines=[f"\\frac{{{v[top]}}}{{{k}}} = {seats[top]}", f"\\frac{{100 \\times {seats[top]}}}{{{' + '.join(map(str, seats))}}} \\approx {n4(100 * seats[top] / sum(seats))}"], works=[(seats[top], [v[top], k]), (100 * seats[top] / sum(seats), [100, *seats])])
