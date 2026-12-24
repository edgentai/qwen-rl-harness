"""Scenes that are block diagrams: what is inside what, and what feeds what."""

from __future__ import annotations

import random

from qwen_rl.generator.pictures.core import Scene, n4, picture, system

ML, SYS = "machine_learning_ai", "systems_engineering"


def _chain(names: list[str]) -> list[tuple[str, str]]:
    return list(zip(names, names[1:]))


def _shuffled(rng: random.Random, sentences: list[str]) -> str:
    return " ".join(rng.sample(sentences, len(sentences)))


@picture("rag_answer", ML, "professional")
def rag_answer(rng):
    top, rerank, size, q = rng.choice([20, 30, 40, 50]), rng.random() < 0.6, rng.choice([200, 250, 300, 400, 500]), rng.randint(15, 60)
    keep, rules = rng.randint(3, 8), rng.choice([100, 150, 200, 300])
    path = ["question", "embedder", "vector index", *(["reranker"] if rerank else []), "prompt", "language model", "answer"]
    total = keep * size + q + rules
    facts = (f"A company answers questions about its handbook. The question goes to an embedder, and its vector goes to a vector index, which returns the "
             + (f"{top} closest passages. A reranker reads those together with the question and passes on the best {keep}. " if rerank else f"{keep} closest passages. ")
             + f"The passages go into the prompt. The question itself also goes straight into the prompt. The language model reads the prompt and writes the answer. "
             f"A passage has {size} tokens, the question {q}, and the fixed instructions in the prompt {rules}.")
    ask = "every part and every arrow, and in the box of the prompt its total number of tokens. Work that total out on the board."
    tree = {"col": [{"row": path[:3]}, {"row": path[3:]}]}
    return system(rng, "How the answer is found", facts, ask, tree, [*_chain(path), ("question", "prompt"), *([("question", "reranker")] if rerank else [])], notes={"prompt": (total, f"{total} tokens")},
                  lines=[f"{keep} \\times {size} + {q} + {rules} = {total}"], works=[(total, [keep, size, q, rules])])


@picture("rag_indexing", ML, "professional")
def rag_indexing(rng):
    docs, pages, chunks, dim = rng.randint(20, 400), rng.randint(3, 30), rng.randint(2, 5), rng.choice([256, 384, 512, 768, 1024])
    n = docs * pages * chunks
    mb = n * dim * 4 / 1e6
    facts = (f"Before a search system can answer anything, its documents are prepared. The documents go to a splitter, the splitter gives chunks to an embedder, and the embedder writes vectors into a vector index. "
             f"The splitter also writes the text of every chunk into a text store. When somebody searches, the search service reads from both the vector index and the text store. "
             f"There are {docs} documents of {pages} pages, a page gives {chunks} chunks, and a vector has {dim} numbers of 4 bytes.")
    ask = "every part and every arrow. In the box of the splitter write how many chunks there are, and in the box of the vector index its size in MB (1 MB = 1000000 bytes). Work both out."
    tree = {"row": ["documents", "splitter", {"col": [{"row": ["embedder", "vector index"]}, "text store"]}, "search service"]}
    links = [("documents", "splitter"), ("splitter", "embedder"), ("embedder", "vector index"), ("splitter", "text store"), ("vector index", "search service"), ("text store", "search service")]
    return system(rng, "Preparing the documents", facts, ask, tree, links, notes={"splitter": (n, f"{n} chunks"), "vector index": (mb, f"{n4(mb)} MB")},
                  lines=[f"{docs} \\times {pages} \\times {chunks} = {n}", f"\\frac{{{n} \\times {dim} \\times 4}}{{1000000}} \\approx {n4(mb)}"], works=[(n, [docs, pages, chunks]), (mb, [n, dim, 4])])


@picture("agent_loop", ML, "professional")
def agent_loop(rng):
    tools = rng.sample(["web search", "calculator", "calendar", "code runner", "file reader", "database", "mail", "map"], rng.randint(2, 3))
    base, step, k = rng.randint(4, 20) * 100, rng.randint(2, 9) * 100, rng.randint(3, 9)
    total = base + k * step
    facts = (f"An assistant works in a loop. The task goes to the language model. The model can call {', '.join(tools[:-1])} or {tools[-1]}. What a tool finds is written into the history, and the model reads the history before its next step. "
             f"When it needs no tool any more, it gives the reply. The first call has {base} tokens, and every finished step adds {step} tokens to the history.")
    ask = f"every part and every arrow, with all tools inside one frame called tools. In the box of the history write how many tokens the model reads after {k} finished steps, and work it out."
    tree = {"row": ["task", {"col": ["language model", "history"]}, {"label": "tools", "col": tools}, "reply"]}
    links = [("task", "language model"), *(("language model", t) for t in tools), *((t, "history") for t in tools), ("history", "language model"), ("language model", "reply")]
    return system(rng, "The loop of the assistant", facts, ask, tree, links, notes={"history": (total, f"{total} tokens")}, lines=[f"{base} + {k} \\times {step} = {total}"], works=[(total, [base, k, step])])


@picture("decoder_block", ML, "masters_phd")
def decoder_block(rng):
    heads, per, layers = rng.choice([4, 8, 12, 16]), rng.choice([32, 48, 64, 96]), rng.randint(2, 48)
    d, pre, mult = heads * per, rng.random() < 0.6, rng.choice([2, 3, 4])
    order = ["norm 1", "attention", "add 1", "norm 2", "feed-forward", "add 2"] if pre else ["attention", "add 1", "norm 1", "feed-forward", "add 2", "norm 2"]
    skips = [("input", "add 1"), ("add 1", "add 2")] if pre else [("input", "add 1"), ("norm 1", "add 2")]
    where = "before attention and before the feed-forward layer" if pre else "after each addition"
    facts = (f"One layer of a language model takes its input through attention and then through a feed-forward layer. The normalisation stands {where}. "
             f"Around attention there is a skip connection: what entered this half of the layer is added to the result (add 1). Around the second half there is another one (add 2). The input is a vector of {d} numbers, attention has {heads} heads that share them equally, "
             f"and the feed-forward layer is {mult} times as wide inside. The model has {layers} such layers.")
    ask = "the six parts of the layer inside one frame called layer, the input before it and the output after it, all arrows including both skip connections. In the box of attention write the size of one head, and in the box of the feed-forward layer its inner width. Work both out."
    tree = {"col": ["input", {"label": "layer", "times": f"×{layers}", "col": order}, "output"]}
    tree = {"row": ["input", {"label": "layer", "times": f"×{layers}", "row": [{"col": order[:3]}, {"col": order[3:]}]}, "output"]}
    return system(rng, "One layer of the model", facts, ask, tree, [*_chain(["input", *order, "output"]), *skips], notes={"attention": (per, f"head size {per}"), "feed-forward": (mult * d, f"width {mult * d}")},
                  lines=[f"\\frac{{{d}}}{{{heads}}} = {per}", f"{mult} \\times {d} = {mult * d}"], works=[(per, [d, heads]), (mult * d, [mult, d])])


@picture("image_network", ML, "undergraduate")
def image_network(rng):
    size, ch, k1, k2 = rng.choice([28, 32, 48, 64]), rng.choice([1, 3]), rng.choice([3, 5]), rng.choice([3, 5])
    f1, f2, classes = rng.choice([8, 16, 32]), rng.choice([32, 64]), rng.randint(2, 20)
    a = size - k1 + 1
    b = a // 2
    c = b - k2 + 1
    e = c // 2
    if a % 2 or c % 2 or e < 2:
        return None
    flat = e * e * f2
    names = ["image", "conv 1", "pool 1", "conv 2", "pool 2", "flatten", "dense"]
    shape = {"image": (size, ch), "conv 1": (a, f1), "pool 1": (b, f1), "conv 2": (c, f2), "pool 2": (e, f2)}
    facts = (f"A small network sorts images of {size} by {size} pixels with {ch} {'channel' if ch == 1 else 'channels'} into {classes} classes. The image goes through conv 1 ({f1} filters of {k1} by {k1}), pool 1, conv 2 ({f2} filters of {k2} by {k2}), pool 2, flatten and dense, in this order. "
             "The filters move one pixel at a time and there is no padding. Each pooling takes the maximum of blocks of 2 by 2.")
    ask = "the layers in order with their arrows, and in every box the side length of what comes out of it; in flatten the number of values, in dense the number of classes. Work out the side after conv 1 and the number of values in flatten."
    notes = {n: (v[0], f"{v[0]}x{v[0]}x{v[1]}") for n, v in shape.items()} | {"flatten": (flat, str(flat)), "dense": (classes, str(classes))}
    return system(rng, "Shapes through the network", facts, ask, {"col": [{"row": names[:4]}, {"row": names[4:]}]}, _chain(names), notes=notes,
                  lines=[f"{size} - {k1} + 1 = {a}", f"{e} \\times {e} \\times {f2} = {flat}"], works=[(a, [size, k1]), (flat, [e, f2])])


@picture("unet", ML, "masters_phd")
def unet(rng):
    s, c = rng.choice([32, 64, 96, 128, 160, 256]), rng.choice([16, 32, 48, 64])
    names = ["down 1", "down 2", "middle", "up 2", "up 1"]
    facts = (f"A network removes noise from an image. The noisy image goes into down 1, then down 2, then middle, then up 2, then up 1, which gives the clean image. Down 1 works at {s} by {s} pixels with {c} channels. "
             "Each step down halves the side and doubles the channels, and each step up does the opposite. The result of down 1 is also handed straight to up 1, and the result of down 2 to up 2. The time step goes into down 1, down 2, middle, up 2 and up 1.")
    ask = "all parts and arrows, with the five working parts inside one frame called network, and in each of the five boxes the side length it works at. Work out the side length and the channels of the middle."
    side = {"down 1": s, "down 2": s // 2, "middle": s // 4, "up 2": s // 2, "up 1": s}
    notes = {n: (v, f"{v}x{v}") for n, v in side.items()}
    tree = {"row": ["noisy image", {"col": [{"label": "network", "row": [{"col": ["down 1", "down 2"]}, "middle", {"col": ["up 1", "up 2"]}]}, "time step"]}, "clean image"]}
    links = [("noisy image", "down 1"), *_chain(names), ("up 1", "clean image"), ("down 1", "up 1"), ("down 2", "up 2"), *(("time step", n) for n in names)]
    return system(rng, "Down and up again", facts, ask, tree, links, notes=notes, lines=[f"\\frac{{{s}}}{{4}} = {s // 4}", f"{c} \\times 4 = {4 * c}"], works=[(s // 4, [s, 4]), (4 * c, [c, 4])])


@picture("lora_layer", ML, "masters_phd")
def lora_layer(rng):
    a, b, r = rng.choice([256, 512, 768, 1024, 2048]), rng.choice([256, 512, 1024, 4096]), rng.choice([2, 4, 8, 16, 32])
    full, small = a * b, r * (a + b)
    facts = (f"A trained layer has a weight matrix W that turns {a} numbers into {b}. It is frozen. To teach it something new, a side path is added: the input x also goes through a small matrix A, which gives only {r} numbers, and from there through a matrix B, which gives {b} numbers. "
             "The results of W and of B are added in the sum, and that is the output y.")
    ask = "x, W, A, B, the sum and y with every arrow, and A and B inside one frame called trained. In the box of W write how many numbers it holds. Work out on the board how many numbers W holds and how many A and B hold together."
    tree = {"row": ["x", {"col": ["W", {"label": "trained", "row": ["A", "B"]}]}, "sum", "y"]}
    return system(rng, "A small side path", facts, ask, tree, [("x", "W"), ("x", "A"), ("A", "B"), ("W", "sum"), ("B", "sum"), ("sum", "y")], notes={"W": (full, f"{full}, frozen")},
                  lines=[f"{a} \\times {b} = {full}", f"{a} \\times {r} + {r} \\times {b} = {small}"], works=[(full, [a, b]), (small, [a, b, r])])


@picture("expert_router", ML, "masters_phd")
def expert_router(rng):
    n, size, shared = rng.randint(4, 6), rng.choice([10, 20, 25, 40, 50]), rng.choice([15, 30, 45, 60])
    on = sorted(rng.sample(range(1, n + 1), 2))
    active = 2 * size + shared
    ex = [f"expert {i}" for i in range(1, n + 1)]
    facts = (f"A layer has {n} experts, but a token uses only two of them. The token goes to the router, and the router sends this token to expert {on[0]} and expert {on[1]}. Their results go into the mix, and the mix gives the output. "
             f"Each expert has {size} million parameters. The rest of the model has {shared} million and is always used.")
    ask = f"the token, the router, all {n} experts inside one frame called experts, the mix and the output, and arrows only where something really flows for this token. Work out how many million parameters this token uses."
    return system(rng, "Two experts for one token", facts, ask, {"row": ["token", "router", {"label": "experts", "col": ex}, "mix", "output"]},
                  [("token", "router"), *(("router", ex[i - 1]) for i in on), *((ex[i - 1], "mix") for i in on), ("mix", "output")], lines=[f"2 \\times {size} + {shared} = {active}"], works=[(active, [2, size, shared])])


@picture("training_step", ML, "undergraduate")
def training_step(rng):
    micro, acc, gpus = rng.choice([2, 4, 8, 16]), rng.choice([2, 4, 8]), rng.choice([2, 4, 8])
    batch = micro * acc * gpus
    rows = batch * rng.randint(50, 900)
    steps = rows // batch
    facts = (f"This is one step of training. A batch goes through the model, which gives predictions. The predictions and the labels go into the loss. The loss gives gradients, the gradients go to the optimizer, and the optimizer changes the model. "
             f"The work is spread over {gpus} chips. Each chip takes {micro} examples at a time and does that {acc} times before the optimizer runs once. The data set has {rows} examples.")
    ask = "all parts and arrows, so that the circle back to the model can be seen. In the box of the batch write how many examples one optimizer step uses. Work out that number and the number of optimizer steps for one pass over the data."
    tree = {"col": [{"row": ["batch", "model", "predictions", "loss"]}, {"row": ["optimizer", "gradients", "labels"]}]}
    links = [("batch", "model"), ("model", "predictions"), ("predictions", "loss"), ("labels", "loss"), ("loss", "gradients"), ("gradients", "optimizer"), ("optimizer", "model")]
    return system(rng, "One training step", facts, ask, tree, links, notes={"batch": (batch, f"{batch} examples")}, lines=[f"{micro} \\times {acc} \\times {gpus} = {batch}", f"\\frac{{{rows}}}{{{batch}}} = {steps}"],
                  works=[(batch, [micro, acc, gpus]), (steps, [rows, batch])])


@picture("answers_and_rewards", ML, "masters_phd")
def answers_and_rewards(rng):
    k, prompts = rng.randint(3, 8), rng.randint(4, 32)
    scores = [rng.randint(0, 10) for _ in range(4)]
    if len(set(scores)) < 3:
        return None
    mean = sum(scores) / 4
    best = max(scores)
    facts = (f"A language model is trained by trying. A prompt goes to the model, and the model writes several answers. The answers go to the grader, which gives each a score. The scores go to the update, and the update changes the model. An old copy, called old model, never changes. It goes into the update as well, so that no change is too large. "
             f"For one prompt there were four answers, with the scores {', '.join(map(str, scores))}. A round has {prompts} prompts with {k} answers each.")
    ask = f"prompt, model, answers, grader, update and old model with every arrow. In the box of the answers write how many answers one round has. Work out that number, the mean score, and by how much the score {best} lies above the mean."
    tree = {"col": [{"row": ["prompt", "model", "answers"]}, {"row": ["old model", "update", "grader"]}]}
    links = [("prompt", "model"), ("model", "answers"), ("answers", "grader"), ("grader", "update"), ("update", "model"), ("old model", "update")]
    return system(rng, "Learning from scores", facts, ask, tree, links, notes={"answers": (k * prompts, f"{k * prompts} a round")},
                  lines=[f"{prompts} \\times {k} = {k * prompts}", f"\\frac{{{' + '.join(map(str, scores))}}}{{4}} = {n4(mean)}", f"{best} - {n4(mean)} = {n4(best - mean)}"], works=[(k * prompts, [k, prompts]), (mean, [*scores, 4]), (best - mean, [best, mean])])


@picture("data_parallel", ML, "masters_phd")
def data_parallel(rng):
    n = rng.randint(2, 4)
    g = [rng.randint(-9, 12) for _ in range(n)]
    lr = rng.choice([0.1, 0.01, 0.5])
    w = rng.randint(2, 20)
    mean = sum(g) / n
    if abs(mean * 100 - round(mean * 100)) > 1e-9 or len(set(g)) == 1:
        return None
    chips = [f"chip {i}" for i in range(1, n + 1)]
    facts = (f"{n} chips train the same model together. The batch is cut into {n} parts, one for each chip. Every chip works out a gradient for its part: " + ", ".join(f"{c} gets {v}" for c, v in zip(chips, g)) +
             f". The gradients meet in the average, and the average goes to the update, which every copy applies in the same way. One weight is {w} now and the learning rate is {lr}.")
    ask = "the batch, the chips inside one frame called chips, the average and the update, with every arrow. In the box of each chip write its gradient, and in the box of the average the mean. Work out the mean and the new weight (old weight minus learning rate times mean)."
    new = w - lr * mean
    sm = n4(mean)
    return system(rng, "One update from many chips", facts, ask, {"row": ["batch", {"label": "chips", "col": chips}, "average", "update"]},
                  [*(("batch", c) for c in chips), *((c, "average") for c in chips), ("average", "update")], notes={**{c: (v, str(v)) for c, v in zip(chips, g)}, "average": (mean, sm)},
                  lines=[f"\\frac{{{' + '.join(str(v) if v >= 0 else f'({v})' for v in g)}}}{{{n}}} = {sm}", f"{w} - {lr} \\times {sm if mean >= 0 else f'({sm})'} = {new:.6g}"], works=[(mean, [*g, n]), (new, [w, lr, mean])])


@picture("prompt_then_tokens", ML, "professional")
def prompt_then_tokens(rng):
    layers, heads, dim, by, ctx = rng.choice([8, 16, 24, 32]), rng.choice([4, 8]), rng.choice([32, 64, 128]), 2, rng.choice([1000, 2000, 4000, 8000])
    per = 2 * layers * heads * dim * by
    mb = per * ctx / 1e6
    facts = (f"A language model answers in two phases. First the prompt goes to prefill, which reads it in one go and fills the key-value cache. Then decode writes one token at a time: it reads the cache, adds the new token to the cache and gives the token to the output. "
             f"The model has {layers} layers with {heads} heads, and for every head and token it keeps one key and one value of {dim} numbers with {by} bytes each.")
    ask = f"the prompt, prefill, the cache, decode and the output with every arrow, prefill and decode inside one frame called model. In the box of the cache write its size in MB for {ctx} tokens (1 MB = 1000000 bytes). Work out the bytes for one token and then the size."
    tree = {"row": ["prompt", {"col": [{"label": "model", "row": ["prefill", "decode"]}, "cache"]}, "output"]}
    return system(rng, "First read, then write", facts, ask, tree, [("prompt", "prefill"), ("prefill", "cache"), ("cache", "decode"), ("decode", "cache"), ("decode", "output")],
                  notes={"cache": (mb, f"{n4(mb)} MB")}, lines=[f"2 \\times {layers} \\times {heads} \\times {dim} \\times {by} = {per}", f"\\frac{{{per} \\times {ctx}}}{{1000000}} \\approx {n4(mb)}"], works=[(per, [2, layers, heads, dim]), (mb, [per, ctx])])


@picture("web_service", SYS, "professional")
def web_service(rng):
    n, reps, hit = rng.randint(2, 4), rng.randint(1, 2), rng.choice([50, 60, 75, 80, 90])
    rps = n * rng.randint(2, 30) * 100
    miss = rps * (100 - hit) / 100
    srv, rep = [f"server {i}" for i in range(1, n + 1)], [f"copy {i}" for i in range(1, reps + 1)]
    facts = (f"A web shop gets {rps} requests a second. They reach the load balancer, which spreads them evenly over {n} servers. Every server first asks the cache, which has the answer {hit} percent of the time. What the cache does not have, the cache itself fetches from the main database. "
             f"The main database sends every change to {'its copy' if reps == 1 else 'its two copies'}.")
    ask = "all parts and arrows, the servers inside one frame called servers and the main database with its copies inside one frame called storage. In the box of each server write its requests a second, and in the box of the main database the requests a second that reach it. Work both out."
    tree = {"row": ["load balancer", {"label": "servers", "col": srv}, "cache", {"label": "storage", "col": ["main database", *rep]}]}
    links = [*(("load balancer", s) for s in srv), *((s, "cache") for s in srv), ("cache", "main database"), *(("main database", r) for r in rep)]
    return system(rng, "What a request passes", facts, ask, tree, links, notes={**{s: (rps // n, f"{rps // n} a second") for s in srv}, "main database": (miss, f"{n4(miss)} a second")},
                  lines=[f"\\frac{{{rps}}}{{{n}}} = {rps // n}", f"{rps} \\times \\frac{{{100 - hit}}}{{100}} = {n4(miss)}"], works=[(rps // n, [rps, n]), (miss, [rps, 100 - hit])])


@picture("work_queue", SYS, "professional")
def work_queue(rng):
    n, each = rng.randint(2, 4), rng.randint(2, 20)
    come = n * each + rng.randint(5, 60)
    late = rng.randint(2, 12)
    grow = come - n * each
    wk = [f"worker {i}" for i in range(1, n + 1)]
    facts = (f"An app turns uploaded videos into small files. The upload service puts every job into a queue. {n} workers take jobs from the queue. A finished file goes to the file store. A job that fails is put into the failed jobs. "
             f"At the busiest time {come} jobs arrive a minute, and one worker finishes {each} a minute.")
    ask = f"all parts and arrows, the workers inside one frame called workers. In the box of the queue write how many jobs are waiting after {late} minutes, if it was empty before. Work out by how much it grows a minute, and then that number."
    tree = {"row": ["upload service", "queue", {"label": "workers", "col": wk}, {"col": ["file store", "failed jobs"]}]}
    links = [("upload service", "queue"), *(("queue", w) for w in wk), *((w, x) for w in wk for x in ("file store", "failed jobs"))]
    return system(rng, "Jobs that wait their turn", facts, ask, tree, links, notes={"queue": (grow * late, f"{grow * late} waiting")}, lines=[f"{come} - {n} \\times {each} = {grow}", f"{grow} \\times {late} = {grow * late}"],
                  works=[(grow, [come, n, each]), (grow * late, [grow, late])])


@picture("address_translation", SYS, "undergraduate")
def address_translation(rng):
    page, hit, t, m = rng.choice([1024, 4096, 8192]), rng.choice([80, 90, 95, 98]), rng.choice([1, 2]), rng.choice([50, 80, 100])
    addr = page * rng.randint(1, 30) + rng.randint(1, page - 1)
    num, off = divmod(addr, page)
    avg = t + m + (100 - hit) / 100 * m
    facts = (f"A program asks for an address. The processor first looks into the small translation cache. If the page is there ({hit} percent of the time), it goes on to memory at once. If not, it reads the page table, writes what it found into the translation cache, and goes on to memory. "
             f"A page has {page} bytes. Looking into the translation cache takes {t} ns, reading the page table {m} ns and reading memory {m} ns.")
    ask = f"processor, translation cache, page table and memory, with the arrows of both ways. The way after a miss starts at the translation cache and leads through the page table. Work out the page number and the place inside the page for address {addr}, counted from 0, and the mean time of one access."
    return system(rng, "From an address to memory", facts, ask, {"row": ["processor", "translation cache", {"col": ["memory", "page table"]}]},
                  [("processor", "translation cache"), ("translation cache", "memory", "hit"), ("translation cache", "page table", "miss"), ("page table", "translation cache"), ("page table", "memory")],
                  lines=[f"{num} \\times {page} + {off} = {addr}", f"{t} + {m} + {(100 - hit) / 100:g} \\times {m} = {avg:.6g}"], works=[(addr, [num, page, off]), (avg, [t, m, (100 - hit) / 100])])


@picture("chip_inside", SYS, "professional")
def chip_inside(rng):
    g, c, u, kb = rng.randint(2, 4), rng.choice([4, 6, 8, 12]), rng.choice([16, 32, 64]), rng.choice([32, 64, 128])
    total = g * c * u
    mem = g * c * kb
    groups = [f"group {i}" for i in range(1, g + 1)]
    facts = (f"A chip for parallel work has {g} equal groups and one shared memory. A group has {c} cores, and every core has {u} units that calculate and {kb} KB of its own memory. Every group reads from the shared memory.")
    ask = "the groups inside one frame called chip, the shared memory inside it as well, and an arrow from the shared memory to every group. In the box of each group write how many cores it has. Work out how many units calculate at the same time, and how many KB the memories of all cores have together."
    return system(rng, "Inside the chip", facts, ask, {"row": [{"label": "chip", "col": [{"row": groups}, "shared memory"]}]}, [("shared memory", x) for x in groups], notes={x: (c, f"{c} cores") for x in groups},
                  lines=[f"{g} \\times {c} \\times {u} = {total}", f"{g} \\times {c} \\times {kb} = {mem}"], works=[(total, [g, c, u]), (mem, [g, c, kb])])


@picture("food_web", "biology", "class_9_10")
def food_web(rng):
    base = rng.randint(2, 40) * 1000
    pct = rng.choice([5, 8, 10, 12, 15, 20])
    a = base * pct / 100
    b = a * pct / 100
    plant, eat, top = rng.choice([("grass", ["rabbit", "grasshopper"], "fox"), ("algae", ["snail", "tadpole"], "fish"), ("oak leaves", ["caterpillar", "beetle"], "blue tit")])
    facts = (f"In this food web the {plant} takes its energy from the sun. The {eat[0]} and the {eat[1]} eat the {plant}. The {top} eats both of them. An arrow points from what is eaten to the one that eats it, because that is the way the energy goes. The {plant} stores {base} kJ. At every step only {pct} percent is passed on.")
    ask = f"the sun, the living things and every arrow. In the box of the {top} write how much energy arrives there in all. Work out the energy of the two plant eaters together, and then that of the {top}."
    return system(rng, "Who eats whom", facts, ask, {"row": ["sun", plant, {"col": eat}, top]}, [("sun", plant), *((plant, e) for e in eat), *((e, top) for e in eat)], notes={top: (b, f"{n4(b)} kJ")},
                  lines=[f"{base} \\times {pct / 100:g} = {n4(a)}", f"{n4(a)} \\times {pct / 100:g} = {n4(b)}"], works=[(a, [base, pct / 100]), (b, [a, pct / 100])])


# A row of stations with one check, in many walks of life: (rule, subject, stage, what moves, stations in order with their department, check station, where rejected things go)
_LINES = [
    ("bicycle_factory", "engineering_physical", "class_9_10", "bicycles", {"workshop": ["cutting", "welding", "painting"], "hall": ["assembly", "brake test", "packing"]}, "brake test", "repair", "assembly"),
    ("hospital_visit", "medicine_health", "professional", "patients", {"front": ["reception", "triage"], "clinic": ["doctor", "laboratory", "treatment", "pharmacy"]}, "triage", "emergency room", "treatment"),
    ("library_book", "language_literature_writing", "class_9_10", "books", {"office": ["ordering", "arrival desk", "catalogue"], "house": ["shelving", "lending desk", "return box"]}, "return box", "book repair", "shelving"),
    ("water_works", "earth_environment", "class_9_10", "cubic metres of water", {"intake": ["river", "coarse screen", "settling tank"], "plant": ["sand filter", "quality check", "water tower"]}, "quality check", "second treatment", "sand filter"),
    ("law_passage", "history_politics", "class_12", "proposals", {"first house": ["first reading", "committee", "first vote"], "second house": ["debate", "second vote", "signature"]}, "second vote", "joint committee", "debate"),
    ("newspaper_day", "language_literature_writing", "undergraduate", "articles", {"desk": ["reporter", "section editor", "fact check"], "print": ["layout", "proofreading", "printing press"]}, "fact check", "correction desk", "section editor"),
    ("milk_way", "agriculture_food", "class_9_10", "cans of milk", {"farm": ["milking", "cooling tank", "lorry"], "dairy": ["milk test", "heating", "bottling"]}, "milk test", "biogas plant", ""),
    ("parcel_customs", "business_accounting", "professional", "parcels", {"origin": ["sender", "sorting centre", "export office"], "arrival": ["customs", "local depot", "delivery van"]}, "customs", "paper office", "local depot"),
    ("theatre_play", "art_music_design", "undergraduate", "costumes", {"studio": ["sketch", "pattern", "sewing"], "stage": ["fitting", "dress rehearsal", "premiere"]}, "fitting", "alterations", "dress rehearsal"),
    ("satellite_images", "astronomy_space", "undergraduate", "images", {"orbit": ["camera", "memory unit", "radio"], "ground": ["antenna", "error check", "archive"]}, "error check", "request again", "memory unit"),
    ("loan_office", "economics_finance", "professional", "applications", {"branch": ["application", "identity check", "adviser"], "head office": ["credit check", "approval", "payment"]}, "credit check", "manual review", "approval"),
    ("survey_study", "psychology_social_science", "masters_phd", "answers", {"field": ["sampling", "invitation", "interview"], "office": ["data entry", "plausibility check", "analysis"]}, "plausibility check", "call back", "data entry"),
    ("court_case", "law_ethics", "undergraduate", "cases", {"start": ["complaint", "registry", "judge"], "trial": ["hearing", "judgment", "enforcement"]}, "judgment", "appeal court", "enforcement"),
    ("code_release", SYS, "professional", "changes", {"team": ["commit", "review", "merge"], "pipeline": ["build", "test run", "release"]}, "test run", "bug list", "commit"),
    ("lesson_making", "practical_skills", "professional", "lessons", {"writing": ["outline", "draft", "examples"], "studio": ["recording", "pilot class", "online course"]}, "pilot class", "revision", "draft"),
]


def _line(row):
    name, subject, stage, thing, departments, check, reject, back = row

    @picture(name, subject, stage)
    def make(rng: random.Random) -> Scene | None:
        names = [x for xs in departments.values() for x in xs]
        pct = rng.choice([4, 5, 8, 10, 12, 15, 20, 25, 30, 40])
        n = rng.randint(2, 60) * 50
        out = n * pct / 100
        if out != int(out):
            return None
        returns = bool(back) and rng.random() < 0.6
        links: list[tuple[str, ...]] = [*_chain(names), (check, reject)] + ([(reject, back)] if returns else [])
        verbs = rng.choice(["passes everything on to", "hands over to", "sends its {t} on to"])
        said = [f"{a[0].upper() + a[1:]} {verbs.format(t=thing)} {b}." for a, b in _chain(names)]
        said.append(f"{check[0].upper() + check[1:]} sends {pct} percent of the {thing} to {reject} instead.")
        if returns:
            said.append(f"From {reject} they go to {back}.")
        inside = " ".join(f"{', '.join(xs[:-1])} and {xs[-1]} belong to the {d}." for d, xs in departments.items())
        facts = f"{_shuffled(rng, said)} {inside} The first station is {names[0]}. {n} {thing} reach {check} in one round."
        ask = f"every station and every arrow, with the frames {' and '.join(departments)} round the stations that belong to them. {reject[0].upper() + reject[1:]} stands outside both. In its box write how many {thing} come to it in one round, and work that number out."
        ds = list(departments.items())
        layout = {"col": [{"label": ds[0][0], "row": ds[0][1]}, {"label": ds[1][0], "row": ds[1][1]}, reject]}
        return system(rng, f"The way of the {thing.split()[-1]}", facts, ask, layout, links, notes={reject: (out, n4(out))}, lines=[f"{n} \\times \\frac{{{pct}}}{{100}} = {n4(out)}"], works=[(out, [n, pct])])
    return make


for _row in _LINES:
    _line(_row)
