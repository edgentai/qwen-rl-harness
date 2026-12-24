"""Topics that a board can only state, or really explain.

Each topic has a case with new numbers, whose results code works out, and notes on what a deep explanation makes clear:
the reasons (`points`), questions a learner asks when only the surface was shown (`whys`), a change that shows where the idea
stops working (`breaks`) and a wrong belief that sounds right (`myth`). The notes go to the judge as its checklist, never into the task.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

from qwen_rl.generator.pictures.core import PICTURES, Scene, n4

ML, SYS, DS, LA, CA, PS = "machine_learning_ai", "systems_engineering", "programming_algorithms", "linear_algebra", "calculus_analysis", "probability_statistics"
UG, PRO, MS = "undergraduate", "professional", "masters_phd"


@dataclass(frozen=True)
class Case:
    facts: str
    question: str                                # its answer is the result of works[0]
    lines: list[str]
    works: list[tuple[float, list[float]]]


@dataclass(frozen=True)
class Deep:
    name: str
    subject: str
    stage: str
    title: str
    points: tuple[str, ...]
    whys: tuple[str, ...]
    breaks: str
    myth: str
    make: Callable[[random.Random], "Case | None"] | None = None   # None: the case is the picture rule of the same name


DEEP: dict[str, Deep] = {}


def deep(name: str, subject: str, stage: str, title: str, *, points: list[str], whys: list[str], breaks: str, myth: str):
    def keep(f):
        DEEP[name] = Deep(name, subject, stage, title, tuple(points), tuple(whys), breaks, myth, f)
        return f
    return keep


def on_picture(name: str, *, points: list[str], whys: list[str], breaks: str, myth: str) -> None:
    r = PICTURES[name]
    DEEP[name] = Deep(name, r.subject, r.stage, "", tuple(points), tuple(whys), breaks, myth)


# ── training a language model ───────────────────────────────────────────────

@deep("next_word_loss", ML, UG, "The loss of a next word", points=[
    "Only the probability given to the word that really came enters the loss; the other words matter because all probabilities add up to 1",
    "The logarithm turns the product of the probabilities of many words into a sum, so that losses of single words can be added and averaged",
    "The loss is 0 at probability 1 and grows without bound as the probability goes to 0, so confident mistakes cost most",
    "Which logarithm is meant (natural), and what the loss would be for a model that guesses evenly"],
    whys=["Why do we take a logarithm and not simply one minus the probability?", "Why does the loss look only at one word when the model gave a probability to all of them?"],
    breaks="the model gives the right word a probability of exactly 0", myth="A loss that is half as large means the model is right twice as often.")
def _(r):
    p, q = r.sample([0.05, 0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.8], 2)
    a, b = round(-math.log(p), 3), round(-math.log(q), 3)
    return Case(f"A language model gives the word that really comes next a probability of {p}, and the one after that {q}. The loss of a word is minus the natural logarithm of its probability, and the loss of the text is the mean over its words.",
                "What is the loss of the first of the two words?", [f"-\\ln({p}) = {a}", f"-\\ln({q}) = {b}", f"({a} + {b}) / 2 = {(a + b) / 2:.4g}"], [(a, [p]), ((a + b) / 2, [a, b])])


@deep("uneven_batches", ML, MS, "Adding up gradients of uneven batches", points=[
    "A mean does not show how many tokens stand under it, so that number is needed as its weight when means are combined",
    "The mean of two means gives every batch the same weight, and so a token in the small batch more weight than one in the large batch",
    "The right way adds the sums and divides once by all tokens, and the same holds for the gradients because the gradient of a sum is the sum of the gradients",
    "Both ways always agree when the batches have the same number of tokens; otherwise only if the two means happen to be equal"],
    whys=["Why is it wrong to take the average of the two averages?", "Why may we add gradients from separate passes at all?"],
    breaks="one of the two batches holds only a handful of tokens", myth="Splitting a batch into smaller ones and averaging their losses never changes anything.")
def _(r):
    a, b = r.randint(2, 9) * 100, r.randint(1, 4) * 100
    x, y = r.randint(11, 30) / 10, r.randint(31, 60) / 10
    if a == b:
        return None
    t = (a * x + b * y) / (a + b)
    return Case(f"A batch does not fit into memory, so it is processed in two parts before the weights change. The first part has {a} tokens with a mean loss of {x}, the second {b} tokens with a mean loss of {y}.",
                "What is the mean loss over all tokens?", [f"({a} \\times {x} + {b} \\times {y}) / ({a} + {b}) = {t:.4g}", f"({x} + {y}) / 2 = {n4((x + y) / 2)}"], [(t, [a, x, b, y])])


@deep("gradient_clipping", ML, UG, "Cutting a gradient that is too long", points=[
    "The length of the gradient is computed over all its components together, by Pythagoras",
    "All components are multiplied by the same factor, so the direction stays and only the length changes",
    "Cutting each component by itself would turn the step into another direction",
    "Why it is done: one unusual batch can give a huge step that undoes earlier training; a gradient below the limit is left alone"],
    whys=["Why do we shrink all components and not only the large one?", "Why not use a smaller learning rate all the time instead?"],
    breaks="nearly every step reaches the limit", myth="Clipping sets every component that is above the limit to the limit.")
def _(r):
    k, c = r.randint(2, 9), r.randint(1, 5)
    a, b = r.choice([(3, 4), (4, 3), (6, 8), (5, 12), (8, 6)])
    a, b = a * k, b * k
    n = round(math.hypot(a, b))
    return Case(f"A gradient has the two components {a} and {b}. Training limits the length of the gradient to {c}: if it is longer, it is scaled down to exactly that length.",
                "What is the first component after clipping?", [f"\\sqrt{{{a}^2 + {b}^2}} = {n}", f"{a} \\times {c} / {n} = {n4(a * c / n)}", f"{b} \\times {c} / {n} = {n4(b * c / n)}"], [(a * c / n, [a, c, n]), (n, [a, b])])


@deep("first_adam_step", ML, MS, "Why the running mean needs a correction", points=[
    "The running mean starts at 0, not at the first gradient, so at the start it is pulled toward 0",
    "After t steps the weights of the gradients seen so far add up to 1 minus beta to the power t, not to 1",
    "Dividing by that sum makes it a true weighted mean again; for a constant gradient the result is the gradient itself",
    "The correction fades: with growing t the divisor goes to 1"],
    whys=["Where does the divisor come from?", "Why does this matter only at the beginning of training?"],
    breaks="training has already run for thousands of steps", myth="The correction is a second learning rate that somebody tuned.")
def _(r):
    b, g, t = r.choice([0.9, 0.8, 0.95]), r.randint(2, 20), r.randint(2, 3)
    s = 1 - b ** t
    m = g * s
    return Case(f"An optimizer keeps a running mean of the gradient: new mean = {b} times old mean + {n4(1 - b)} times gradient. It starts at 0, and the first {t} gradients are all {g}.",
                f"What is the running mean after {t} steps, before any correction?",
                [f"{b} \\times 0 + {n4(1 - b)} \\times {g} = {n4((1 - b) * g)}", f"(1 - {b}^{t}) \\times {g} = {n4(m)}", f"{n4(m)} / (1 - {b}^{t}) = {g}"], [(m, [b, g]), (g, [m, b])])


@deep("only_the_reply_counts", ML, PRO, "Which tokens a chat model learns from", points=[
    "The model reads the question as input but is not asked to produce it, so its tokens get no loss",
    "If they counted, long questions would dominate the mean and the model would practise writing questions",
    "Masked tokens still influence learning: the reply's loss flows back through the attention to them",
    "The mean is taken over the counted tokens only; dividing by all tokens would shrink the gradient"],
    whys=["If the question gets no loss, why do we put it into the model at all?", "Why do we divide by the reply's tokens and not by all of them?"],
    breaks="the end-of-reply token is masked as well", myth="A token without a loss has no effect on the training step.")
def _(r):
    a, b = r.randint(5, 60) * 10, r.randint(2, 25) * 10
    s = r.randint(8, 30) / 10 * b
    return Case(f"A training example for a chat model has {a} tokens of question and {b} tokens of reply. Only the reply is counted in the loss. The losses of its tokens add up to {n4(s)}.",
                "What is the mean loss of the example?", [f"{n4(s)} / {b} = {n4(s / b)}", f"{b} / ({a} + {b}) = {n4(b / (a + b))}"], [(s / b, [s, b]), (b / (a + b), [a, b])])


@deep("two_answers_compared", ML, MS, "From scores to a preference", points=[
    "Only the difference of the two scores matters; adding the same number to both changes nothing",
    "The difference goes through the sigmoid, which turns any number into a probability between 0 and 1, with one half at difference 0",
    "Training pushes the preferred score up and the other down, and pushes less the surer the model already is",
    "A score has no meaning by itself and scores of different questions cannot be compared"],
    whys=["Why do we subtract the scores instead of comparing each with a target?", "Why does the push get weaker when the model is already right?"],
    breaks="the person who labelled the pair chose the worse answer", myth="A score of 2 means that the answer is twice as good as one with a score of 1.")
def _(r):
    a, b = r.randint(-10, 30) / 10, r.randint(-20, 20) / 10
    d = round(a - b, 1)
    if not 0.3 <= d <= 3.5:
        return None
    e = round(math.exp(-d), 4)
    return Case(f"A reward model gives answer A the score {a} and answer B the score {b}. The probability that people prefer A is 1 / (1 + e^(-d)), where d is the score of A minus the score of B.",
                "How probable is it that people prefer A?", [f"{a} - ({b}) = {d}", f"1 / (1 + {e}) = {n4(1 / (1 + e))}"], [(1 / (1 + e), [e]), (d, [a, b])])


@deep("tiny_gradients", ML, MS, "Gradients too small for half precision", points=[
    "A value below half of the smallest number the format can hold is rounded to exactly 0, and the weight behind it stops learning",
    "Multiplying the loss multiplies every gradient by the same factor, because derivatives are linear",
    "The gradients are divided by the factor again before the weights change, in a format with a larger range, so the step is the same",
    "The factor cannot be arbitrarily large: at the other end numbers overflow, so it is lowered when that happens"],
    whys=["Why do we multiply the loss and not each gradient after it was computed?", "If we divide by the same factor afterwards, what did we gain?"],
    breaks="the scale is so large that the biggest gradients pass the largest number of the format", myth="Loss scaling makes the model learn faster because the gradients are larger.")
def _(r):
    g, k = r.choice([0.5, 1, 1.5, 2, 2.5]), 2 ** r.randint(4, 13)
    return Case(f"In half precision, the smallest number above zero is about 6 hundred-millionths. A gradient is {g} hundred-millionths. Before the backward pass the loss is multiplied by {k}.",
                "How many hundred-millionths is the scaled gradient?", [f"{g} \\times {k} = {n4(g * k)}", f"{n4(g * k)} / {k} = {g}"], [(g * k, [g, k])])


# ── finding text for a language model ───────────────────────────────────────

@deep("overlapping_chunks", ML, PRO, "Chunks that overlap", points=[
    "Each new chunk starts only (size minus overlap) tokens after the last, so this step decides the number of chunks",
    "The overlap is there so that a sentence cut at the end of one chunk stands whole in the next, if it is no longer than the overlap",
    "The price is more vectors, more storage and near-duplicates among the results",
    "The count follows from the first chunk plus as many steps as cover the rest"],
    whys=["Why do we divide by the size minus the overlap and not by the size?", "What exactly goes wrong if there is no overlap?"],
    breaks="the overlap is almost as large as the chunk", myth="More overlap always makes the search better.")
def _(r):
    s, o, k = r.choice([200, 300, 400, 500]), r.choice([20, 40, 50, 80, 100]), r.randint(4, 20)
    n = s + k * (s - o)
    return Case(f"A text of {n} tokens is cut into chunks of {s} tokens. Each chunk repeats the last {o} tokens of the one before.", "How many chunks are there?",
                [f"{s} - {o} = {s - o}", f"({n} - {s}) / {s - o} + 1 = {k + 1}"], [(k + 1, [n, s, s - o]), (s - o, [s, o])])


@deep("found_and_useful", ML, PRO, "Precision and recall of a search", points=[
    "Both count the same hits but divide by different things: by what was returned, and by what should have been found",
    "Returning more passages can only keep or raise recall, while precision usually falls",
    "A passage that search misses can never be used by the later steps, whereas extra passages can still be filtered out; that is why the first search is tuned for recall",
    "Recall needs to know all useful passages, which is why it is hard to measure"],
    whys=["Why do we need two numbers for one search?", "Why is a missed passage worse here than a useless one?"],
    breaks="the search returns only one passage", myth="A search with high precision has found everything that matters.")
def _(r):
    k, rel = r.choice([5, 10, 20]), r.randint(4, 12)
    h = r.randint(2, min(k, rel) - 1)
    return Case(f"A search returns {k} passages. {h} of them are useful. In the whole collection there are {rel} useful passages.", "What is the recall, as a number between 0 and 1?",
                [f"{h} / {rel} = {n4(h / rel)}", f"{h} / {k} = {n4(h / k)}"], [(h / rel, [h, rel]), (h / k, [h, k])])


@deep("two_rankings_joined", ML, PRO, "Joining a word search and a meaning search", points=[
    "The raw scores of the two searches have different scales and cannot be added; ranks can",
    "Each list gives a passage 1 / (60 + rank), so being high counts more, but the first place does not win alone",
    "The constant 60 flattens the difference between neighbouring ranks; a small constant would let one list decide",
    "A passage that is good in both lists beats one that is first in only one of them, because the two searches fail in different ways"],
    whys=["Why do we use the rank and throw the score away?", "What is the 60 for?"],
    breaks="one of the two searches returns nonsense for this question", myth="The passage that is first in one of the lists always comes out first.")
def _(r):
    a, b = r.randint(2, 9), r.randint(2, 9)
    x, y = 1 / (60 + a) + 1 / (60 + b), 1 / 61
    return Case(f"Two searches rank the same passages. Passage P is number {a} in the first list and number {b} in the second. Passage Q is number 1 in the first list and missing in the second. A passage gets 1 / (60 + rank) from each list it is in.",
                "What is the joined score of passage P?", [f"1 / (60 + {a}) + 1 / (60 + {b}) = {x:.4f}", f"1 / (60 + 1) = {y:.4f}"], [(round(x, 4), [60, a, b]), (round(y, 4), [60])])


@deep("angle_not_length", ML, UG, "Comparing two vectors by their angle", points=[
    "The dot product grows with the lengths of the vectors as well as with their agreement in direction",
    "Dividing by both lengths leaves only the direction; the result lies between -1 and 1",
    "If all vectors have length 1, dot product and cosine are the same number, which is why stores normalise once and then use the cheaper dot product",
    "Stretching one of the vectors changes the dot product but not the cosine, shown with the numbers"],
    whys=["Why do we divide by the lengths?", "When do both measures give the same order of results?"],
    breaks="one of the vectors is the zero vector", myth="The passage with the largest dot product always points most nearly in the direction of the question.")
def _(r):
    a, b = (tuple(k * x for x in t) for k, t in ((r.randint(1, 3), r.choice([(3, 4), (4, 3), (5, 12), (8, 15)])), (r.randint(1, 3), r.choice([(4, 3), (12, 5), (0, 5), (15, 8), (3, 4)]))))
    if a[0] * b[1] == a[1] * b[0]:
        return None
    d, la, lb = a[0] * b[0] + a[1] * b[1], round(math.hypot(*a)), round(math.hypot(*b))
    return Case(f"The vector of a question is ({a[0]}, {a[1]}) and the vector of a passage is ({b[0]}, {b[1]}).", "What is the cosine of the angle between them?",
                [f"{a[0]} \\times {b[0]} + {a[1]} \\times {b[1]} = {d}", f"\\sqrt{{{a[0]}^2 + {a[1]}^2}} = {la}", f"\\sqrt{{{b[0]}^2 + {b[1]}^2}} = {lb}", f"{d} / ({la} \\times {lb}) = {n4(d / la / lb)}"], [(d / la / lb, [d, la, lb]), (d, [*a, *b])])


@deep("search_sets_the_limit", ML, PRO, "The search sets the limit", points=[
    "The answer can be right only if the passage was found and the model then used it well, so the two shares are multiplied",
    "The second share is conditional: it is measured only on questions where the passage was found",
    "A perfect model still cannot pass the share of questions where the passage was found",
    "This says where to work first: compare what each part could gain at most"],
    whys=["Why do we multiply the two numbers and not take their average?", "Why does a better language model help so little here?"],
    breaks="the model can answer many questions from what it already knew, without any passage", myth="If the answers are wrong, a stronger language model is the thing to buy.")
def _(r):
    a, b = r.randint(55, 90), r.randint(75, 97)
    return Case(f"In a system that answers from documents, the search brings the right passage for {a} percent of the questions. When it does, the model answers correctly in {b} percent of the cases. Without the passage it is wrong.",
                "What share of all questions is answered correctly, as a number between 0 and 1?", [f"{a / 100} \\times {b / 100} = {n4(a * b / 1e4)}"], [(a * b / 1e4, [a / 100, b / 100])])


# ── agents ──────────────────────────────────────────────────────────────────

@deep("many_steps_in_a_row", ML, PRO, "Why long tasks fail", points=[
    "The task succeeds only if every step does, so the probabilities are multiplied, once for each step",
    "The product falls with every step even when each step is very reliable, shown for a few lengths",
    "This assumes that steps fail independently and that no mistake is noticed",
    "What helps: fewer steps, or checks that let the agent notice and repeat a failed step"],
    whys=["Every step is nearly always right. Why does the whole thing fail so often?", "Why does a check after each step change the picture so much?"],
    breaks="the agent notices half of its mistakes and repeats that step", myth="If each step works 95 times in 100, the whole task works about 95 times in 100.")
def _(r):
    p, n = r.choice([0.9, 0.95, 0.97, 0.98, 0.99]), r.randint(5, 30)
    return Case(f"An agent needs {n} steps for a task. Each step succeeds with probability {p}, and one failed step spoils the task.", "How probable is it that the whole task succeeds?",
                [f"{p}^{{{n}}} = {n4(p ** n)}"], [(p ** n, [p, n])])


@deep("reading_it_all_again", ML, PRO, "What a growing history costs", points=[
    "Every call sends the whole history again, because the model keeps nothing between calls",
    "The history of call number i holds the start and what the i - 1 calls before it added",
    "The added part sums to 1 + 2 + ... and so grows with the square of the number of calls, while the fixed part grows only in proportion",
    "What helps: a cache for the unchanged beginning, or a summary in place of old steps, and what each of them costs"],
    whys=["Why is a task with twice as many steps more than twice as expensive?", "Where does the number for all steps together come from?"],
    breaks="the unchanged beginning of the history is cached at a tenth of the price", myth="The cost of an agent is the number of steps times the cost of the first step.")
def _(r):
    b, s, n = r.randint(1, 6) * 1000, r.randint(2, 15) * 100, r.randint(5, 20)
    t = n * b + s * n * (n - 1) // 2
    return Case(f"The first call of an agent sends {b} tokens. Every step adds {s} tokens to the history, and each call sends the whole history. The agent makes {n} calls.",
                "How many tokens are sent in all calls together?", [f"{n} \\times {b} = {n * b}", f"{s} \\times {n} \\times ({n} - 1) / 2 = {s * n * (n - 1) // 2}", f"{n * b} + {s * n * (n - 1) // 2} = {t}"], [(t, [n * b, s * n * (n - 1) // 2]), (n * b, [n, b])])


@deep("trying_again", SYS, PRO, "Trying again after an error", points=[
    "It fails only if all tries fail, so the failure probabilities are multiplied and the result is taken from 1",
    "This holds only if the tries are independent; during an outage all of them fail together",
    "A lost reply does not mean that the action was not done, so repeating it can do it twice",
    "A request number that the server remembers makes repeating safe; waiting longer before each try keeps a weak server from being flooded"],
    whys=["Why do we compute the chance of failing and not of succeeding?", "Why is it dangerous to repeat a payment but not a search?"],
    breaks="the service is down for everyone for ten minutes", myth="An error message means that nothing happened on the other side.")
def _(r):
    p, k = r.randint(8, 19) / 20, r.randint(2, 4)
    q = round(1 - p, 2)
    return Case(f"A call to a tool succeeds with probability {p}. If it fails, the agent tries again, with at most {k} tries in all.", "How probable is it that one of the tries succeeds?",
                [f"1 - {p} = {q}", f"1 - {q}^{k} = {n4(1 - q ** k)}"], [(1 - q ** k, [q, k]), (q, [p])])


@deep("a_checker_after_the_work", ML, PRO, "What a checker really removes", points=[
    "Wrong results that remain are the wrong ones the checker lets through, not all wrong ones",
    "The checker also rejects some right results, and these cost work although nothing was wrong",
    "How trustworthy an alarm is depends on how many results are wrong in the first place",
    "A checker that makes the same mistakes as the worker catches little, whatever its rate on other mistakes"],
    whys=["Why are some of the rejected results right?", "Why does the same checker look worse when the worker gets better?"],
    breaks="worker and checker are the same model with the same blind spots", myth="A checker that finds 90 percent of the mistakes is right in 90 percent of its alarms.")
def _(r):
    n, e, c, f = 1000, r.randint(5, 30) * 10, r.choice([0.6, 0.7, 0.8, 0.9]), r.choice([0.05, 0.1])
    left, al, fa = round(e * (1 - c)), round(e * c), (n - e) * f
    return Case(f"An agent produces {n} results, and {e} of them are wrong. A checker rejects {n4(c * 100)} percent of the wrong ones and, by mistake, {n4(f * 100)} percent of the right ones.",
                "How many wrong results remain after the checker?", [f"{e} \\times (1 - {c}) = {left}", f"({n} - {e}) \\times {f} = {n4(fa)}", f"{al} / ({al} + {n4(fa)}) = {n4(al / (al + fa))}"], [(left, [e, c]), (fa, [n, e, f]), (al / (al + fa), [al, fa])])


# ── running a model ─────────────────────────────────────────────────────────

@deep("nothing_read_twice", ML, MS, "What the cache of a language model saves", points=[
    "Each new token needs the keys and values of all tokens before it, and these do not change when a token is added",
    "They do not change because a token only looks back, never at later ones",
    "Without a cache every step processes the whole text again; with it, one new token",
    "The price is memory that grows with every token, and the new token still has to look at all stored ones"],
    whys=["Why may we keep the old keys and values? The text has changed.", "Why do we store keys and values, but not the queries?"],
    breaks="a word in the middle of the prompt is changed", myth="With the cache, a new token costs the same however long the text already is.")
def _(r):
    p, n = r.randint(2, 40) * 50, r.randint(4, 30) * 10
    a, b = n * p + n * (n - 1) // 2, p + n - 1
    return Case(f"A model reads a prompt of {p} tokens and writes {n} tokens, one after the other. Without a cache it processes the whole text so far for each new token. With a cache it processes each token once.",
                "How many tokens are processed without the cache?", [f"{n} \\times {p} + {n} \\times ({n} - 1) / 2 = {a}", f"{p} + {n} - 1 = {b}", f"{a} / {b} = {n4(a / b)}"], [(a, [n, p]), (b, [p, n])])


@deep("guess_then_check", ML, MS, "A small model guesses, a large one checks", points=[
    "The large model can check several guessed tokens in one pass, because all of them are known when the pass starts",
    "Guesses count only up to the first wrong one, so the chance that token number i is kept is the acceptance rate to the power i",
    "Even when a guess is rejected, the pass itself gives one right token, so there is never less than one",
    "With the right acceptance rule the text has the same distribution as without guessing; the gain shrinks when guesses are poor or the small model is slow"],
    whys=["Why is one pass over several tokens hardly slower than one pass over a single token?", "Why are all guesses after the first wrong one thrown away?"],
    breaks="the small model agrees with the large one only one time in five", myth="The text gets worse, because a weaker model wrote part of it.")
def _(r):
    a, k = r.randint(6, 19) / 20, r.randint(2, 4)
    t = sum(a ** i for i in range(k + 1))
    return Case(f"A small model guesses {k} tokens, and the large model checks them in one pass. Each guess is accepted with probability {a}, if all before it were. After the accepted guesses the large model adds one token of its own.",
                "How many tokens does one pass of the large model give on average?", ["1 + " + " + ".join(f"{a}^{i}" if i > 1 else f"{a}" for i in range(1, k + 1)) + f" = {n4(t)}"], [(t, [a])])


@deep("fewer_bits", ML, PRO, "Weights with fewer bits", points=[
    "With b bits there are 2 to the power b values, and so one gap less than values between smallest and largest",
    "Rounding goes to the nearest value, so the error is at most half a gap",
    "One very large weight stretches the range and makes the gaps wide for all the others, which is why small groups get a range of their own",
    "Each bit less about doubles the error, while the memory shrinks only in proportion"],
    whys=["Why is the largest error half a gap and not a whole one?", "Why do we give every small group of weights its own scale?"],
    breaks="one weight in the group is twenty times as large as the others", myth="Going from 8 to 4 bits makes the rounding error twice as large.")
def _(r):
    b, m = r.choice([2, 3, 4]), r.randint(3, 30) / 10
    g = 2 * m / (2 ** b - 1)
    return Case(f"A group of weights lies between -{m} and {m}. They are stored with {b} bits, as evenly spaced values that include both ends.", "What is the distance between two neighbouring values?",
                [f"2^{b} - 1 = {2 ** b - 1}", f"2 \\times {m} / {2 ** b - 1} = {n4(g)}", f"{n4(g)} / 2 = {n4(g / 2)}"], [(g, [m, 2 ** b - 1]), (g / 2, [g])])


@deep("bigger_batches", ML, PRO, "Speed for all, speed for one", points=[
    "Part of a step costs the same for any batch, so more requests share it",
    "Tokens per second for everybody rises with the batch, but flattens, because the part that grows with each request takes over",
    "Every single user waits longer for each token, since a step takes longer",
    "So the right batch depends on how long a user may wait, and memory for the caches sets another limit"],
    whys=["Why does the total speed stop growing when we add more users?", "Why does a user get slower text although the machine as a whole is faster?"],
    breaks="the caches of the requests no longer fit into memory", myth="Twice the batch gives twice the speed.")
def _(r):
    f, v, b = r.randint(10, 40), r.choice([0.5, 1, 2]), r.choice([4, 8, 16, 32])
    t = f + v * b
    return Case(f"One step of a model gives one token to every request in the batch. It takes {f} ms plus {n4(v)} ms for each request. The batch has {b} requests.", "How many tokens per second does the machine give in all?",
                [f"{f} + {n4(v)} \\times {b} = {n4(t)}", f"{b} \\times 1000 / {n4(t)} = {n4(b * 1000 / t)}", f"1000 / {n4(t)} = {n4(1000 / t)}"], [(b * 1000 / t, [b, 1000, t]), (t, [f, v, b])])


@deep("reading_the_weights", ML, MS, "Why memory speed limits the writing", points=[
    "For each new token every weight is read once, so the time is at least model size divided by memory speed",
    "The arithmetic on them is quick: with one request there is only one multiplication and one addition per weight read",
    "Reading a prompt is different: many tokens share one reading of the weights, so there the arithmetic is the limit",
    "It follows that fewer bits per weight, or several requests per step, speed up writing, and faster arithmetic alone does not"],
    whys=["Why does a chip with twice the arithmetic not write any faster here?", "Why is reading the prompt so much quicker per token than writing?"],
    breaks="thirty requests are served in one step", myth="The number of operations per second decides how fast a chip writes text.")
def _(r):
    p, q, bw = r.choice([7, 8, 13, 14, 32]), r.choice([1, 2, 0.5]), r.choice([100, 200, 400, 800])
    s = p * q
    return Case(f"A model has {p} billion weights of {n4(q * 8)} bits. The memory delivers {bw} GB per second. For each token that is written, all weights are read once.", "How many tokens per second can be written at most?",
                [f"{p} \\times {n4(q * 8)} / 8 = {n4(s)}", f"{bw} / {n4(s)} = {n4(bw / s)}"], [(bw / s, [bw, s]), (s, [p, q * 8, 8])])


# ── deep learning ───────────────────────────────────────────────────────────

@deep("fading_gradient", ML, UG, "How a gradient fades", points=[
    "By the chain rule the gradient at the first layer is a product with one factor for each layer",
    "The slope of the sigmoid is s(1 - s), which is largest at s = 0.5 and there only 0.25",
    "A product of factors below 1 shrinks exponentially with depth, so early layers hardly change",
    "What helps acts on the factors: a slope of 1 for positive inputs, or an added path with a slope of 1; factors above 1 make the opposite problem"],
    whys=["Where does the 0.25 come from?", "Why do the first layers suffer and not the last ones?"],
    breaks="every weight is 8", myth="The first layers learn slowly because they are far from the data.")
def _(r):
    n, w = r.randint(3, 8), r.choice([0.8, 1, 1.2, 1.6, 2, 2.4, 3])
    f = 0.25 * w
    if f ** n < 1e-3:
        return None
    return Case(f"A network has {n} layers in a row, each with one sigmoid neuron and the weight {n4(w)}. At best, the slope of a sigmoid is 0.25.", "By what factor is the gradient multiplied, at best, on its way back through all layers?",
                ["0.5 \\times (1 - 0.5) = 0.25", f"0.25 \\times {n4(w)} = {n4(f)}", f"{n4(f)}^{{{n}}} = {n4(f ** n)}"], [(f ** n, [f, n]), (0.25, [0.5]), (f, [0.25, w])])


@deep("a_way_around", ML, MS, "Why a way around the layer helps", points=[
    "The output is the input plus what the layer adds, so the slope is 1 plus the slope of the layer",
    "The 1 is there however small the layer's own slope is, so the gradient does not vanish",
    "Multiplied out, the product is a sum over all paths, and one of them goes around every layer",
    "Adding needs equal shapes, and slopes that stay above 1 can still grow with depth, which is why normalisation is used as well"],
    whys=["Why do we add the input instead of just making the layer better?", "Where does the 1 in the slope come from?"],
    breaks="input and output of the layer have different sizes", myth="The way around helps because the network can skip layers it does not need and so becomes shallower.")
def _(r):
    a, n = r.choice([0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]), r.randint(2, 8)
    if a ** n < 1e-3:
        return None
    return Case(f"Each of {n} layers has a slope of {a}. In a second network each layer adds its input to its output, so that the slope of a layer becomes 1 + {a}.", "By what factor is the gradient multiplied through all layers of the second network?",
                [f"(1 + {a})^{{{n}}} = {n4((1 + a) ** n)}", f"{a}^{{{n}}} = {n4(a ** n)}"], [((1 + a) ** n, [a, n])])


@deep("starting_weights", ML, MS, "How large should the first weights be?", points=[
    "The output is a sum of many independent products, and variances of independent terms add up",
    "With mean 0, the variance of one product is the product of the two variances, so the sum has n times that",
    "To keep the variance the same from layer to layer, n times the weight variance has to be 1",
    "If it is not 1, the signal grows or shrinks exponentially with depth; an activation that cuts off half the values needs a factor of 2"],
    whys=["Why does the right size of a weight depend on the number of inputs?", "Why may we not start with all weights equal to 0?"],
    breaks="all weights start with the same value", myth="Small random numbers are fine as a start, whatever the width of the layer is.")
def _(r):
    n, v = r.choice([64, 100, 128, 256, 400, 512]), r.choice([0.01, 0.02, 0.005])
    k = r.randint(2, 4)
    q = n * v
    return Case(f"A neuron adds up {n} products of an input and a weight. All are independent with mean 0, the inputs have variance 1 and the weights variance {v}. There are {k} such layers, one after the other, without an activation.",
                "What is the variance after the first layer?", [f"{n} \\times 1 \\times {v} = {n4(q)}", f"{n4(q)}^{k} = {n4(q ** k)}", f"1 / {n} = {n4(1 / n)}"], [(q, [n, v]), (q ** k, [q, k])])


@deep("dropping_neurons", ML, UG, "Switching off neurons while training", points=[
    "In training a neuron is on only part of the time, so on average it passes on less than in use",
    "Dividing by the keep probability in training makes the average equal to the full value, so nothing has to change in use",
    "The two possible outputs and their probabilities give this average, shown with the numbers",
    "Why it helps: no neuron can rely on one particular other neuron; it adds noise, so it hurts a network that is still too small"],
    whys=["Why is the output made larger for the neurons that stay on?", "Why do we not drop neurons when the network is used?"],
    breaks="somebody forgets to switch dropping off when the network is used", myth="Dropping removes the least useful neurons.")
def _(r):
    k, x = r.choice([0.5, 0.8, 0.9, 0.75]), r.randint(2, 20)
    return Case(f"A neuron has the output {x}. In training it stays on with probability {k}, and its output is then divided by {k}. Otherwise it gives 0.", "What does the neuron give when it stays on?",
                [f"{x} / {k} = {n4(x / k)}", f"{k} \\times {n4(x / k)} + {n4(1 - k)} \\times 0 = {x}"], [(x / k, [x, k]), (x, [k, x / k])])


@deep("prediction_minus_truth", ML, MS, "The gradient of softmax and cross-entropy", points=[
    "The gradient for each score is its probability minus 1 for the right class, and its probability minus 0 for the others",
    "It comes from the derivative of minus the logarithm of the softmax: the score of the right class appears directly, and the logarithm of the sum gives back the probabilities",
    "The gradients add up to 0: what the right class gains, the others lose",
    "It is large when the model is wrong and sure, and goes to 0 when it is right, while with a squared error the slope would vanish for a model that is sure and wrong"],
    whys=["Why does the score of a wrong class get a gradient at all?", "Where does the minus 1 come from?"],
    breaks="the label itself is wrong", myth="Only the score of the right class is changed by a training step.")
def _(r):
    a = r.randint(10, 60) / 100
    b = r.randint(10, 100 - int(a * 100) - 5) / 100
    c = round(1 - a - b, 2)
    return Case(f"A classifier gives three classes the probabilities {a}, {b} and {c}. The first class is the right one. The loss is the cross-entropy, and we look at the gradient for the three scores before the softmax.",
                "What is the gradient for the score of the first class?", [f"{a} - 1 = {n4(a - 1)}", f"{b} - 0 = {b}", f"{c} - 0 = {c}", f"({n4(a - 1)}) + {b} + {c} = 0"], [(round(a - 1, 2), [a])])


@deep("one_weight_used_twice", ML, UG, "One weight in two places", points=[
    "A weight that is used in two places influences the result on two paths",
    "The gradient is the sum over the paths: each use is treated as if it were a weight of its own, and the parts are added",
    "A small change of the weight, computed directly, gives the same number",
    "This is how a filter that slides over an image, or a layer that reads one word after another, gets its gradient"],
    whys=["Why do we add the two gradients and not multiply them?", "How can I check without the rule that the number is right?"],
    breaks="the second use takes place in a layer that is frozen", myth="Each weight has one place in the network, so it has one path to the loss.")
def _(r):
    w, x = r.randint(2, 6), r.randint(2, 9)
    return Case(f"A tiny network computes h = w times x and then y = w times h, with the same weight w both times. Here w = {w} and x = {x}.", "What is the derivative of y with respect to w?",
                [f"{w} \\times {x} = {w * x}", f"{w} \\times {w * x} = {w * w * x}", f"{w * x} + {w} \\times {x} = {2 * w * x}"], [(2 * w * x, [w * x, w, x]), (w * w * x, [w, w * x])])


@deep("what_a_pixel_sees", ML, UG, "How far a pixel can see", points=[
    "A result of the first layer sees as many pixels as the filter is wide; each further layer adds a filter width minus 1",
    "The reason: neighbouring results see almost the same pixels, so only the ones at the two ends are new",
    "Several small layers see as much as one large filter with fewer weights, and with more activations in between",
    "Steps larger than 1 make it grow much faster, because neighbouring results then lie further apart in the image"],
    whys=["Why does each layer add two pixels and not three?", "Why do we not take one large filter right away?"],
    breaks="the second layer moves in steps of 2", myth="A layer with filters of width 3 always sees just three pixels of the image.")
def _(r):
    n, c = r.randint(2, 9), r.choice([1, 4, 8, 16, 32])
    s = 1 + 2 * n
    return Case(f"An image network has {n} layers with filters of 3 by 3 that move one pixel at a time. Every layer has {c} input {'channel' if c == 1 else 'channels'} and as many output channels, and there are no bias weights.", "How many pixels wide is the part of the image that one result of the last layer sees?",
                [f"1 + {n} \\times 2 = {s}", f"{n} \\times 3 \\times 3 \\times {c} \\times {c} = {9 * n * c * c}", f"{s} \\times {s} \\times {c} \\times {c} = {s * s * c * c}"], [(s, [n, 2]), (9 * n * c * c, [n, 3, c])])


# ── algebra ─────────────────────────────────────────────────────────────────

@deep("best_line_through_zero", LA, UG, "The best line through the origin", points=[
    "No single slope hits all points, so we minimise the sum of the squared vertical errors",
    "At the best slope the errors, seen as a vector, stand at a right angle to the x values; otherwise a small change of the slope would still help",
    "That condition is one equation for the slope, and solving it gives the sum of x times y over the sum of x squared",
    "It is not the mean of the slopes of the single points: points with a large x count more"],
    whys=["Why do we square the errors?", "Where does the formula for the slope come from?"],
    breaks="one of the points was typed in with a value ten times too large", myth="The best slope is the average of the slopes of the single points.")
def _(r):
    xs = r.sample([1, 2, 3, 4, 5], 3)
    m = r.randint(1, 4)
    ys = [m * x + r.choice([-1, 0, 1]) for x in xs]
    if len({y / x for x, y in zip(xs, ys)}) < 3:
        return None
    a, b = sum(x * y for x, y in zip(xs, ys)), sum(x * x for x in xs)
    return Case("Three points are measured: " + ", ".join(f"({x}, {y})" for x, y in zip(xs, ys)) + ". We look for the line y = k times x that has the smallest sum of squared errors.", "What is the best k?",
                [" + ".join(f"{x} \\times {y}" for x, y in zip(xs, ys)) + f" = {a}", " + ".join(f"{x}^2" for x in xs) + f" = {b}", f"{a} / {b} = {n4(a / b)}"], [(a / b, [a, b]), (a, xs + ys), (b, xs)])


@deep("shadow_on_a_line", LA, UG, "The shadow of a vector", points=[
    "The nearest point on the line is the one from which the rest stands at a right angle to the line",
    "Setting the dot product of the rest and the direction to 0 gives the factor; it is not a formula to be learned",
    "We divide by a times a because the direction need not have length 1; doubling the direction halves the factor and leaves the shadow unchanged",
    "The check with numbers: the dot product of rest and direction is 0"],
    whys=["Why is the right angle the shortest way?", "Why do we divide by the direction times itself?"],
    breaks="the direction is the zero vector", myth="The factor in front of the direction is the length of the shadow.")
def _(r):
    a, b = (r.randint(1, 4), r.randint(1, 4)), (r.randint(-2, 8), r.randint(1, 8))
    d, s = a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2
    if d <= 0 or a[0] * b[1] == a[1] * b[0]:
        return None
    return Case(f"The vector b = ({b[0]}, {b[1]}) is projected onto the line in the direction a = ({a[0]}, {a[1]}). The projection is a factor times a.", "What is the factor?",
                [f"{a[0]} \\times ({b[0]}) + {a[1]} \\times {b[1]} = {d}", f"{a[0]}^2 + {a[1]}^2 = {s}", f"{d} / {s} = {n4(d / s)}"], [(d / s, [d, s]), (d, [*a, *b]), (s, a)])


@deep("again_and_again", LA, UG, "Applying a matrix again and again", points=[
    "Along an eigenvector the matrix only stretches, so repeating it raises the eigenvalue to a power",
    "Any start is a mix of the eigenvectors, and each share grows by its own factor",
    "The share with the largest eigenvalue takes over, and the ratio of the two eigenvalues says how fast",
    "It fails if the start has nothing of the strongest direction, or if the two largest eigenvalues are equally large"],
    whys=["Why does nearly every start end up in the same direction?", "Why does the ratio decide about the speed, and not the size of the eigenvalues?"],
    breaks="both eigenvalues have the same size", myth="The result depends mostly on the vector we start with.")
def _(r):
    a, b, n = r.randint(3, 8), r.randint(1, 2), r.randint(3, 6)
    return Case(f"A matrix stretches the direction u by {a} and the direction v by {b}. We start with u + v and apply the matrix {n} times.", "How many times as large as the share of v is the share of u in the end?",
                [f"{a}^{n} = {a ** n}", f"{b}^{n} = {b ** n}", f"{a ** n} / {b ** n} = {n4((a / b) ** n)}"], [((a / b) ** n, [a ** n, b ** n]), (a ** n, [a, n])])


@deep("area_of_the_new_square", LA, UG, "What a determinant says", points=[
    "The columns of the matrix are where the two unit arrows land, and the determinant is the area of the parallelogram between them",
    "Every shape is stretched by this same factor, because it can be cut into small squares",
    "The formula follows from the big rectangle minus the pieces around the parallelogram, or by sliding one side along itself",
    "0 means that the plane is pressed onto a line, so the step cannot be undone; a negative sign means it was turned over"],
    whys=["Why do we subtract b times c?", "Why can a matrix with determinant 0 not be inverted?"],
    breaks="the second column is a multiple of the first", myth="A matrix with large numbers in it always has a large determinant.")
def _(r):
    a, b, c, d = r.randint(2, 7), r.randint(0, 4), r.randint(0, 4), r.randint(2, 7)
    v, s = a * d - b * c, r.randint(2, 9)
    if v <= 1:
        return None
    return Case(f"A matrix has the first row {a}, {b} and the second row {c}, {d}. It is applied to a shape with an area of {s}.", "What is the determinant of the matrix?",
                [f"{a} \\times {d} - {b} \\times {c} = {v}", f"{v} \\times {s} = {v * s}"], [(v, [a, d, b, c]), (v * s, [v, s])])


@deep("completing_the_square", LA, "class_11", "Finding the lowest point without calculus", points=[
    "A square is never negative and is 0 at exactly one place, so the lowest point can be read off once x stands only inside a square",
    "Half of the number in front of x goes into the bracket, because the bracket multiplied out gives twice that product",
    "The square of that half was added, so it must be taken away again; nothing about the function has changed",
    "In the picture: a square with side x and two strips along it, with a missing corner"],
    whys=["Why do we take half of the number in front of x?", "Why may we simply add a number and take it away again?"],
    breaks="there is a minus in front of x squared", myth="The lowest point is where x is 0, because x squared is smallest there.")
def _(r):
    b, c = r.randint(1, 8), r.randint(1, 40)
    return Case(f"The function is f(x) = x^2 + {2 * b}x + {c}.", "What is the smallest value of f?", [f"{2 * b} / 2 = {b}", f"{c} - {b}^2 = {c - b * b}", f"(-{b})^2 + {2 * b} \\times (-{b}) + {c} = {c - b * b}"], [(c - b * b, [c, b])])


# ── calculus ────────────────────────────────────────────────────────────────

@deep("slope_as_a_limit", CA, "class_12", "What a slope at one point is", points=[
    "One point does not have a slope by itself; we take a second point and let it move closer",
    "The step h is cancelled while it is not 0, and only after that it goes to 0; so nothing is ever divided by 0",
    "The slope between the points is 2a + h, shown for a few smaller and smaller h",
    "The limit needs the same value from both sides, which fails at a corner"],
    whys=["If h becomes 0, are we not dividing 0 by 0?", "Why does the last h simply disappear?"],
    breaks="the function has a corner at this point", myth="The derivative is only an approximation, because h is never exactly 0.")
def _(r):
    a, h = r.randint(2, 15), r.choice([0.1, 0.5, 0.01, 0.2])
    return Case(f"We look at f(x) = x^2 near x = {a} and take a second point at a distance of h = {h}.", "What is the slope of the line through the two points?",
                [f"(({a} + {h})^2 - {a}^2) / {h} = {n4(2 * a + h)}", f"2 \\times {a} + {h} = {n4(2 * a + h)}", f"2 \\times {a} = {2 * a}"], [(2 * a + h, [a, h])])


@deep("rates_multiply", CA, "class_12", "Why rates in a chain are multiplied", points=[
    "A small change passes through the inner function first and is stretched, and the result is stretched again by the outer one",
    "The slope of the outer function is taken at the value of the inner function, not at x",
    "A small step in x, followed through with numbers, gives nearly the product",
    "Units show it as well: the middle quantity cancels"],
    whys=["Why do we multiply and not add?", "Why is the outer slope not taken at x itself?"],
    breaks="the inner function is flat at this point", myth="The derivative of a function inside another is the derivative of the outer at x times the derivative of the inner at x.")
def _(r):
    a, b, x = r.randint(2, 6), r.randint(1, 9), r.randint(1, 5)
    u = a * x + b
    return Case(f"The inner function is u = {a}x + {b}, and the outer one is y = u^2. We look at x = {x}.", "How fast does y change with x at this point?",
                [f"{a} \\times {x} + {b} = {u}", f"2 \\times {u} = {2 * u}", f"{2 * u} \\times {a} = {2 * u * a}"], [(2 * u * a, [2 * u, a]), (u, [a, x, b])])


@deep("growing_rectangle", CA, "class_12", "The product rule in a picture", points=[
    "The product is the area of a rectangle, and when both sides grow, two strips and a small corner are added",
    "One strip is the first side times the growth of the second, the other the reverse, which gives the two terms",
    "The corner is a product of two small changes, so it becomes negligible compared with the strips as the time step shrinks",
    "The product of the two rates would only be the corner, and has the wrong units"],
    whys=["Why are there two terms and not one?", "Why may we forget the corner?"],
    breaks="one side grows while the other shrinks", myth="The derivative of a product is the product of the derivatives.")
def _(r):
    a, b, p, q = r.randint(3, 12), r.randint(3, 12), r.randint(1, 5), r.randint(1, 5)
    return Case(f"A rectangle is {a} cm wide and {b} cm high at this moment. The width grows by {p} cm per second and the height by {q} cm per second.", "How fast does the area grow at this moment, in square cm per second?",
                [f"{p} \\times {b} = {p * b}", f"{a} \\times {q} = {a * q}", f"{p * b} + {a * q} = {p * b + a * q}"], [(p * b + a * q, [p * b, a * q])])


@deep("area_from_strips", CA, "class_12", "An area made of thin strips", points=[
    "Each strip is a rectangle whose height is the function at one of its edges, so the sum is slightly too large or too small",
    "With right edges on a rising line the excess is a row of small triangles that together shrink as the strips get thinner",
    "The exact area is the number the sums close in on from both sides, not a sum of infinitely many zeros",
    "For a straight line the triangle gives the same number, which confirms it"],
    whys=["How can something exact come out of rectangles that never fit?", "Why does the error get smaller when I use more strips?"],
    breaks="the function jumps up without limit inside the interval", myth="An integral is an approximation that gets good enough with many strips.")
def _(r):
    b, n = r.randint(2, 12), r.choice([4, 5, 8, 10, 20])
    w = b / n
    s = w * w * n * (n + 1) / 2
    return Case(f"The area under y = x from 0 to {b} is covered with {n} strips of equal width. Each strip is as high as the line at its right edge.", "What is the total area of the strips?",
                [f"{b} / {n} = {n4(w)}", f"{n4(w)}^2 \\times {n} \\times ({n} + 1) / 2 = {n4(s)}", f"{b}^2 / 2 = {n4(b * b / 2)}"], [(s, [w, n]), (b * b / 2, [b, 2])])


@deep("steps_downhill", CA, UG, "How large may a step downhill be?", points=[
    "Each step multiplies the distance to the lowest point by the same factor: 1 minus learning rate times curvature",
    "If this factor lies between -1 and 1 the steps end at the lowest point; if it is negative they jump from side to side",
    "Above 2 divided by the curvature every step ends further away than it started",
    "With several directions the steepest one sets the limit, and the flat ones are then slow"],
    whys=["Why can a step in the right direction make things worse?", "Where does the limit for the learning rate come from?"],
    breaks="the learning rate is a little above 2 divided by the curvature", myth="A larger learning rate only means that we arrive sooner.")
def _(r):
    a, x, lr = r.choice([1, 2, 4, 5]), r.randint(2, 10), r.choice([0.1, 0.2, 0.05, 0.3])
    f = 1 - lr * a
    if abs(f) < 1e-9 or abs(f) >= 1:
        return None
    return Case(f"The function is f(x) = {a} x^2 / 2, so its slope at x is {a}x. We start at x = {x} and walk with the learning rate {lr}.", "Where are we after the first step?",
                [f"{x} - {lr} \\times {a} \\times {x} = {n4(x * f)}", f"1 - {lr} \\times {a} = {n4(f)}", f"{x} \\times ({n4(f)})^2 = {n4(x * f * f)}", f"2 / {a} = {n4(2 / a)}"], [(x * f, [x, lr, a]), (x * f * f, [x, f])])


@deep("root_near_one", CA, UG, "Replacing a curve by its tangent", points=[
    "Close to a point a smooth curve and its tangent are hardly different, so the tangent can stand in for the curve",
    "The slope of the square root at 1 is one half, and that is where the half comes from",
    "The error grows with the square of the distance: half the distance, about a quarter of the error",
    "The estimate is too large, because the square root bends down and stays under its tangent"],
    whys=["Why do we take half of x?", "How do I know how wrong the estimate is without a calculator?"],
    breaks="x is 3 instead of a small number", myth="If the estimate is off by a little at one place, it is off by the same amount everywhere.")
def _(r):
    x = r.randint(1, 60) / 200
    t = round(math.sqrt(1 + x), 5)
    return Case(f"We estimate the square root of 1 + x for x = {x} in the head, by following the tangent of the square root at 1.", "What does the estimate give?",
                [f"1 + {x} / 2 = {1 + x / 2:g}", f"\\sqrt{{{1 + x:g}}} = {t}", f"{x}^2 / 8 = {n4(x * x / 8)}"], [(1 + x / 2, [x, 2])])


@deep("most_area_for_the_fence", CA, "class_12", "The largest field for a fixed fence", points=[
    "The length of the fence ties the two sides together, so there is only one free quantity",
    "At the best shape a small shift d from one side to the other costs only d squared, which is negligible beside d; if there were a change in proportion to d, one direction would still improve the area",
    "This makes both sides equal, and the same reasoning gives another answer when one side needs no fence",
    "A derivative of 0 alone does not say that it is a maximum; the ends, where the area is 0, show it"],
    whys=["Why is the area largest just when the derivative is 0?", "Why does the best shape change when there is a wall on one side?"],
    breaks="one long side is a wall that needs no fence", myth="With the same fence every rectangle has the same area.")
def _(r):
    s, d = r.randint(5, 60), r.randint(1, 4)
    return Case(f"A rectangular field gets a fence of {4 * s} m on all four sides.", "What is the largest possible area, in square metres?",
                [f"{4 * s} / 4 = {s}", f"{s} \\times {s} = {s * s}", f"({s} - {d}) \\times ({s} + {d}) = {s * s - d * d}"], [(s * s, [s]), (s, [4 * s, 4])])


# ── systems ─────────────────────────────────────────────────────────────────

@deep("bucket_of_tokens", SYS, PRO, "A bucket that limits requests", points=[
    "Tokens flow in at a fixed rate up to the size of the bucket, a request takes one, and without a token it is refused",
    "In any span of time at most a full bucket plus what flowed in can pass: the size allows a burst, the rate sets the long-term average",
    "Only the number of tokens and the time of the last request have to be stored; the refill is computed when the next request comes",
    "Several servers must share this state and change it in one indivisible step, or each of them lets the full amount through"],
    whys=["Why do we need both a bucket size and a rate?", "Why can we do without a timer that fills the bucket?"],
    breaks="three servers each keep a bucket of their own", myth="A limit of 10 per second means that never more than 10 requests pass within one second.")
def _(r):
    b, q, t = r.randint(5, 50), r.randint(1, 20), r.randint(2, 30)
    return Case(f"A bucket holds at most {b} tokens and gets {q} new ones per second. Every request takes one token, and without a token it is refused. The bucket is full, and then requests arrive without pause for {t} seconds.",
                "How many requests can pass in this time?", [f"{q} \\times {t} = {q * t}", f"{b} + {q * t} = {b + q * t}"], [(b + q * t, [b, q * t]), (q * t, [q, t])])


@deep("one_more_server", SYS, PRO, "Adding a server without moving everything", points=[
    "With the remainder of a division, the server of almost every key changes when the number of servers changes",
    "On a ring a key belongs to the next server along it, so a new server takes over only the piece just before it",
    "With evenly spread servers that is one part in the new number of servers, which is also the least that is needed for balance",
    "One point per server gives very uneven pieces, so each server gets many points; and a cache that loses its keys all at once sends the whole load to the database"],
    whys=["Why do nearly all keys move when we divide by one more?", "Why does only one neighbour lose keys on the ring?"],
    breaks="each server has only a single point on the ring", myth="If the number of servers grows by a tenth, about a tenth of the keys move, whatever the method is.")
def _(r):
    n, k = r.randint(4, 19), r.randint(1, 9)
    keys = n * (n + 1) * k * 10
    return Case(f"{keys} keys are spread evenly over {n} servers, and one more server is added. With the first method a key goes to the server numbered by the remainder of its hash divided by the number of servers, and then {n} of every {n + 1} keys change their server. With a ring, only the keys move that the new server takes over.",
                "How many keys move with the ring, if the new server gets an even share?", [f"{keys} / ({n} + 1) = {keys // (n + 1)}", f"{keys} \\times {n} / ({n} + 1) = {keys * n // (n + 1)}"], [(keys // (n + 1), [keys, n]), (keys * n // (n + 1), [keys, n])])


@deep("mostly_from_the_cache", SYS, PRO, "What a cache does to the mean time", points=[
    "The mean weighs the two times by how often they occur, so rare misses can still make up most of it",
    "Going from 90 to 95 percent hits halves the misses and so nearly halves the load on the database",
    "A miss costs more than having no cache, because the cache was asked first",
    "The mean hides that some users wait the full time; and when a popular entry runs out, many requests hit the database at once"],
    whys=["Why do a few misses decide the mean?", "Why is going from 90 to 95 percent such a large step?"],
    breaks="the entry that everybody asks for expires at the busiest moment", myth="With this many hits, the misses hardly matter for the mean time.")
def _(r):
    h, a, b = r.choice([0.8, 0.9, 0.95, 0.99]), r.randint(1, 5), r.randint(4, 40) * 10
    t = a + (1 - h) * b
    if (1 - h) * b < 2 * a:
        return None
    return Case(f"Every request asks the cache first, which takes {a} ms. In {n4(h * 100)} percent of the cases the answer is there. Otherwise the database is asked as well, which takes another {b} ms.", "What is the mean time of a request, in ms?",
                [f"1 - {h} = {n4(1 - h)}", f"{a} + {n4(1 - h)} \\times {b} = {n4(t)}"], [(t, [a, 1 - h, b])])


@deep("nearly_busy", SYS, PRO, "Why a nearly busy server is slow", points=[
    "Requests arrive irregularly, so a queue forms even though there is enough time on average",
    "Time lost while the server was idle cannot be made up later, and the less idle time there is, the longer a queue lives",
    "The wait grows with busy share over free share, so it more than doubles from 80 to 90 percent and explodes near 100",
    "There would be no queue only if arrivals and work were both regular; more irregular work makes it worse, and one shared queue for several servers makes it better"],
    whys=["The server is not even fully used. Why does anybody have to wait?", "Why does the wait not grow evenly with the load?"],
    breaks="requests arrive exactly evenly spaced and all take equally long", myth="A server that is busy 90 percent of the time has 10 percent in reserve, so nobody waits much.")
def _(r):
    s, u = r.randint(2, 20), r.choice([0.5, 0.6, 0.75, 0.8, 0.9, 0.95])
    w = s * u / (1 - u)
    return Case(f"One server handles requests that arrive at random. A request takes {s} ms on average, also at random, and the server is busy {n4(u * 100)} percent of the time. The mean wait in the queue is then the time per request times the busy share divided by the free share.",
                "How long does a request wait in the queue on average, in ms?", [f"1 - {u} = {n4(1 - u)}", f"{s} \\times {u} / {n4(1 - u)} = {n4(w)}", f"{n4(w)} + {s} = {n4(w + s)}"], [(w, [s, u, 1 - u]), (w + s, [w, s])])


@deep("groups_that_overlap", SYS, MS, "Why reading and writing groups must overlap", points=[
    "If written copies plus read copies are more than all copies, at least one copy that is read has the newest value",
    "This is counting: two groups that do not fit side by side must share a member",
    "The reader needs a version number to see which of the values is the newest one",
    "The split decides who waits and what may fail: many writes make reads cheap and the reverse; with the same number of copies unreachable, one side stops"],
    whys=["How can I be sure that I read the newest value without asking all copies?", "Which of the values I get is the right one?"],
    breaks="written copies plus read copies are exactly the number of all copies", myth="As soon as one copy confirmed the write, every reader sees the new value.")
def _(r):
    n = r.choice([3, 5, 7, 9, 11])
    w = r.randint((n + 1) // 2, n - 1)
    q = r.randint(n - w + 1, n - 1)
    return Case(f"A value is kept on {n} copies. A write counts as done when {w} copies have it, and a read asks {q} copies.", "On how many copies do the written and the read group overlap at least?",
                [f"{w} + {q} - {n} = {w + q - n}", f"{n} - {w} = {n - w}", f"{n} - {q} = {n - q}"], [(w + q - n, [w, q, n])])


@deep("slowest_of_many", SYS, PRO, "Waiting for the slowest of many", points=[
    "The page is finished only when the last part is there, so one slow part is enough",
    "The page is quick only if all parts are, so the probabilities are multiplied and taken from 1",
    "What is rare for one server becomes normal for a page that asks many of them",
    "What helps: asking a second server when the first is late, a time limit with a partial answer, or fewer parts"],
    whys=["Each server is slow only once in a hundred times. Why are so many pages slow?", "Why does the mean time of a server tell me so little here?"],
    breaks="all parts come from the same overloaded machine", myth="If one server in a hundred requests is slow, one page in a hundred is slow.")
def _(r):
    n, p = r.randint(2, 20) * 5, r.choice([0.99, 0.98, 0.95, 0.999])
    return Case(f"To build a page, {n} servers are asked at the same time, and the page needs all answers. Each server is quick with probability {p}, independently of the others.", "How probable is it that the page is slow?",
                [f"{p}^{{{n}}} = {n4(p ** n)}", f"1 - {n4(p ** n)} = {n4(1 - p ** n)}"], [(1 - p ** n, [p ** n]), (p ** n, [p, n])])


@deep("how_many_inside", SYS, UG, "How many are inside at once", points=[
    "Every request is inside for its own time, so in one second as much time is spent inside as requests arrive times how long each stays",
    "That time per second is the mean number inside; no assumption about order or irregularity is needed",
    "It holds only when as many leave as arrive in the long run; otherwise the number inside keeps growing",
    "Used the other way round it says how many connections or threads are needed, and that slower answers need more of them at the same traffic"],
    whys=["Why is it a product?", "Why do we suddenly need more connections when only the database got slower?"],
    breaks="more requests arrive than can be finished", myth="The number of connections depends only on how many requests per second there are.")
def _(r):
    a, w = r.randint(2, 50) * 10, r.choice([50, 80, 100, 200, 250, 500])
    return Case(f"A service gets {a} requests per second, and each of them stays for {w} ms on average. The numbers do not change over the day.", "How many requests are inside the service at once, on average?",
                [f"{w} / 1000 = {w / 1000}", f"{a} \\times {w / 1000} = {n4(a * w / 1000)}"], [(a * w / 1000, [a, w / 1000])])


# ── chance and data ─────────────────────────────────────────────────────────

@deep("how_sure_is_the_mean", PS, UG, "How sure a sample mean is", points=[
    "The mean of a sample varies less than single values, because high and low ones cancel, and by exactly the square root of the number",
    "Four times as many people halve the interval; twice as many do not",
    "The 1.96 cuts off 2.5 percent at each side of the bell curve",
    "The 95 percent belong to the method: about 95 of 100 such intervals contain the true mean; this one either does or does not"],
    whys=["Why do we divide by the square root and not by the number itself?", "What exactly are the 95 percent a percentage of?"],
    breaks="only friends of the researcher were asked", myth="95 percent of the people lie inside this interval.")
def _(r):
    k, s, m = r.choice([5, 6, 8, 10, 12, 20]), r.randint(2, 30), r.randint(40, 200)
    e = s / k
    return Case(f"{k * k} people are drawn at random and measured. Their mean is {m}, and the standard deviation in the whole population is known to be {s}.", "By how much does the 95 percent interval reach to each side of the mean?",
                [f"\\sqrt{{{k * k}}} = {k}", f"{s} / {k} = {n4(e)}", f"1.96 \\times {n4(e)} = {n4(1.96 * e)}"], [(1.96 * e, [1.96, e]), (e, [s, k])])


@deep("rare_illness", "medicine_health", UG, "A positive test for a rare illness", points=[
    "The question is what share of the positive tests come from ill people, so ill and healthy positives must both be counted",
    "The healthy are so many that a small error rate among them gives more positives than all the ill",
    "The test's own rates stay the same, while the answer changes with how common the illness is",
    "A second independent test helps so much because the group tested then has a much higher share of ill people"],
    whys=["The test is right most of the time. Why is a positive result so often wrong?", "Why does it matter how common the illness is, if the test is the same?"],
    breaks="only people with clear symptoms are tested", myth="If the test finds 90 percent of the ill, a person with a positive result is ill with a probability of 90 percent.")
def _(r):
    ill, se, fp = r.choice([5, 10, 15, 20, 30, 50]), r.choice([0.8, 0.9, 0.95]), r.choice([0.05, 0.1, 0.02])
    a, b = 10 * ill * se, (10000 - 10 * ill) * fp
    return Case(f"Of 10000 people, {10 * ill} have an illness. A test finds {n4(se * 100)} percent of them. It is also positive for {n4(fp * 100)} percent of the healthy people.", "How probable is it that a person with a positive test is ill?",
                [f"{10 * ill} \\times {se} = {n4(a)}", f"(10000 - {10 * ill}) \\times {fp} = {n4(b)}", f"{n4(a)} / ({n4(a)} + {n4(b)}) = {n4(a / (a + b))}"], [(a / (a + b), [a, b]), (a, [10 * ill, se]), (b, [10000, 10 * ill, fp])])


@deep("enough_tries_find_something", PS, UG, "Enough tests always find something", points=[
    "Each test alone has a small chance of a false alarm, and with many tests one false alarm somewhere becomes likely",
    "It is computed through the opposite: no false alarm in any of them, a product, taken from 1",
    "Reporting only the test that worked hides how many were made, and so hides this chance",
    "A stricter limit for each test repairs it at the price of missing real effects; a new sample for the one finding is the better proof"],
    whys=["Why do we compute the chance that nothing happens?", "The result was significant. Why should I not believe it?"],
    breaks="the finding is tested again on new people", myth="A result below 5 percent is wrong only 5 times in 100, however many things were tested.")
def _(r):
    k, a = r.randint(4, 60), r.choice([0.05, 0.01])
    p = (1 - a) ** k
    return Case(f"A study tests {k} foods for an effect on sleep. In truth none has any. Each test, independently, gives a false alarm with probability {a}.", "How probable is at least one false alarm?",
                [f"1 - {a} = {1 - a}", f"{1 - a}^{{{k}}} = {n4(p)}", f"1 - {n4(p)} = {n4(1 - p)}"], [(1 - p, [p]), (p, [1 - a, k])])


# ── machine learning ────────────────────────────────────────────────────────

@deep("a_good_question_for_a_tree", ML, UG, "How a tree chooses its question", points=[
    "The impurity is the chance that two draws from the group, with replacement, are of different classes: 0 for a pure group, largest for an even mix",
    "The groups after the question are weighted by their size, or a tiny pure group would look like a great success",
    "The tree tries many questions and takes the one with the largest drop, looking only one step ahead",
    "The drop is never negative, so a tree without a limit goes on until it has learned the noise"],
    whys=["Why do we weight the two groups by their size?", "Why do we not simply count the mistakes?"],
    breaks="the question is the customer number", myth="The tree always finds the best possible sequence of questions.")
def _(r):
    n1, n2 = r.randint(3, 9), r.randint(3, 9)
    a, b = r.randint(1, n1 - 1), r.randint(0, n2 - 1)
    g = lambda k, n: 1 - (k / n) ** 2 - (1 - k / n) ** 2  # noqa: E731
    g1, g2, n = g(a, n1), g(b, n2), n1 + n2
    t = (n1 * g1 + n2 * g2) / n
    if a / n1 == b / n2:
        return None
    return Case(f"A question splits {n} customers into two groups. In the first are {n1} customers, of whom {a} buy. In the second are {n2} customers, of whom {b} buy. The impurity of a group is 1 minus the squared share of the buyers minus the squared share of the others.",
                "What is the impurity of the first group?", [f"1 - ({a} / {n1})^2 - ({n1 - a} / {n1})^2 = {n4(g1)}", f"1 - ({b} / {n2})^2 - ({n2 - b} / {n2})^2 = {n4(g2)}", f"({n1} \\times {n4(g1)} + {n2} \\times {n4(g2)}) / {n} = {n4(t)}"], [(g1, [a, n1, n1 - a]), (t, [n1, g1, n2, g2, n])])


@deep("many_trees", ML, MS, "Why many different trees are better", points=[
    "The mean of many noisy predictions varies less than one of them, but only the part in which the trees differ cancels",
    "The part they share stays however many trees there are, so the trees must be made different",
    "That is why each tree sees another sample of the data and may choose from only some of the features at each question",
    "Averaging does not repair an error that all trees make in the same direction"],
    whys=["Why do we make each single tree worse on purpose?", "Why does it stop getting better after some hundred trees?"],
    breaks="all trees see the same data and the same features", myth="With enough trees the error goes to zero.")
def _(r):
    v, c, n = r.randint(4, 40), r.choice([0.1, 0.2, 0.3, 0.5]), r.choice([10, 25, 50, 100])
    t = c * v + (1 - c) * v / n
    return Case(f"The prediction of a single tree has a variance of {v}, and any two trees have a correlation of {c}. The variance of the mean of n trees is correlation times variance, plus (1 - correlation) times variance divided by n. There are {n} trees.",
                "What is the variance of the mean of the trees?", [f"{c} \\times {v} = {n4(c * v)}", f"{n4(1 - c)} \\times {v} / {n} = {n4((1 - c) * v / n)}", f"{n4(c * v)} + {n4((1 - c) * v / n)} = {n4(t)}"], [(t, [c * v, (1 - c) * v / n]), (c * v, [c, v])])


@deep("a_price_for_large_weights", ML, UG, "A price for large weights", points=[
    "The penalty pulls the weight toward 0 while the data pull it toward the best fit; the result lies where both pulls are equal",
    "The formula follows from setting the derivative of error plus penalty to 0, and the penalty appears only in the denominator",
    "With much data the sum in the denominator dominates, so the penalty matters mostly when there is little data",
    "The fit to the known data gets worse on purpose, to gain on new data; the strength is chosen on data that was held back, and features need comparable units"],
    whys=["Why would I want a line that fits my data less well?", "Why does the penalty matter less when I have more data?"],
    breaks="one feature is given in millimetres and another in kilometres", myth="The penalty removes the features that are not needed by setting their weights exactly to 0.")
def _(r):
    sxx, m, lam = r.randint(2, 20), r.randint(2, 9), r.randint(1, 20)
    sxy = sxx * m
    return Case(f"A line through the origin is fitted. The sum of x times y is {sxy}, the sum of x squared is {sxx}. The error gets an extra price of {lam} times the squared slope, and the best slope is then the first sum divided by the second sum plus {lam}.",
                "What is the best slope with the extra price?", [f"{sxy} / {sxx} = {m}", f"{sxy} / ({sxx} + {lam}) = {n4(sxy / (sxx + lam))}"], [(sxy / (sxx + lam), [sxy, sxx, lam]), (m, [sxy, sxx])])


# ── many processors ─────────────────────────────────────────────────────────

@deep("the_part_that_waits", SYS, UG, "Why more processors stop helping", points=[
    "Only the parallel part shrinks, the serial part stays as it is",
    "However many processors there are, the time never falls below the serial part, which gives a ceiling for the speed-up",
    "Each doubling saves less time than the one before and multiplies the speed by a smaller factor, shown with a few numbers",
    "If the problem is made larger along with the machine, the serial share falls and the picture is much better"],
    whys=["I have twice the processors. Why is it not twice as fast?", "Where does the ceiling come from?"],
    breaks="the problem is made ten times larger along with the machine", myth="If 95 percent of the work can be shared, 100 processors make it about 95 times as fast.")
def _(r):
    s, p, n = r.randint(2, 20), r.randint(4, 30) * 10, r.choice([4, 8, 10, 16, 20])
    t = s + p / n
    return Case(f"A program needs {s} seconds for a part that only one processor can do, and {p} seconds for a part that can be shared evenly. It runs on {n} processors.", "How many times as fast is it as on one processor?",
                [f"{s} + {p} / {n} = {n4(t)}", f"{s + p} / {n4(t)} = {n4((s + p) / t)}", f"{s + p} / {s} = {n4((s + p) / s)}"], [((s + p) / t, [s + p, t]), (t, [s, p, n])])


@deep("memory_or_arithmetic", SYS, MS, "Memory or arithmetic: which one is the limit?", points=[
    "Work needs both data and arithmetic at the same time, so the slower of the two sets the speed",
    "Memory speed times operations per byte says how much arithmetic the memory can feed",
    "Below the crossing point a faster arithmetic unit gains nothing; more operations per loaded byte do, for example by reusing data that is already near",
    "It is a ceiling, not a prediction: bad access patterns stay below it"],
    whys=["Why does the chip not reach the speed in its data sheet?", "Why does it help to do more operations on each number I have loaded?"],
    breaks="the data are reused twenty times before they leave the cache", myth="A chip with twice the peak speed runs every program twice as fast.")
def _(r):
    pk, bw, i = r.randint(5, 20) * 100, r.randint(5, 40) * 10, r.choice([0.25, 0.5, 1, 2, 8])
    v = min(pk, bw * i)
    return Case(f"A chip can do {pk} billion operations per second, and its memory delivers {bw} billion bytes per second. A program does {n4(i)} operations for every byte it loads.", "How many billion operations per second does the program reach at most?",
                [f"{bw} \\times {n4(i)} = {n4(bw * i)}", f"{pk} / {bw} = {n4(pk / bw)}"], [(v, [bw, i] if v == bw * i else [pk]), (pk / bw, [pk, bw])]) if v != pk else None


@deep("spare_threads", SYS, PRO, "Threads that have nothing to do", points=[
    "Threads are started in whole blocks, so the number of blocks is rounded up and some threads have no element",
    "The number of an element comes from block number times block size plus the place in the block",
    "Each thread must check that its number is inside the array, or it writes into memory that belongs to something else",
    "The check must guard only the work: if some threads of a block skip a point where all have to wait for each other, the result is undefined and the block can hang"],
    whys=["Why do we start more threads than there are elements?", "What happens if I leave out the check?"],
    breaks="the threads with nothing to do return before a point where the whole block waits", myth="The graphics chip starts exactly one thread for each element of the array.")
def _(r):
    b, k = r.choice([32, 64, 128, 256]), r.randint(2, 12)
    s = r.randint(1, b - 1)
    n = k * b - s
    i, j = r.randint(1, k - 1), r.randint(1, b - s - 1) if b - s > 2 else 1
    return Case(f"An array of {n} elements is processed on a graphics chip, one thread for each element. Threads come in blocks of {b}. Blocks and places in a block are counted from 0.", "How many threads have no element?",
                [f"{k} \\times {b} = {k * b}", f"{k * b} - {n} = {s}", f"{i} \\times {b} + {j} = {i * b + j}"], [(s, [k * b, n]), (k * b, [k, b])])


# ── algorithms ──────────────────────────────────────────────────────────────

@deep("half_every_time", DS, "class_12", "Halving a sorted list", points=[
    "One comparison with the middle rules out a whole half, and this is allowed only because the list is sorted",
    "What stays true all the time: if the value is in the list, it lies between the two marks",
    "The number of steps is how often the length can be halved until one element is left",
    "The marks must move past the middle, or the loop never ends when two elements are left; a list in changing order must be sorted first, which costs more than one simple search"],
    whys=["How can we throw away half of the list without looking at it?", "How do I know that the loop ends?"],
    breaks="two neighbouring elements of the list are swapped", myth="Twice as long a list takes twice as long to search.")
def _(r):
    k = r.randint(4, 24)
    return Case(f"A sorted list has {2 ** k} names. Each comparison with the middle name halves the part that is left, until one name is left.", "How many halvings are needed?",
                [f"2^{{{k}}} = {2 ** k}", f"{2 ** k} / 2^{{{k}}} = 1", f"2 \\times {2 ** k} = 2^{{{k + 1}}}"], [(k, [2, 2 ** k])])


@deep("doubling_the_array", DS, UG, "Why a growing list doubles its space", points=[
    "A full array cannot grow where it stands, so all elements are copied into a larger one",
    "With doubling, the copies are 1, 2, 4 and so on, which together stay below twice the number of elements added",
    "So one append costs a constant amount on average, although a single one can be slow",
    "With a fixed amount of extra space the copies grow in proportion to the square of the number; the price of doubling is up to half of the space unused"],
    whys=["Copying everything sounds expensive. Why is it cheap on average?", "Why do we double instead of adding ten places each time?"],
    breaks="the space grows by ten places each time", myth="Every append takes the same time.")
def _(r):
    k = r.randint(3, 6)
    n = r.randint(2 ** (k - 1) + 1, 2 ** k)
    parts = [2 ** i for i in range(k)]
    c = 2 ** k - 1
    return Case(f"A list starts with space for 1 element. Whenever it is full and another element comes, it moves to an array with twice the space and copies all elements. {n} elements are added.", "How many elements are copied in all?",
                [" + ".join(map(str, parts)) + f" = {c}", f"({n} + {c}) / {n} = {n4((n + c) / n)}"], [(c, parts[1:]), ((n + c) / n, [n, c])])


@deep("the_same_question_again", DS, UG, "Solving the same small problem again and again", points=[
    "The call for n makes the calls for n - 1 and n - 2, and these two make many of the same calls again; the tree shows it",
    "The number of calls follows the same rule as the numbers themselves plus one, so it grows exponentially",
    "There are only n + 1 different questions, so keeping each answer makes the work proportional to n",
    "It works only because a call always gives the same answer and the questions repeat; the space for the answers can even be cut to the last two"],
    whys=["Where do all these calls come from?", "Why does writing down the answers help so much here, but not in every recursion?"],
    breaks="the function also depends on the time of day", myth="Recursion is slow, so the loop is faster for that reason.")
def _(r):
    n = r.randint(4, 25)
    c = [1, 1]
    for _i in range(2, n + 1):
        c.append(1 + c[-1] + c[-2])
    return Case(f"A function computes the Fibonacci number for {n} by calling itself for {n - 1} and {n - 2}, down to 1 and 0, and stores nothing. For {n - 1} it needs {c[n - 1]} calls in all, and for {n - 2} it needs {c[n - 2]}, each including the first one.",
                f"How many calls are made for {n}, including the first?", [f"1 + {c[n - 1]} + {c[n - 2]} = {c[n]}", f"{n} + 1 = {n + 1}"], [(c[n], [c[n - 1], c[n - 2]]), (n + 1, [n])])


# ── elsewhere ───────────────────────────────────────────────────────────────

@deep("braking_distance", "physics", "class_11", "Why double speed needs four times the road", points=[
    "The brakes take away motion energy, and that grows with the square of the speed",
    "With an even force the energy taken is force times distance, so the distance grows with the square as well",
    "Seen in time: twice the speed takes twice as long to lose, and the mean speed meanwhile is also doubled",
    "The mass cancels as long as the grip grows with the weight; the way during the reaction time grows only in proportion and comes on top"],
    whys=["Why is it four times and not two times?", "Why does a heavier car not need a longer way in this calculation?"],
    breaks="the road is covered with ice", myth="Going 10 km per hour faster always adds the same few metres.")
def _(r):
    v, a = r.randint(4, 30), r.choice([4, 5, 8])
    return Case(f"A car drives at {v} m/s and brakes evenly, losing {a} m/s in every second. The braking distance is the squared speed divided by twice that number.", "How long is the braking distance, in metres?",
                [f"{v}^2 / (2 \\times {a}) = {v * v / 2 / a:g}", f"(2 \\times {v})^2 / (2 \\times {a}) = {4 * v * v / 2 / a:g}", f"{v} / {a} = {n4(v / a)}"], [(v * v / 2 / a, [v, a]), (4 * v * v / 2 / a, [2, v, a])])


@deep("interest_on_interest", "economics_finance", "class_11", "Interest on interest", points=[
    "Each year the interest is a share of what is there now, so every year multiplies by the same factor",
    "The gain over simple interest is the interest on earlier interest, small at first and dominant after a long time",
    "Growth by a factor doubles in equal spans of time, whatever the amount is",
    "The same factor works against a borrower, and prices that rise reduce what the sum can buy"],
    whys=["Why do we multiply every year and not add the same amount?", "Why does it look like nothing for years and then grows so fast?"],
    breaks="prices rise by the same percentage each year", myth="At 7 percent, ten years bring 70 percent.")
def _(r):
    p, q, n = r.randint(1, 9) * 1000, r.randint(2, 9), r.randint(3, 20)
    v = p * (1 + q / 100) ** n
    return Case(f"{p} euros are left in an account for {n} years. Every year {q} percent of what is there is added.", "How many euros are there in the end?",
                [f"{p} \\times {1 + q / 100}^{{{n}}} = {v:.2f}", f"{p} + {n} \\times {p} \\times {q / 100} = {n4(p + n * p * q / 100)}"], [(round(v, 2), [p, 1 + q / 100, n]), (p + n * p * q / 100, [p, n, q / 100])])


@deep("one_tax_step_higher", "economics_finance", "class_12", "What happens above the next tax step", points=[
    "A higher rate applies only to the part above the step, not to the whole income",
    "So more income before tax always leaves more after tax in this system",
    "Above the step, the rate on the next euro and the share of the whole income are two different numbers, and the first is the higher one",
    "It is different where a benefit ends completely at a certain income; there earning more can leave less"],
    whys=["Why does my whole income not get the higher rate?", "Why is the share I pay lower than the rate of my step?"],
    breaks="a housing benefit ends completely at the same income", myth="Whoever just passes the step has less money left than before.")
def _(r):
    s, a, b, x = r.randint(10, 30) * 1000, r.choice([10, 15, 20]), r.choice([25, 30, 40]), r.randint(2, 20) * 1000
    t = s * a / 100 + x * b / 100
    return Case(f"On the first {s} euros of income the tax is {a} percent, and on everything above it {b} percent. A person earns {s + x} euros.", "How many euros of tax does the person pay?",
                [f"{s} \\times {a / 100} = {n4(s * a / 100)}", f"({s + x} - {s}) \\times {b / 100} = {n4(x * b / 100)}", f"{n4(s * a / 100)} + {n4(x * b / 100)} = {n4(t)}", f"{n4(t)} / {s + x} = {n4(t / (s + x))}"], [(t, [s * a / 100, x * b / 100]), (t / (s + x), [t, s + x])])


# ── topics whose picture is a rule of its own ───────────────────────────────

on_picture("rag_answer", points=["Why the question must go through the same embedder as the passages: only then can the vectors be compared", "Why the question also goes into the prompt as text: the vector only finds passages, the model needs the words",
           "What the model is told to do when the passages do not contain the answer", "Why more passages are not simply better: cost, time and distraction"],
           whys=["Why does the question go two ways?", "Why do we not just put the whole handbook into the prompt?"], breaks="the answer is not in the handbook at all", myth="The language model searches the handbook itself.")
on_picture("rag_indexing", points=["Why the text is kept beside the vectors: a vector cannot be turned back reliably into the exact text", "Why a document is cut into chunks: one vector for many pages blurs everything it is about", "What has to be done again when a document changes, and when the embedder changes", "Where the size of the index comes from, factor by factor"],
           whys=["Why do we store the text as well when we have the vectors?", "Why not one vector for a whole document?"], breaks="the embedder is replaced by a newer one", myth="The vector index contains the documents.")
on_picture("agent_loop", points=["The model itself does nothing outside: it writes a request, and the program around it runs the tool", "Why the result goes into the history: the model remembers nothing between calls", "How the loop ends, and why it also needs a limit on the number of steps", "Why the history grows and what that costs with every call"],
           whys=["Why does the model have to read everything again at each step?", "Who really runs the calculator?"], breaks="a tool returns an error every time", myth="The model remembers what it did in the step before.")
on_picture("decoder_block", points=["Attention moves information between positions, and the feed-forward layer works on each position by itself", "Why the skip connections add the input: the layer only has to learn a change, and the gradient has a direct way back", "What the normalisation keeps stable, and what its place in the layer changes", "Why several smaller heads: each can look for something else at the same total cost"],
           whys=["Why do we need the feed-forward layer when attention already looks at everything?", "Why is the input added again?"], breaks="the skip connections are removed from all layers", myth="The feed-forward layer lets the words exchange information.")
on_picture("lora_layer", points=["Why two thin matrices are enough: the change needed for a new task is assumed to have a low rank", "Where the saving comes from, with the numbers", "Why one of the two matrices starts at 0: at the start the model behaves exactly as before", "Why the frozen weights still take part: they compute the output, and the gradient passes through"],
           whys=["Why does the product of two small matrices have the size of the large one?", "If the large matrix is frozen, how can the model change?"], breaks="the new task needs a completely different behaviour in every direction", myth="The small matrices replace the large one.")
on_picture("expert_router", points=["Why all experts must stay in memory although only a few are used for a token", "Why it is still faster: the arithmetic counts only the experts that are used", "How the router learns, and why it has to be kept from sending everything to the same expert", "Different tokens of the same text go to different experts"],
           whys=["If only a few experts work, why do I need memory for all?", "What keeps one expert from getting everything?"], breaks="the router sends almost every token to the same expert", myth="Each expert knows one subject, such as chemistry or law.")
on_picture("training_step", points=["What each arrow carries: predictions, one number for the loss, one gradient for every weight, new weights", "Why the gradients of several small batches can be collected before one update, and what has to be divided", "The loss alone does not say how to change a weight; the gradient does", "Why the weights change by only a small step against the gradient"],
           whys=["Why do we need the gradient when we already have the loss?", "Why does it make no difference whether the chips or the rounds add up the examples?"], breaks="the gradients are not set back to zero after the update", myth="The optimizer looks for the best weights and puts them into the model.")
on_picture("prompt_then_tokens", points=["Why the prompt is read in one go and the reply only token by token: each new token depends on the one before", "What the first token has to wait for, and what each later one", "Why the two phases press on different things: arithmetic for the prompt, memory speed for the reply", "What is kept between the steps so that nothing is read twice"],
           whys=["Why can the model read many tokens at once but write only one at a time?", "Why do I wait longest for the first word?"], breaks="the prompt becomes ten times longer", myth="The time for an answer depends only on how long the answer is.")
on_picture("web_service", points=["Why a cache in front of the database takes load away, and what a miss costs", "What the two copies are good for, and why a copy or the cache can be slightly behind", "What happens to users when one of the parts fails", "Which part becomes the limit first when traffic grows, and why"],
           whys=["Why does the shop need copies of the database when it has a cache?", "How can somebody see old data right after saving?"], breaks="the main database fails in the middle of the day", myth="Adding more web servers always makes the service faster.")
on_picture("work_queue", points=["The queue separates the moment work arrives from the moment it is done, so a burst does not overload the workers", "When the queue grows and when it empties: arrival rate against the rate of all workers together", "Why a job can be handed out twice, and why doing it twice must do no harm", "What happens to a job that fails every time"],
           whys=["Why do we not call the workers directly?", "What happens to a job when its worker dies in the middle?"], breaks="jobs arrive faster than all workers together can finish them, all day long", myth="A queue makes the work faster.")
on_picture("layers_in_line", points=["Why the parts of the batch overlap in time: a chip starts on the next part while the following chip works on the last one", "Where the waiting at the start and the end comes from: each chip waits as many steps as there are other chips, however many parts there are", "Why more and smaller parts use the chips better, and what limits this", "Why each chip needs only its own layers in memory"],
           whys=["Why are the chips idle at the beginning and at the end?", "Why do we cut the batch into parts at all?"], breaks="one of the chips takes twice as long as the others", myth="Four chips in a line make one batch four times as fast.")
on_picture("waiting_together", points=["The time is waiting, not computing, and one thread can wait for many answers at once", "The total is set by the answer that comes last, not by the sum", "What the thread does between sending and receiving, and why a long calculation there blocks everything", "It would not help if the thread had to compute all the time"],
           whys=["How can one thread do three things at the same time?", "Why does the total not grow with the number of requests?"], breaks="each request needs a long calculation instead of a wait", myth="Doing things at the same time always needs several threads.")
on_picture("shortest_way", points=["Why the nearest open place is final: any other way to it would first pass a place that is at least as far", "Known distances are only the best so far and are improved when a shorter way appears", "How the way itself is found and not only its length: each place remembers where it was reached from", "Why negative distances break the argument"],
           whys=["How can we be sure that a finished place never gets a shorter way?", "Why is it not enough to always take the shortest next road?"], breaks="one of the roads has a negative length", myth="The shortest way takes the shortest road at every crossing.")
on_picture("wide_search", points=["Why a queue gives the order by distance: everything at distance one enters before anything at distance two", "Why a place is marked when it enters the queue and not when it leaves", "So the first time a place is reached is also along a shortest way, counted in edges", "Why this fails when edges have different lengths"],
           whys=["Why does the first way that is found have the fewest edges?", "Why do we mark a place already when it goes into the queue?"], breaks="the edges have different lengths", myth="It finds the shortest way in any network.")
on_picture("deep_search", points=["Going deep means that the last place found is continued first, which is a stack, open or hidden in the recursion", "Going back happens only when a place has no unvisited neighbour", "Marking visited places keeps it from running in circles, and makes each edge count only a fixed number of times", "The way that is found need not be the shortest"],
           whys=["How does the search know where to go back to?", "What would happen without the marks?"], breaks="the network is one line of a million places and the search is recursive", myth="The first way it finds to a place is the shortest one.")
on_picture("edit_distance", points=["What a cell stands for: the cost for the beginnings of the two words up to there", "Why three neighbours are enough: the last letters are deleted, inserted, or paired with each other, and a pair costs nothing if the letters are equal", "Why the first row and column are 0, 1, 2 and so on", "How the steps themselves can be read by walking back through the table"],
           whys=["Why do we look at just these three cells?", "Why is the first row not zero?"], breaks="swapping two neighbouring letters should count as one step", myth="The distance is the number of places in which the two words differ.")
on_picture("rucksack", points=["What a cell stands for: the best value with the first few things and this much space", "Each thing is either left out or taken, and the cell is the better of the two", "Why we look at the row above: it guarantees that a thing is taken only once", "Why taking the thing with the best value per kilogram first can go wrong"],
           whys=["Why do we solve so many smaller rucksacks first?", "Why do we look into the row above and not into the same row?"], breaks="any number of each thing may be taken", myth="Always taking the thing with the best value for its weight gives the best rucksack.")
on_picture("attention_weights", points=["What a row says: how much this token takes from each token it may look at, itself included, adding up to 1", "Why later words are blocked: they are not known when the text is written", "Why the blocked places are set before the softmax and not after: otherwise the row would no longer add up to 1", "Why the scores are divided by the root of the size: large scores make the softmax almost a hard choice with tiny gradients"],
           whys=["Why do the weights of a row add up to 1?", "Why do we block words before the softmax and not simply set the weights to zero afterwards?"], breaks="the blocking is forgotten during training", myth="A large weight proves that the word was the reason for the answer.")
on_picture("convolution", points=["The same few weights are used at every place, so a pattern is found wherever it is", "What a large result means: the piece is bright where the filter is large; it grows with brightness as well as with likeness", "Where the size of the result comes from, and what is lost at the edge", "Why far fewer weights are needed than when everything is connected with everything"],
           whys=["Why is the result smaller than the image?", "Why do we use the same numbers at every place?"], breaks="the pattern lies half outside the image", myth="Each place in the image has its own weights.")
on_picture("training_memory", points=["Why training needs much more than the weights: gradients, the optimizer's two running means and the stored activations", "Which parts grow with the batch and which do not", "Why the activations have to be kept until the backward pass, and that they can be computed again instead", "Where the optimizer's share comes from, with the numbers"],
           whys=["Why do we have to keep the activations?", "Why does the optimizer need more memory than the model?"], breaks="the batch is doubled", myth="If the model runs on a chip, it can also be trained there.")
on_picture("cache_for_users", points=["Every factor of the size: two tensors, layers, width of keys and values, tokens, bytes", "Why it grows with each token and with each user, while the weights are shared", "So memory, not arithmetic, often limits how many can be served at once", "What makes it smaller: fewer key and value heads, fewer bits, shared beginnings"],
           whys=["Why can the users not share one cache?", "Where does the factor of two come from?"], breaks="all users start with the same long instructions", myth="The memory for a conversation depends on the size of the model only.")
on_picture("row_reduction", points=["Why adding a multiple of one row to another does not change the solutions: it can be undone", "Why exactly this multiple: it makes the entry under the pivot zero", "What to do when the pivot is 0", "What a row of zeros says about the system"],
           whys=["Why are we allowed to change the equations?", "Where does the factor come from?"], breaks="the first entry on the diagonal is zero", myth="The new system is a different one with a similar solution.")
on_picture("values_and_slopes", points=["Going forward, each part computes its value; going back, each part multiplies by its own slope", "Why we go back from the end: one pass gives the slope for all inputs, and shared parts are computed once", "Which stored values each slope needs", "A small change of one input, computed forward, confirms the number"],
           whys=["Why do we go backwards and not forwards?", "Why do we need the values from the forward pass?"], breaks="one of the values is used in two places", myth="Going back computes the values again in the opposite order.")
on_picture("small_whole_numbers", points=["What is stored: a small whole number for each weight and one step size for the group", "Why the error is at most half a step, and what happens at the ends of the range", "What decides the step size: the weight furthest from zero in the group, and the number of bits", "Why the arithmetic still gives nearly the same result: many small errors of both signs partly cancel"],
           whys=["Where does the step size come from?", "Why does the model still work when every weight is slightly wrong?"], breaks="one weight is much larger than all the others", myth="Rounding makes every weight wrong by the same amount.")


def deep_case(ref: dict) -> tuple[Case, Scene | None]:
    """The case of a topic. The same name and seed always give the same case."""
    from qwen_rl.generator.pictures.core import scene_from

    d = DEEP[ref["rule"]]
    if d.make is None:
        s = scene_from(ref)
        return Case(s.facts, "", s.lines, s.works), s
    c = d.make(random.Random(f"deep:{ref['rule']}:{ref['seed']}"))
    if c is None:
        raise ValueError(f"{ref} gives no case")
    return c, None
