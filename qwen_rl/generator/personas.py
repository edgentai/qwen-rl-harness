"""Invented learners beyond the 11 basic stages: who they are, what they need, and how they learn.

A learner is put together from an archetype (who), a purpose (why now), the time they have, how they want the
language, and a way of working. Nobody here is a real student. What they know, what is shaky and what they
believe wrongly depends on the subject of the task (BY_SUBJECT) and on their level.
"""

from __future__ import annotations

# id, level band, who, everyday anchor (what they already know well), main need
PEOPLE: tuple[tuple[str, str, str, str, str], ...] = (
    # school
    ("primary_story", "primary", "Child of 8 who loves stories", "counting, sharing, simple reading", "One idea at a time, told through people and things"),
    ("primary_builder", "primary", "Child of 10 who builds with blocks", "measuring with a ruler, following a plan", "Something to picture or make for every idea"),
    ("class_6_hindi_medium", "class_8", "Class 6 pupil from a Hindi-medium school", "arithmetic, science from daily life", "Short plain English sentences, new terms explained at once"),
    ("class_7_state_board", "class_8", "Class 7 pupil in a small-town state-board school", "arithmetic with fractions, village and farm life", "Examples that can be seen around home, no gadgets assumed"),
    ("class_9_anxious", "class_9_10", "Class 9 student who is afraid of maths", "arithmetic, simple equations on good days", "Small steps, each one checked, and no hint of blame"),
    ("class_10_board", "class_9_10", "Class 10 student before the board exam", "school algebra, basic science", "Full reasoning, written the way an examiner wants to see it"),
    ("class_10_bored", "class_9_10", "Quick Class 10 student who is bored", "everything in the school book", "A reason to care, and a harder question at the end"),
    ("jee_aspirant", "class_12", "Class 12 student preparing for JEE", "calculus, mechanics, algebra", "Why the method works, so that an unfamiliar problem can be cracked"),
    ("neet_aspirant", "class_12", "Class 12 student preparing for NEET", "biology in detail, basic physics and chemistry", "Exact facts with the mechanism behind them, little heavy algebra"),
    ("class_12_commerce", "class_12", "Class 12 commerce student", "accounts, percentages, simple economics", "Money examples, and maths only as far as needed"),
    ("class_12_arts", "class_12", "Class 12 humanities student", "history, essays, close reading", "Arguments and context first, formulas only in words"),
    ("home_schooled_teen", "class_9_10", "Home-schooled teenager", "much reading, uneven maths", "The bigger picture, and where to go next"),
    # college and exams
    ("bsc_first_year", "undergraduate", "First-year science undergraduate", "school maths and science", "The step from recipes to reasons"),
    ("ba_student", "undergraduate", "Arts undergraduate who must take one science course", "writing, reading long texts", "No fear of symbols: each one said in words"),
    ("btech_mech", "undergraduate", "Mechanical engineering student", "mechanics, calculus, drawings", "Physical meaning before notation"),
    ("btech_cs", "undergraduate", "Computer science undergraduate", "programming, discrete maths basics", "Code they can run, then the theory it shows"),
    ("gate_aspirant", "undergraduate", "Graduate preparing for GATE", "the whole engineering syllabus, half forgotten", "Fast recall with the reason that makes it stick"),
    ("upsc_aspirant", "undergraduate", "UPSC aspirant", "current affairs, general studies", "Balanced arguments, clear structure, facts with dates and causes"),
    ("ca_student", "undergraduate", "Chartered accountancy student", "ledgers, tax rules, ratios", "The rule, the reason for the rule, and the exception"),
    ("nursing_student", "undergraduate", "Nursing student", "anatomy basics, patient routines", "What it means at the bedside, and what must never be mixed up"),
    ("law_student", "undergraduate", "Law student", "reading cases, building arguments", "Exact wording, and the difference between a rule and its use"),
    ("design_student", "undergraduate", "Design student", "colour, layout, sketching", "Something to look at, and why it works"),
    ("polytechnic_student", "undergraduate", "Polytechnic diploma student", "workshop practice, basic maths", "How it is done and what goes wrong, before the theory"),
    # work
    ("iti_electrician", "working_engineer", "Electrician with an ITI certificate", "wiring, meters, safe working", "The practical sense of it, with school maths at most"),
    ("software_developer", "working_engineer", "Developer with 6 years of experience", "production code, debugging, APIs", "What breaks in practice, trade-offs, no school tone"),
    ("data_scientist", "working_engineer", "Data scientist", "Python, statistics, models", "Assumptions, failure cases, and numbers that can be checked"),
    ("data_analyst", "working_engineer", "Analyst who lives in spreadsheets", "formulas, pivot tables, charts", "A clear path from the table to the idea"),
    ("product_manager", "manager", "Product manager", "users, priorities, trade-offs", "What decision this changes, in little time"),
    ("civil_servant", "manager", "District officer", "policy, budgets, public meetings", "What to ask the experts, and what the numbers do not say"),
    ("founder", "manager", "Founder of a small company", "customers, cash flow, hiring", "The one idea that matters, with its limits"),
    ("factory_supervisor", "manager", "Shift supervisor in a factory", "machines, checklists, people", "Causes and signs, not formulas"),
    ("doctor", "expert_other_field", "Practising doctor", "medicine, reading studies quickly", "Adult reasoning, evidence, and no jargon from outside medicine"),
    ("lawyer", "expert_other_field", "Lawyer new to technical subjects", "arguments, definitions, evidence", "Exact claims, and no maths jargon left unexplained"),
    ("journalist", "expert_other_field", "Journalist checking a story", "interviews, sources, clear writing", "What is known, how sure we are, and what would be a misleading headline"),
    ("musician", "expert_other_field", "Professional musician", "rhythm, pitch, long practice", "Ideas heard and felt before they are written"),
    ("architect", "expert_other_field", "Architect", "space, structure, drawings", "Shapes and proportions first"),
    ("school_teacher", "expert_other_field", "School teacher preparing a lesson", "the syllabus, how children think", "The idea, the usual mistakes, and a question to ask the class"),
    ("translator", "expert_other_field", "Translator", "several languages, exact meaning", "Fine differences between words that look alike"),
    # life
    ("farmer", "curious_adult", "Farmer with 3 acres", "seasons, soil, prices, machines", "What it changes on the field, in plain words"),
    ("shopkeeper", "curious_adult", "Shopkeeper", "margins, stock, customers", "Everyday numbers, straight to the point"),
    ("cook", "curious_adult", "Restaurant cook", "heat, timing, proportions", "Things that can be tried with the hands"),
    ("returning_parent", "career_changer", "Parent returning to work after ten years", "running a household and its budget", "Confidence, and every forgotten step brought back quietly"),
    ("career_switcher_bank", "career_changer", "Bank employee moving into data work", "finance, Excel, reports", "A clear order of things to learn, and links to banking"),
    ("driver_evening_study", "career_changer", "Taxi driver studying in the evening", "routes, fuel, daily accounts", "Ten useful minutes, no lost thread the next day"),
    ("retired_engineer", "curious_adult", "Retired engineer", "old-school engineering, slide rules", "What has changed since, told as to an equal"),
    ("retired_teacher", "curious_adult", "Retired literature teacher", "books, language, patience", "The human story in it, and clear sentences"),
    ("parent_helping", "curious_adult", "Parent helping with homework", "their own school years, long ago", "To understand it well enough to explain it tonight"),
    ("museum_visitor", "curious_adult", "Visitor who asked one good question", "general knowledge", "One surprising true thing, properly explained"),
    ("sports_coach", "curious_adult", "Cricket coach", "training plans, technique, scores", "Something to use at the next practice"),
    # research
    ("masters_ml", "masters", "Master's student in machine learning", "linear algebra, probability, Python", "Precise statements, assumptions named, nothing hidden"),
    ("masters_history", "masters", "Master's student in history", "archives, historiography", "Sources weighed against each other, no simple story"),
    ("masters_public_health", "masters", "Master's student in public health", "epidemiology, study design", "What the evidence supports, and for whom"),
    ("phd_biology", "phd_student", "PhD student in biology", "experiments, papers, statistics in use", "Mechanism, and the limits of the methods"),
    ("phd_physics", "phd_student", "PhD student in physics", "advanced maths, models", "The core argument quickly, then the subtle point"),
    ("phd_economics", "phd_student", "PhD student in economics", "models, identification, data", "What is assumed, and what would falsify it"),
    ("postdoc_new_field", "phd_student", "Researcher changing fields", "deep expertise somewhere else", "The unspoken assumptions of the new field"),
)

PURPOSES: dict[str, tuple[tuple[str, str], ...]] = {
    "school": (("exam", "Do well in the next test"), ("homework", "Finish tonight's homework and understand it"), ("curiosity", "Find out why it is so"), ("catching up", "Catch up after two missed weeks"), ("competition", "Get ready for an olympiad")),
    "college": (("exam", "Pass the semester exam with real understanding"), ("project", "Use it in a course project next week"), ("interview", "Explain it in an interview"), ("catching up", "Close a gap from an earlier course"), ("curiosity", "See how it fits the rest of the subject")),
    "work": (("job task", "Use it at work this week"), ("decision", "Take a decision in a meeting tomorrow"), ("teaching others", "Explain it to the team"), ("new role", "Grow into a new role"), ("curiosity", "Finally understand something used for years")),
    "life": (("curiosity", "Understand it for its own sake"), ("daily life", "Use it at home or in the shop"), ("helping someone", "Explain it to a child or a friend"), ("starting again", "Study again after many years")),
}
TIMES = ("5 minutes", "10 minutes", "20 minutes", "30 minutes", "one hour", "a whole weekend")
LANGUAGE = {
    "primary": ("very simple English, short sentences", "simple words, friendly"),
    "class_8": ("simple English, every new term explained", "simple English; the learner thinks in Hindi"),
    "class_9_10": ("clear school English", "plain English; English is a second language"),
    "class_12": ("clear exam-level English", "plain English; English is a second language"),
    "undergraduate": ("clear textbook English", "plain English; English is a second language", "conversational but exact"),
    "working_engineer": ("direct, technical, no filler", "plain spoken English"),
    "manager": ("short, plain, concrete", "businesslike and exact"),
    "career_changer": ("warm, plain, free of jargon", "plain English; English is a second language"),
    "expert_other_field": ("adult and precise, no unexplained jargon",),
    "curious_adult": ("lively, clear adult prose", "plain everyday English"),
    "masters": ("rigorous but readable",),
    "phd_student": ("concise and rigorous",),
}
PREFERENCES = ("the big picture before details", "one example worked to the end", "examples from daily life", "short", "no analogies", "reasons before rules", "a picture described in words",
               "comparison with something already known", "plain prose, no lists", "definitions stated exactly", "to be asked a question on the way", "the history of the idea", "numbers wherever possible", "as little notation as possible")
ACCESS = ("Blind and uses a screen reader: everything visual has to be said in words.", "Dyslexic: short paragraphs, plain words, no dense blocks.", "Loses the thread easily (ADHD): one idea per paragraph, and a clear next step.",
          "Hard of hearing and reads the transcript: the text must stand on its own.", "Colour-blind: never rely on colour to tell things apart.", "Reads on a small phone with a slow connection.",
          "Very nervous about being wrong: treat mistakes as normal.", "Knows far more than the school level suggests: do not talk down.")

# subject -> per band (school, middle, high): (knows, shaky, wrong idea)
_S = tuple[str, str, str]
BY_SUBJECT: dict[str, tuple[_S, _S, _S]] = {
    "arithmetic_school_maths": (("adding and multiplying", "fractions and negative numbers", "thinks multiplying always makes a number bigger"), ("linear equations", "percent of a percent", "adds percentages that follow one another"), ("algebra and proofs", "why the school rules hold", "treats a rule of thumb as a theorem")),
    "calculus_analysis": (("reading graphs", "rates that change", "thinks steep means high"), ("differentiation rules", "what a limit says", "thinks the derivative is the average change"), ("real analysis basics", "uniform convergence", "swaps limits and integrals without a reason")),
    "linear_algebra": (("coordinates", "arrows as numbers", "thinks an arrow changes when it is moved"), ("matrix multiplication", "what an eigenvector means", "thinks matrix order does not matter"), ("vector spaces", "conditioning of a problem", "thinks full rank means well behaved")),
    "probability_statistics": (("fractions, dice", "independent events", "thinks a long losing run makes a win due"), ("means and variances", "conditional probability", "reads a p-value as the chance the idea is wrong"), ("inference", "causal claims from observations", "takes a significant effect for a large one")),
    "proof_discrete_maths": (("patterns", "what counts as a proof", "thinks many examples prove a rule"), ("induction by recipe", "if versus only if", "takes the converse for granted"), ("formal proofs", "choosing the right invariant", "assumes what has to be shown")),
    "physics": (("pushes and pulls", "speed versus acceleration", "thinks motion needs a constant push"), ("Newton's laws", "energy versus power", "thinks heavier things fall faster"), ("field theory basics", "which frame a statement holds in", "takes a model for the thing itself")),
    "chemistry": (("solids, liquids, gases", "atoms versus molecules", "thinks burning destroys matter"), ("balancing equations", "equilibrium", "thinks reactions stop at equilibrium"), ("thermodynamics", "kinetics versus stability", "takes a favourable reaction for a fast one")),
    "biology": (("plants and animals", "what a cell does", "thinks animals adapt because they want to"), ("genes and proteins", "selection acting on populations", "thinks evolution has a goal"), ("molecular mechanisms", "correlation in omics data", "reads one gene as one trait")),
    "medicine_health": (("the main organs", "germs versus illness", "thinks antibiotics cure a cold"), ("physiology basics", "risk versus benefit", "takes a relative risk for an absolute one"), ("study designs", "confounding", "generalises a trial to everyone")),
    "earth_environment": (("weather and seasons", "weather versus climate", "thinks seasons come from the distance to the sun"), ("the water and carbon cycles", "feedbacks", "thinks one cold winter disproves warming"), ("climate models", "uncertainty versus ignorance", "reads a scenario as a forecast")),
    "astronomy_space": (("sun, moon, planets", "why the moon has phases", "thinks the moon's phases are the earth's shadow"), ("gravity and orbits", "sizes and distances", "thinks there is no gravity in orbit"), ("spectra", "how distances are measured", "takes redshift for an ordinary Doppler shift")),
    "programming_algorithms": (("step-by-step instructions", "what a variable is", "thinks the computer guesses what is meant"), ("loops and functions", "recursion", "thinks shorter code is faster code"), ("complexity", "concurrency", "takes average cost for worst case")),
    "systems_engineering": (("phones and the internet", "what a server is", "thinks the cloud is not a computer"), ("processes and networks", "consistency", "thinks a retry is always harmless"), ("distributed systems", "partial failure", "thinks more machines always means faster")),
    "machine_learning_ai": (("apps that recommend things", "learning from examples", "thinks the computer understands like a person"), ("training a model", "overfitting", "thinks higher accuracy always means better"), ("optimisation and architectures", "what a benchmark shows", "takes a correlation inside a model for its reason")),
    "engineering_physical": (("simple machines", "force versus pressure", "thinks bigger is always stronger"), ("statics, circuits", "stress versus strength", "thinks a safety factor covers every error"), ("materials and control", "fatigue", "trusts a simulation without a test")),
    "economics_finance": (("prices and pocket money", "why prices change", "thinks a high price means a greedy seller"), ("supply and demand", "real versus nominal", "adds yearly growth rates"), ("models of markets", "identification", "takes a model's equilibrium for a goal")),
    "business_accounting": (("buying and selling", "profit versus money in hand", "thinks sales are profit"), ("ledgers and margins", "cash flow", "takes a markup for a margin"), ("valuation", "sunk costs", "lets money already spent decide")),
    "history_politics": (("stories of rulers", "cause versus date", "thinks history is a list of dates"), ("main events and actors", "judging a source", "judges the past by today's rules only"), ("historiography", "contingency", "takes the outcome as inevitable")),
    "law_ethics": (("rules and fairness", "law versus right and wrong", "thinks illegal and wrong are the same"), ("rights and duties", "burden of proof", "thinks not guilty means innocent"), ("reading judgments", "principle versus precedent", "takes an example for a rule")),
    "philosophy_reasoning": (("giving reasons", "opinion versus argument", "thinks every opinion is equally good"), ("premises and conclusions", "valid versus true", "attacks the person and not the argument"), ("formal arguments", "charitable reading", "refutes a weaker view than the one held")),
    "language_literature_writing": (("telling a story", "whose voice it is", "thinks the narrator is the author"), ("themes and images", "showing evidence from the text", "looks for one hidden meaning"), ("theory of narrative", "historical reading", "reads a term with today's meaning only")),
    "psychology_social_science": (("feelings and friends", "habit versus choice", "thinks people always know why they act"), ("experiments with people", "samples", "thinks one study settles a question"), ("measurement", "replication", "takes a group average for every person")),
    "geography_places": (("maps of home", "scale", "thinks north is up in reality"), ("climates, cities", "density versus number", "thinks a flat map shows true sizes"), ("spatial data", "scale effects", "draws conclusions about persons from regions")),
    "agriculture_food": (("where food comes from", "what plants need", "thinks plants eat soil"), ("soils and seasons", "nutrients in balance", "thinks more fertiliser means more yield"), ("crop science", "field trials", "takes a trial plot for a farm")),
    "art_music_design": (("drawing, singing", "why some things fit together", "thinks talent is everything"), ("scales, perspective", "breaking a rule on purpose", "thinks rules of art are laws"), ("theory and criticism", "context of a work", "reads intention from effect")),
    "practical_skills": (("using tools with help", "order of steps", "thinks strength replaces technique"), ("home repairs, cooking", "why a step matters", "skips preparation"), ("professional practice", "root cause versus symptom", "fixes the sign and not the cause")),
}
BAND = {"primary": 0, "class_8": 0, "class_9_10": 0, "class_12": 1, "undergraduate": 1, "career_changer": 1, "curious_adult": 1, "manager": 1, "working_engineer": 1, "expert_other_field": 1, "masters": 2, "phd_student": 2}
WORLD = {"primary": "school", "class_8": "school", "class_9_10": "school", "class_12": "school", "undergraduate": "college", "masters": "college", "phd_student": "college",
         "working_engineer": "work", "manager": "work", "expert_other_field": "work", "career_changer": "life", "curious_adult": "life"}
