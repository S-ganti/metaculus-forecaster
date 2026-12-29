"""Starter networks for the Scarcity Equilibrium step: which domains, how they link, what public data measures them.
They are first drafts from general reasoning, not findings. The page shows every line so it can be changed."""
import re

# id, name, Yahoo or FRED symbol, measure, "a high value means shortage", recovery
# links: from, to, sign (+ moves the same way, - opposite), strength 1-3, months of delay, why
RAW = {
"food": ("Food and famine", r"famine|hunger|food (crisis|insecur|price)|\bipc\b|starv|malnutrition|harvest|wheat|\bcorn\b|\brice\b", "Food security in this area", "short", [
    ("safe", "Safety from fighting", "", "", 0, "slow"), ("access", "Aid and market access", "", "", 0, "medium"), ("rain", "Rain and harvest", "", "", 0, "medium"),
    ("afford", "Affordable grain", "ZW=F", "level", 1, "medium"), ("money", "Household money", "", "", 0, "slow")],
    [("safe", "access", 1, 3, .5, "Fighting closes roads and aid routes"), ("safe", "rain", 1, 1, 3, "Displaced farmers plant less"), ("rain", "afford", 1, 2, 2, "A poor harvest raises prices"),
     ("access", "T", 1, 3, .5, "Food arrives through markets and aid"), ("afford", "T", 1, 2, 1, "High prices put food out of reach"), ("money", "T", 1, 2, 1, "Families without income cannot buy food"),
     ("T", "money", 1, 2, 1, "Hungry families sell what they own and work less"), ("T", "access", -1, 1, 2, "Severe hunger draws in more aid")]),
"conflict": ("War and peace", r"\bwar\b|ceasefire|cease-fire|peace|invade|invasion|strike[sd]? (on|against)|military|troops|missile|nato|ukrain|russia|israel|\biran\b|gaza|taiwan|conflict|nuclear (weapon|test)", "Restraint between the two sides", "short", [
    ("trust", "Trust in talks", "", "", 0, "slow"), ("arms", "Weapons and troops available", "", "", 0, "slow"), ("econ", "Economic room to fight", "", "", 0, "slow"),
    ("home", "Public patience at home", "", "", 0, "medium"), ("out", "Outside pressure for calm", "", "", 0, "medium"), ("oil", "Cheap oil", "CL=F", "level", 1, "medium")],
    [("trust", "T", 1, 3, .5, "Working talks hold both sides back"), ("out", "T", 1, 2, 1, "Allies and sanctions raise the cost of attacking"), ("arms", "T", -1, 1, 1, "Plentiful weapons make attack easier"),
     ("econ", "T", -1, 1, 3, "Money lets a side keep fighting"), ("home", "T", -1, 1, 1, "Patience at home lets leaders continue"), ("T", "trust", 1, 3, .5, "Each attack damages the talks"),
     ("T", "oil", 1, 1, .5, "Fighting near producers raises oil prices"), ("oil", "out", -1, 1, 1, "Costly oil makes outsiders push for calm"), ("T", "econ", 1, 1, 3, "Fighting drains both economies")]),
"energy": ("Oil, gas and power", r"\boil\b|\bwti\b|brent|crude|gasoline|natural gas|\blng\b|opec|electric|power grid|blackout|energy|barrel", "Supply of this fuel or power", "short", [
    ("ship", "Safe shipping and pipelines", "", "", 0, "medium"), ("cap", "Spare production capacity", "", "", 0, "slow"), ("stock", "Stocks in storage", "", "", 0, "medium"),
    ("slack", "Slack in world demand", "HG=F", "yoy", 1, "medium"), ("dollar", "Cheap dollars", "DX-Y.NYB", "level", 1, "medium"), ("gas", "Plentiful natural gas", "NG=F", "level", 1, "medium")],
    [("ship", "T", 1, 3, .5, "Blocked routes stop deliveries"), ("cap", "T", 1, 2, 1, "Spare capacity fills gaps"), ("stock", "T", 1, 2, .5, "Stocks cushion a shortfall"),
     ("slack", "T", 1, 2, 1, "A booming economy uses more"), ("dollar", "T", -1, 1, 1, "A cheap dollar lifts buying"), ("gas", "T", 1, 1, 1, "Buyers switch between fuels"),
     ("T", "stock", 1, 2, 1, "A shortage drains storage"), ("T", "slack", -1, 1, 3, "High prices cut demand")]),
"bank": ("Banks and credit", r"\bbank|credit crisis|default|debt ceiling|liquidity|bailout|insolv|bankrupt", "Funding for these borrowers", "short", [
    ("credit", "Easy credit for risky firms", "HYG/LQD", "level", 0, "medium"), ("calm", "Calm markets", "^VIX", "level", 1, "fast"), ("cheap", "Cheap borrowing", "^TNX", "level", 1, "slow"),
    ("share", "Bank share prices", "XLF", "yoy", 0, "medium"), ("trust", "Depositor confidence", "", "", 0, "fast")],
    [("credit", "T", 1, 3, 1, "Lenders stop rolling over loans"), ("trust", "T", 1, 3, 0, "Depositors leave before losses are proven"), ("cheap", "T", 1, 2, 3, "Higher rates cut the value of what banks hold"),
     ("calm", "credit", 1, 2, 0, "Fear raises the price of risk"), ("share", "trust", 1, 2, 0, "Falling shares alarm depositors"), ("T", "share", 1, 2, 0, "Funding trouble hits shares"), ("T", "calm", 1, 2, 0, "Failures frighten markets")]),
"economy": ("Economy and jobs", r"recession|gdp|unemployment|payroll|jobs|inflation|\bcpi\b|deflation|interest rate|\bfed\b|rate (cut|hike)|central bank|tariff|\bnber\b", "Growth and spending", "short", [
    ("credit", "Easy credit for risky firms", "HYG/LQD", "level", 0, "medium"), ("cheap", "Cheap borrowing", "^TNX", "level", 1, "slow"), ("oil", "Cheap oil", "CL=F", "level", 1, "medium"),
    ("stocks", "Household wealth in shares", "^GSPC", "yoy", 0, "medium"), ("jobs", "Hiring", "FRED:UNRATE", "level", 1, "medium"), ("mood", "Confidence, as people feel it", "FRED:UMCSENT", "level", 0, "medium")],
    [("credit", "T", 1, 2, 3, "Firms that cannot borrow cut back"), ("cheap", "T", 1, 2, 9, "Rates reach spending after a long delay"), ("oil", "T", 1, 1, 3, "Costly fuel leaves less for the rest"),
     ("stocks", "mood", 1, 1, 1, "Falling shares make people cautious"), ("mood", "T", 1, 2, 1, "Worried households spend less"), ("T", "jobs", 1, 3, 2, "Falling sales end hiring"),
     ("jobs", "T", 1, 2, 1, "Lost pay is lost spending"), ("jobs", "mood", 1, 2, 1, "Layoffs spread worry"), ("T", "cheap", -1, 2, 3, "Central banks cut rates in a slump")]),
"market": ("Markets and prices", r"bitcoin|\bbtc\b|ethereum|\beth\b|crypto|solana|\bxrp\b|dogecoin|s&p|nasdaq|dow jones|\bgold\b|\bsilver\b|copper|stock|share price|nifty|sensex|market cap|close (above|below)|usd/|/usd|rupee|\byen\b", "Demand for this asset", "excess", [
    ("calm", "Calm markets", "^VIX", "level", 1, "fast"), ("cheap", "Cheap borrowing", "^TNX", "level", 1, "slow"), ("dollar", "Cheap dollars", "DX-Y.NYB", "level", 1, "medium"),
    ("credit", "Easy credit for risky firms", "HYG/LQD", "level", 0, "medium"), ("risk", "Appetite for risk", "^IXIC", "yoy", 0, "medium")],
    [("calm", "T", 1, 2, 0, "Fear makes people sell"), ("cheap", "risk", 1, 2, 2, "Low rates push money into risk"), ("dollar", "T", 1, 1, 1, "A cheaper dollar lifts prices in dollars"),
     ("credit", "risk", 1, 2, 1, "Easy loans feed buying"), ("risk", "T", 1, 2, 0, "Buyers move together across assets"), ("T", "risk", 1, 1, 1, "Gains draw in more buyers")]),
"tech": ("AI and technology", r"\bai\b|\bagi\b|openai|anthropic|\bgpt|gemini|\bllm|chip|semiconductor|nvidia|robot|quantum|spacex|starship|self-driving|robotaxi|model release", "Progress towards this result", "excess", [
    ("chips", "Computing chips", "SMH", "yoy", 0, "medium"), ("power", "Electric power for data centres", "", "", 0, "slow"), ("money", "Investment money", "^IXIC", "yoy", 0, "medium"),
    ("people", "Skilled people", "", "", 0, "slow"), ("rules", "Freedom from new rules", "", "", 0, "slow"), ("rival", "Pressure from rivals", "", "", 0, "medium")],
    [("chips", "T", 1, 2, 3, "Training needs chips"), ("power", "T", 1, 2, 3, "Data centres need power"), ("people", "T", 1, 2, 3, "Scarce experts set the pace"), ("money", "chips", 1, 2, 2, "Money buys chips"),
     ("rules", "T", 1, 1, 1, "Rules slow releases"), ("rival", "T", 1, 2, 1, "Rivals force faster releases"), ("T", "money", 1, 2, 1, "Results draw in investment"), ("T", "rules", -1, 1, 3, "Fast progress brings rules"), ("chips", "power", -1, 1, 3, "More chips use up the power")]),
"health": ("Health and medicine", r"pandemic|outbreak|virus|h5n1|bird flu|measles|ebola|covid|vaccine|\bwho\b declare|mpox|cholera|drug shortage|\bfda\b", "Control of this disease", "short", [
    ("immune", "Immunity in the population", "", "", 0, "slow"), ("watch", "Testing and tracking", "", "", 0, "medium"), ("care", "Hospital capacity", "", "", 0, "medium"),
    ("supply", "Medicines and vaccines", "", "", 0, "medium"), ("trust", "Public trust in advice", "", "", 0, "slow")],
    [("immune", "T", 1, 3, 1, "Fewer immune people, faster spread"), ("watch", "T", 1, 2, .5, "Late detection lets it spread"), ("supply", "T", 1, 2, 1, "Shortages leave cases untreated"), ("trust", "immune", 1, 2, 6, "Distrust lowers vaccination"),
     ("T", "care", 1, 2, .5, "Outbreaks fill hospitals"), ("care", "T", 1, 1, .5, "Full hospitals treat fewer people"), ("T", "watch", -1, 2, 1, "An outbreak brings more testing")]),
"vote": ("Elections and politics", r"election|elected|\bvote|\bwin the\b|president|prime minister|senate|\bhouse\b|parliament|congress|impeach|resign|nominee|cabinet|governor|party|poll|coalition|confirmed as|leave office|out as", "Support for the person or side in question", "excess", [
    ("oil", "Cheap fuel", "CL=F", "level", 1, "medium"), ("stocks", "Household wealth in shares", "^GSPC", "yoy", 0, "medium"), ("mood", "Satisfaction with how things are going", "", "", 0, "medium"),
    ("unity", "Unity within the party", "", "", 0, "medium"), ("money", "Campaign money", "", "", 0, "medium"), ("press", "Good press", "", "", 0, "fast")],
    [("oil", "mood", 1, 1, 1, "Fuel prices are seen every day"), ("stocks", "mood", 1, 1, 2, "Wealth lifts the mood"), ("unity", "T", 1, 3, 1, "Splits lose votes and allies"), ("press", "T", 1, 2, .5, "Scandal costs support"),
     ("money", "T", 1, 1, 1, "Money buys reach"), ("T", "money", 1, 2, .5, "Donors back likely winners"), ("T", "unity", 1, 2, 1, "Falling support splits a party")]),
"home": ("Housing and families", r"housing|house price|home price|rent\b|mortgage|fertility|birth|population|marriage", "Homes and family formation", "short", [
    ("cheap", "Cheap borrowing", "^TNX", "level", 1, "slow"), ("build", "New building", "ITB", "yoy", 0, "slow"), ("income", "Income after costs", "", "", 0, "slow"), ("time", "Free time", "", "", 0, "slow"), ("norm", "What people expect of life", "", "", 0, "slow")],
    [("cheap", "T", 1, 2, 6, "Loan costs decide who can buy"), ("cheap", "build", 1, 2, 3, "Builders borrow too"), ("build", "T", 1, 2, 12, "New homes take time"), ("income", "T", 1, 2, 6, "People wait until they can afford it"),
     ("time", "T", 1, 1, 6, "Long hours delay families"), ("norm", "T", -1, 1, 6, "Higher expectations are harder to meet")]),
"general": ("General", r"", "The thing the question is about", "short", [
    ("means", "Money and resources", "", "", 0, "medium"), ("cap", "Capacity to deliver", "", "", 0, "slow"), ("will", "Will of the people deciding", "", "", 0, "medium"), ("trust", "Trust and confidence", "", "", 0, "medium"), ("room", "Time left", "", "", 0, "slow")],
    [("means", "cap", 1, 2, 1, "Money builds capacity"), ("cap", "T", 1, 2, 1, "Nothing happens without capacity"), ("will", "T", 1, 3, .5, "Decisions need backing"), ("room", "T", 1, 1, 0, "Delay runs out the clock"),
     ("T", "trust", 1, 2, .5, "Setbacks cost trust"), ("trust", "will", 1, 2, 1, "Lost trust weakens will")]),
}


def names():
    return [dict(id=k, name=v[0]) for k, v in RAW.items()]


def pick(title):
    """First by how many of a network's words the title uses; ties go to the order above."""
    t = title.lower()
    n = {k: len({m.group(0) for m in re.finditer(v[1], t)}) for k, v in RAW.items() if v[1]}
    k = max(n, key=n.get)
    return k if n[k] else "general"


def kind(title):
    """Which replayed events a question resembles: decides how much of the network's shift is used by default."""
    k, t = pick(title), title.lower()
    if k in ("market", "energy") or re.search(r"price|inflation|\bcpi\b|interest rate|rate (cut|hike)|yield", t):
        return "prices"
    return "activity" if k == "economy" or re.search(r"housing|building permits|mortgage", t) else "all"


def side(key, title):
    """Which way YES points, from the wording: a first guess, shown on the page."""
    t = title.lower()
    if key == "conflict" and re.search(r"cease-?fire|truce|peace (deal|agreement|treaty|talks)|end of the war|war end", t):
        return "short" if re.search(r"break|collaps|violat|resume", t) else "excess"
    if key == "vote" and re.search(r"resign|impeach|leave office|out as|ousted|removed|\blose\b|step down|no.confidence", t):
        return "short"
    return RAW[key][3]


def build(key, series=None, title=""):
    """series: (symbol, how, direction) when the question itself is about a published number."""
    _, _, target, _, nodes, edges = RAW[key]
    yes = side(key, title)
    f = lambda i: "target" if i == "T" else i
    N = [dict(id=i, name=n, symbol=s, how=h or "level", invert=bool(v), recover=r, state="data" if s else "", target=False) for i, n, s, h, v, r in nodes]
    T = dict(id="target", name=target, symbol="", how="level", invert=False, recover="medium", state="", target=True)
    if series:
        N = [n for n in N if n["symbol"] != series[0]]                # it would be linked to itself
        T.update(symbol=series[0], how=series[1], state="data", name="The number in the question")
        yes = "excess" if series[2] == "above" else "short"
        # these networks are about supply, or growth: a price, or a count of people out of work, moves the other way
        flip = key in ("energy", "food") or series[0] in ("FRED:UNRATE", "FRED:ICSA", "^VIX")
        edges = [(a, b, s * (-1 if flip and "T" in (a, b) else 1), *r) for a, b, s, *r in edges]
    ids = {n["id"] for n in N} | {"target"}
    return dict(template=key, yes=yes, nodes=N + [T], shocks=[],
                edges=[dict(src=f(a), dst=f(b), sign=s, strength=w, lag=l, why=y, adapt=False) for a, b, s, w, l, y in edges if f(a) in ids and f(b) in ids])
