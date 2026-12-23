"""Builds data/gold/gold_real_ai_index_v1.jsonl: questions written by hand from the public
Stanford AI Index 2026, chapter 4 (Economy) PDF. Every supporting span is verified verbatim
against the extracted PDF text and every unanswerable question is verified to use terms that
never occur in the document. Run: python scripts/build_gold_real.py"""
import json, re, sys
from pathlib import Path
from pypdf import PdfReader
ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data/uploads/ai_index_2026_ch4.pdf"
norm = lambda s: re.sub(r"\s+", " ", s.replace("\u2019", "'")).strip()
TEXT = norm(" ".join(p.extract_text() or "" for p in PDF and PdfReader(PDF).pages))

# (type, question, answer, aliases, [spans])   unanswerable: answer None, spans = [] and `absent` terms
Q = [
 ("numeric","How much did total global corporate AI investment reach in 2025?","$581.69 billion",["581.69"],["total investment reached $581.69 billion"]),
 ("numeric","By what percentage did global private AI investment grow in 2025?","127.5%",["127.5%"],["global private investment in AI reached $344.7 billion, a 127.5% increase"]),
 ("numeric","How much private investment went to generative AI companies in 2025?","$170.9 billion",["170.9"],["Generative AI companies accounted for $170.9 billion of that total"]),
 ("numeric","How many AI private investment events exceeded $1 billion in 2025?","28",["28 events","28 investment events"],["with 28 events exceeding $1 billion, up from 15 in 2024"]),
 ("numeric","What was the average size of a private AI investment event in 2025?","$66.5 million",["66.5"],["the average private AI investment event in 2025 increased 46% to $66.5"]),
 ("factoid","Which country led global private AI investment in 2025 and by how much?","The United States, nearly $285.9 billion",["285.9"],["with nearly $285.9 billion total invested"]),
 ("numeric","How many newly funded AI companies were there in the United States in 2025?","1,953",["1953"],["the United States led with 1,953 newly funded AI companies in 2025, compared to 172 in the United Kingdom"]),
 ("numeric","How much private AI investment did California receive in 2025?","$218 billion",["218"],["California accounted for $218 billion in 2025"]),
 ("numeric","How large was estimated U.S. consumer surplus from generative AI after growing from $112 billion?","$172 billion",["172"],["grown from $112 billion to $172 billion"]),
 ("numeric","How did the median consumer surplus per generative AI user change?","It tripled from $3.40 to $11.40",["11.40","tripled"],["while the median value per user tripled, from $3.40 to $11.40 over the same period"]),
 ("factoid","Which cloud provider reported more than $150 billion in capital expenditures in 2025?","Google",["Google"],["with Google reporting more than $150 billion"]),
 ("numeric","What share of organizations used AI in at least one business function in 2025?","88%",["88%"],["that their organization uses AI in at least one business function, up to 88% in"]),
 ("numeric","What share of organizations used AI in at least one function in 2024?","78%",["78%"],["2025 from 78% in 2024 (Figure 4.3.1)"]),
 ("numeric","What share of respondents said their organizations regularly use generative AI in a business function?","79%",["79%"],["with 79% of respondents reporting that their"]),
 ("factoid","Which function in business, legal and professional services reported the highest AI usage?","Knowledge management",["knowledge management"],["The highest reported AI usage was in knowledge management"]),
 ("numeric","What share of technology-sector respondents reported scaled AI agent use in software engineering?","24%",["24%"],["software engineering (24%), IT (22%), and"]),
 ("factoid","How quickly did generative AI reach roughly 53% adoption?","Within three years",["three years"],["reached approximately 53% adoption within three years"]),
 ("numeric","What rank did the United States have in population-level AI adoption in the second half of 2025?","24th place (28.3%)",["24th","28.3"],["dropped to 24th place","with a population-level adoption rate of 28.3%"]),
 ("numeric","What adoption level did the United Arab Emirates report?","Above 64%",["64%"],["report adoption levels above 64% and 61%, respectively"]),
 ("factoid","Which economy posted the largest adoption gain between the first and second half of 2025?","South Korea",["South Korea"],["South Korea posted the largest gain of 4.8%"]),
 ("numeric","What share of Anthropic usage did computer and mathematical tasks account for?","Close to 40%",["40%"],["consistently representing close to 40% of activity"]),
 ("numeric","By August 2025, what share of conversations were automation-oriented?","49%",["49%"],["rose from 41% at the start of 2025 to 49% in August"]),
 ("numeric","What share of all job postings required AI skills in Singapore in 2025?","4.69%",["4.69%"],["Singapore led with 4.69% of all job postings"]),
 ("numeric","In how many U.S. job posts did the skill Python appear most often?","258,674",["258674"],["Python appeared the most often, in 258,674 posts"]),
 ("numeric","How many AI job postings did California have in 2025?","170,881",["170881"],["California leads with 170,881 postings"]),
 ("numeric","What share of job postings in the information sector featured AI skills?","13.2%",["13.2%"],["AI skills appearing in a 13.2% share of its job postings"]),
 ("factoid","Which country had the highest relative AI hiring growth according to LinkedIn?","Indonesia (31.7%)",["Indonesia"],["Indonesia recorded the highest relative AI hiring growth at 31.7%"]),
 ("factoid","Which country had the highest concentration of AI talent among LinkedIn members?","Israel",["Israel"],["Israel had the highest concentration of AI talent"]),
 ("numeric","What was Luxembourg's net AI talent inflow per 10,000 LinkedIn members?","5.23",["5.23"],["with 5.23 per 10,000"]),
 ("numeric","What share of AI talent in the United States are women?","34.3%",["34.3%"],["women represent a 34.3%"]),
 ("numeric","How many more issues per hour did customer support agents using an AI assistant resolve?","14% to 15% more",["14%"],["resolved 14%\u201315% more issues per hour"]),
 ("numeric","How much slower did experienced open-source developers become with AI assistance in the METR study?","19 percent",["19 percent"],["became 19 percent slower when using AI assistance"]),
 ("numeric","What was U.S. productivity growth in 2025?","2.7%",["2.7%"],["productivity growth reached 2.7% in 2025"]),
 ("numeric","By how much did AI adoption boost labor productivity in the study of 12,000 European firms?","4%",["4%"],["AI adoption boosted labor productivity by 4%"]),
 ("numeric","How many industrial robots were installed globally in 2024?","542,000",["542000"],["542,000 industrial robots were installed globally"]),
 ("numeric","How many industrial robots did China install in 2024?","295,000",["295000"],["China led the world with 295,000 industrial"]),
 ("numeric","What share of respondents at organizations with at least $1 billion in revenue expect a workforce decrease?","35%",["35%"],["(35% at organizations with \u2265$1 billion in revenue)"]),
 ("paraphrase","How much money did the White House-announced AI data center joint venture plan to invest?","Between $100 billion and $500 billion",["$500 billion"],["plans to invest between $100 billion and $500"]),
 ("paraphrase","What valuation did Anthropic reach after its Series F funding?","$183 billion",["183"],["Anthropic raises $13 billion in Series F funding at a $183 billion post-money valuation"]),
 ("paraphrase","Which company was the first public company to be worth four trillion dollars?","Nvidia",["Nvidia"],["Nvidia becomes the first public company worth $4 trillion"]),
 ("paraphrase","Which Chinese AI app became the most downloaded free app in the U.S. App Store?","DeepSeek",["DeepSeek"],["DeepSeek reaches No. 1 as the most downloaded free app"]),
 ("numeric","How much did mentions of generative AI skills in AI job postings grow from 2024 to 2025?","111%",["111%"],["grew 111% from 2024 to 2025"]),
 ("multihop","What was the combined 2025 private AI investment of China and the United Kingdom?","$18.3 billion",["18.3"],["China ($12.4 billion), and 48.5 times the amount invested in the United Kingdom ($5.9 billion)"]),
 ("multihop","How many more AI job postings did California have than Texas in 2025?","90,334",["90,334","90334"],["California leads with 170,881 postings","Texas follows with 80,547 postings"]),
 ("multihop","By how many percentage points did U.S. private AI investment growth exceed China's growth since 2024?","128 percentage points",["128"],["increased 160.2%, compared to an increase of 32.2% in China"]),
 ("multihop","Which state follows California in AI job postings and how many postings does it have?","Texas, 80,547",["80,547","80547"],["Texas follows with 80,547 postings (8.1% of total)"]),
 ("lexical","What increase in scalability skills was reported in AI job postings?","+733%",["733%"],["ago (+1,358%) alongside an increasing emphasis on scalability (+733%)"]),
]
UNANS = [  # (question, terms that must NOT occur anywhere in the document)
 ("How much did Samsung spend on AI capital expenditures in 2025?", ["Samsung"]),
 ("What was the minimum wage for AI engineers in Kenya in 2025?", ["Kenya"]),
 ("What was Tesla's market capitalization in 2025?", ["Tesla"]),
 ("How much did Vietnam invest in private AI companies in 2025?", ["Vietnam"]),
 ("What percentage of AI job postings required a PhD?", ["PhD", "doctorate"]),
 ("What is the retail price of an Nvidia H100 GPU?", ["H100"]),
]
bad = 0; out = []
for i, (t, q, a, al, spans) in enumerate(Q):
    for s in spans:
        if norm(s) not in TEXT: print("SPAN NOT FOUND:", q, "|", s); bad += 1
    out.append(dict(type=t, question=q, answer=a, aliases=al, answerable=True, supporting_spans=[dict(section="AI Index 2026 ch.4", text=s) for s in spans], history=[], standalone=q))
for q, absent in UNANS:
    for w in absent:
        if re.search(r"\b" + re.escape(w) + r"\b", TEXT, re.I): print("UNANSWERABLE TERM PRESENT:", q, w); bad += 1
    out.append(dict(type="unanswerable", question=q, answer=None, aliases=[], answerable=False, supporting_spans=[], history=[], standalone=q))
for i, o in enumerate(out):
    o["id"] = f"r{i+1:02d}"; o["split"] = "dev" if i % 3 == 0 else "test"
if bad: sys.exit(f"{bad} problems")
(ROOT / "data/gold/gold_real_ai_index_v1.jsonl").write_text("\n".join(json.dumps(o) for o in out) + "\n")
import collections; print(len(out), collections.Counter(o["type"] for o in out), collections.Counter(o["split"] for o in out))
