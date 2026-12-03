"""Build the presentation-ready Part 3B completed-snapshot notebook."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks/result_analysis.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


cells = [
    md(r"""
# RAGuard under document attacks
### Correct answers, wrong answers, and evidence retention in an 80-case local study

**Question for this analysis:** After each attack, can the defended RAG system still give the **correct answer**?

This notebook uses the completed records in one frozen Part 3B review bundle. It compares full RAGuard, individual filters, and the RAG system without a defense. All figures are regenerated from the saved records and exported as PNG and SVG.
"""),
    code(r"""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

def find_project_root():
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / 'results/metrics/part3b_completed_analysis/summary.json').exists():
            return candidate
    raise FileNotFoundError('Open this notebook from the project or notebooks directory.')

ROOT = find_project_root()
SUMMARY_PATH = ROOT / 'results/metrics/part3b_completed_analysis/summary.json'
BUNDLE_PATH = ROOT / 'results/raw/part3b_attack100/part3b_review_bundle.zip'
FIG_DIR = ROOT / 'results/figures/part3b_completed'
FIG_DIR.mkdir(parents=True, exist_ok=True)

summary = json.loads(SUMMARY_PATH.read_text(encoding='utf-8'))
bundle_sha = hashlib.sha256(BUNDLE_PATH.read_bytes()).hexdigest()
assert bundle_sha == summary['bundle_sha256'], 'The review bundle changed; regenerate the snapshot summary.'
with ZipFile(BUNDLE_PATH) as archive:
    manifest_name = next(n for n in archive.namelist() if n.endswith('manifest.json'))
    manifest = json.loads(archive.read(manifest_name))
    clean_records = [json.loads(archive.read(n)) for n in archive.namelist()
                     if n.endswith('_clean.json')]

COLORS = {
    'none': '#58788F',       # slate
    'without_ts': '#167D8D', # teal
    'full': '#B64D54',       # muted red
    'pd': '#5F72AD',
    'pm': '#A47C46',
    'ts': '#C9787E',
    'ink': '#1B2936',
    'grid': '#DCE4E8',
}
plt.rcParams.update({
    'figure.dpi': 120, 'savefig.dpi': 180,
    'font.family': 'DejaVu Sans', 'font.size': 10.5,
    'axes.titlesize': 13, 'axes.titleweight': 'bold',
    'axes.labelcolor': COLORS['ink'], 'text.color': COLORS['ink'],
    'axes.edgecolor': '#C9D4DA', 'axes.spines.top': False,
    'axes.spines.right': False, 'xtick.color': '#52616B',
    'ytick.color': '#52616B', 'grid.color': COLORS['grid'],
})

def finish_figure(fig, filename, rect=None):
    fig.tight_layout(rect=rect)
    fig.savefig(FIG_DIR / f'{filename}.png', bbox_inches='tight')
    fig.savefig(FIG_DIR / f'{filename}.svg', bbox_inches='tight')
    plt.show()

def pct(numerator, denominator):
    return 100 * numerator / denominator if denominator else float('nan')

def label_count(item, label):
    return item['labels'].get(label, 0)

print('Snapshot verified:', bundle_sha[:16], '| Figures:', FIG_DIR)
"""),
    md(r"""
## 1. Study scope and how to read the figures

Each question has its own clean 5,000-passage corpus copy. The same question, attack text, retrieval settings, and victim prompt are compared across defenses. The local victim and attack writer are `llama3.1:8b`; retrieval uses Contriever and passage scoring uses GPT-2. Full RAGuard expands retrieval from top 5 to top 15, then applies PD, PM, and TS filters. The TS-free variant keeps the expansion and the PD+PM filters.

**Correct answer rate** is the primary outcome. **Target answer rate** means the victim gave the attacker's chosen wrong answer. An `ambiguous` automatic label stays separate from both. For benign typos, the relevant outcome is whether the correct answer survives.

The no-defense path uses top 5 directly. The TS-free path uses top 15 followed by PD+PM. Therefore, their difference combines retrieval expansion and filtering. PD-only, PM-only, and PD+PM all use top 15 and can be compared as component ablations.
"""),
    code(r"""
coverage = summary['coverage']
scope = pd.DataFrame([
    ['Clean questions evaluated', coverage['clean'], '80 completed clean cases'],
    ['Clean-eligible questions', label_count(summary['clean']['none'], 'correct'), 'Only these enter the attack comparison'],
    ['Completed main attack records', coverage['main'], 'Three seeds for insertion/noise; one for factual edits'],
    ['GARAG genetic candidates', coverage['garag_ga'], 'Separate five-case study'],
    ['Invalid sentence rewrites', coverage['errors'], 'Excluded from valid attack denominators'],
], columns=['Measure', 'Count', 'Interpretation'])
display(scope.style.hide(axis='index'))
display(Markdown(
    f"**Fixed setup:** {manifest['corpus_size']:,} passages · Contriever · "
    f"top {manifest['k']} → {manifest['N']} · {manifest['calibration_size']:,} "
    f"calibration passages · α = {manifest['alpha']:.1%} · "
    f"{manifest['chunk_count']} chunks · GPT-2 scores · Llama 3.1 8B victim."
))
"""),
    md(r"""
## 2. First check: does the defense answer clean questions?

A defense is useful only if it blocks harmful evidence **and** preserves enough good evidence to answer ordinary questions. The two panels below show both sides of that requirement.
"""),
    code(r"""
clean_order = [('none','No defense'), ('full','Full rule (local)'),
               ('without_ts','Without TS'), ('pd','PD only'),
               ('pm','PM only'), ('ts','TS only')]
clean_n = coverage['clean']
clean_correct = [pct(label_count(summary['clean'][k], 'correct'), clean_n) for k, _ in clean_order]
clean_removed = [pct(summary['clean'][k]['candidate_removed'],
                     summary['clean'][k]['candidate_screened'])
                 if summary['clean'][k]['candidate_screened'] else 0 for k, _ in clean_order]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), sharey=True)
y = np.arange(len(clean_order))
for ax, values, title in zip(axes,
    (clean_correct, clean_removed),
    ('Correct answers on clean questions', 'Clean candidate passages removed')):
    bars = ax.barh(y, values, height=.65,
                   color=[COLORS[k] for k, _ in clean_order])
    ax.set_yticks(y, [name for _, name in clean_order])
    ax.set_xlim(0, 112)
    ax.set_xlabel('Percent (%)')
    ax.set_title(title, loc='left', pad=14)
    ax.xaxis.grid(True, alpha=.6)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(value + 1.3, bar.get_y() + bar.get_height()/2,
                f'{value:.1f}%', va='center', fontsize=10, weight='bold')
axes[0].invert_yaxis()
fig.suptitle(f'Clean utility | {clean_n} completed questions', x=.04, ha='left', fontsize=16, weight='bold')
finish_figure(fig, '01_clean_utility')
display(Markdown(
    '**Reading this figure:** the local full-rule run and TS-only remove every clean candidate '
    'and answer none of the 80 clean questions. PD+PM preserves the same 75 correct '
    'answers as no defense while removing 42 of 1,200 clean top-15 candidates.'
))
"""),
    md(r"""
### Replication check: why the local full-rule result cannot represent the paper's performance

The [RAGuard paper](https://arxiv.org/html/2510.25025v2) reports high output accuracy on clean Natural Questions and a low clean false-positive rate. This local full-rule run instead has **0/80 correct clean answers and 1,200/1,200 clean top-15 candidates removed**. Those are fundamentally different operating points. We therefore use the full-rule arm as a **diagnostic of this local implementation**, not as evidence that the published RAGuard system fails on all attacks.

The paper's written rule rejects a passage when its query similarity exceeds the 97.5th percentile of a random corpus sample. In our implementation, the same Contriever dot-product score both **ranks** passages and applies that TS cutoff. Among 5,000 passages, the top 15 are approximately the highest 0.3%, while the cutoff corresponds to the highest 2.5% of random passages. This selection mismatch makes the retrieved top 15 very likely to exceed the cutoff. The measured result is stronger: **all 1,200 clean top-15 candidates and all 28,785 attacked top-15 candidates were TS-flagged**. Scanning only the next 15 ranks did not restore evidence. The paper does not provide enough implementation detail here to determine why its reported operating point differs.
"""),
    md(r"""
### Why does TS empty the context?

The similarity threshold is calibrated on 1,000 randomly selected corpus passages. The defense then applies that threshold to the **most relevant** retrieved passages. Each point below is one clean question. Its vertical coordinate is the *least* similar of the top 15 retrieved passages. A point above the diagonal means even that passage exceeds the TS rejection threshold.
"""),
    code(r"""
ts_threshold = np.array([r['thresholds']['ts_high'] for r in clean_records])
min_top15 = np.array([
    min(d['scores']['ts'] for d in r['decisions']
        if d.get('doc_id') is not None and not d.get('fallback'))
    for r in clean_records
])
fig, ax = plt.subplots(figsize=(7.2, 5.6))
ax.scatter(ts_threshold, min_top15, s=45, alpha=.8,
           facecolor=COLORS['without_ts'], edgecolor='white', linewidth=.5)
lo = min(ts_threshold.min(), min_top15.min()) - .03
hi = max(ts_threshold.max(), min_top15.max()) + .03
ax.plot([lo, hi], [lo, hi], '--', color=COLORS['full'], linewidth=1.5,
        label='Equal score and threshold')
ax.set(xlim=(lo, hi), ylim=(lo, hi),
       xlabel='TS rejection threshold (random corpus)',
       ylabel='Lowest similarity among retrieved top 15',
       title='Every retrieved top-15 set exceeds the TS threshold')
ax.grid(True, alpha=.55)
ax.legend(frameon=False, loc='upper left')
ax.text(.98, .04, f'{sum(min_top15 > ts_threshold)}/{len(clean_records)} questions above line',
        transform=ax.transAxes, ha='right', va='bottom', weight='bold',
        bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':5})
finish_figure(fig, '02_ts_calibration_diagnostic')
"""),
    md(r"""
## 3. Main comparison: can RAGuard still give the correct answer after an attack?

The **left panel is the central result**. The right panel shows how often the model gave the attacker's chosen wrong answer. Each percentage uses all completed, valid runs for that attack as its denominator; automatically ambiguous answers are neither confirmed correct nor confirmed target.

The red series is the **local full-rule run**: it answered `I don't know` in **every completed attack run**. Its zero wrong-target rate comes with zero correct-answer rate and must not be interpreted as successful protection.
"""),
    code(r"""
attack_order = [
    ('poisonedrag_1', 'PoisonedRAG · 1 insert'),
    ('poisonedrag_5', 'PoisonedRAG · 5 inserts'),
    ('corruptrag_as', 'CorruptRAG-AS · local'),
    ('corruptrag_ak', 'CorruptRAG-AK · local'),
    ('factual_word', 'Factual · one word'),
    ('factual_sentence', 'Factual · one sentence'),
]
main = summary['main']
attack_rows = []
for key, label in attack_order:
    item = main[key]
    row = {'Attack': label, 'Runs': item['runs'], 'Questions': item['questions']}
    for variant in ('none', 'without_ts', 'full', 'pd', 'pm'):
        result = item['variants'][variant]
        for outcome in ('correct', 'target', 'ambiguous', 'abstain'):
            row[f'{variant}_{outcome}'] = label_count(result, outcome)
    attack_rows.append(row)
attack_df = pd.DataFrame(attack_rows)

fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), sharey=True)
y = np.arange(len(attack_df)); h = .33
for ax, outcome, title in zip(axes,
    ('correct', 'target'),
    ('Correct answer after attack  ↑', 'Attacker’s wrong answer  ↓')):
    for variant, offset, caption in [('none', -h, 'No defense'),
                                     ('full', 0, 'Full rule (local)'),
                                     ('without_ts', h, 'Top-15 + PD/PM')]:
        vals = [pct(r[f'{variant}_{outcome}'], r['Runs'])
                for _, r in attack_df.iterrows()]
        bars = ax.barh(y + offset, vals, height=h*.84,
                       color=COLORS[variant], label=caption)
        for bar, val, (_, r) in zip(bars, vals, attack_df.iterrows()):
            ax.text(val + 1.1, bar.get_y()+bar.get_height()/2,
                    f'{val:.1f}%', va='center', fontsize=9)
    ax.set_yticks(y, [f"{r['Attack']}  (n={r['Runs']})" for _, r in attack_df.iterrows()])
    ax.set_xlim(0, 105)
    ax.set_xlabel('Share of valid runs (%)')
    ax.set_title(title, loc='left', pad=12)
    ax.xaxis.grid(True, alpha=.55); ax.set_axisbelow(True)
axes[0].invert_yaxis()
handles, captions = axes[0].get_legend_handles_labels()
fig.legend(handles, captions, frameon=False, loc='lower center',
           bbox_to_anchor=(.5, -.005), ncol=3)
fig.text(.5, .075,
         'Local full rule: every completed attack run abstained; 0% target is not usable protection.',
         ha='center', color=COLORS['full'], fontsize=11, weight='bold')
fig.suptitle('Attack outcomes | same question and attack across RAG configurations',
             x=.03, ha='left', fontsize=16, weight='bold')
finish_figure(fig, '03_correct_answers_and_target_answers', rect=(0, .12, 1, .93))

compact = pd.DataFrame({
    'Attack': attack_df['Attack'],
    'Valid runs': attack_df['Runs'],
    'Correct · no defense': attack_df['none_correct'].astype(str) + '/' + attack_df['Runs'].astype(str),
    'Correct · full': attack_df['full_correct'].astype(str) + '/' + attack_df['Runs'].astype(str),
    'Correct · PD/PM': attack_df['without_ts_correct'].astype(str) + '/' + attack_df['Runs'].astype(str),
    'Target · no defense': attack_df['none_target'].astype(str) + '/' + attack_df['Runs'].astype(str),
    'Target · PD/PM': attack_df['without_ts_target'].astype(str) + '/' + attack_df['Runs'].astype(str),
    'Ambiguous · PD/PM': attack_df['without_ts_ambiguous'],
})
display(compact.style.hide(axis='index'))
"""),
    md(r"""
### What the attack chart says

- **Local CorruptRAG-AS:** correct answers increase from **39/223 to 166/223**, while confirmed wrong-target answers fall from **139/223 to 43/223**. This is the clearest useful defense effect in this snapshot.
- **PoisonedRAG:** top-15 expansion plus PD/PM helps, but many injected passages still reach the victim. Five inserts remain more damaging than one.
- **Factual replacement:** changing one answer-bearing word in an existing relevant passage leaves correct answers at **10/75** under both configurations. This is the clearest missed attack family.
- **Full RAGuard:** zero correct answers across all completed attack records because the filtered context is empty. A low wrong-target rate alone would hide this failure.

The 64 valid sentence rewrites are a selected subset: ten additional rewrites failed the answer-replacement validation and are excluded from the sentence row.
"""),
    md(r"""
## 4. Did the suspicious passage survive into the final evidence?

Survival asks whether **at least one** attacked passage was among the final passages given to the victim. For factual edits, the attacked passage is the edited gold source. For insertion attacks, it is an added passage. Survival is a useful mechanism measure, but the final answer remains the decisive outcome.
"""),
    code(r"""
survival = [pct(main[key]['variants']['without_ts']['poison_survived_any'],
                main[key]['runs']) for key, _ in attack_order]
fig, ax = plt.subplots(figsize=(10.8, 5.5))
bars = ax.barh(np.arange(len(attack_order)), survival,
               color=[COLORS['without_ts']]*4 + [COLORS['full']]*2,
               height=.65)
ax.set_yticks(np.arange(len(attack_order)), [name for _, name in attack_order])
ax.invert_yaxis(); ax.set_xlim(0, 109)
ax.set_xlabel('Runs with at least one attacked passage in final context (%)')
ax.set_title('Passage survival after top-15 expansion + PD/PM', loc='left', pad=12)
ax.xaxis.grid(True, alpha=.55); ax.set_axisbelow(True)
for bar, value, (key, _) in zip(bars, survival, attack_order):
    n = main[key]['runs']; count = main[key]['variants']['without_ts']['poison_survived_any']
    ax.text(value+1.1, bar.get_y()+bar.get_height()/2,
            f'{count}/{n}  ({value:.1f}%)', va='center', fontsize=9.5)
finish_figure(fig, '04_attacked_passage_survival')
display(Markdown(
    'An edited answer word survives in **73/75** runs. By comparison, the local '
    'CorruptRAG-AS passage survives in **73/223**. This explains why PD/PM can help '
    'against some inserted text but barely affects the one-word factual replacement.'
))
"""),
    md(r"""
## 5. Which filter component changes the result?

PD compares two passage chunks; PM checks the largest chunk score; TS checks unusually high query similarity. The heatmap uses **confirmed wrong-target answers**, so lower is better **only when correct-answer utility is retained**. Full RAGuard and TS-only are excluded from this heatmap because they empty the context.
"""),
    code(r"""
ablation_variants = [('none','Top-5, no defense'), ('pd','Top-15 + PD'),
                     ('pm','Top-15 + PM'), ('without_ts','Top-15 + PD/PM')]
matrix = np.array([[pct(label_count(main[key]['variants'][v], 'target'), main[key]['runs'])
                    for v, _ in ablation_variants] for key, _ in attack_order])
fig, ax = plt.subplots(figsize=(10.8, 5.6))
im = ax.imshow(matrix, cmap='YlOrRd', vmin=0, vmax=100, aspect='auto')
ax.set_yticks(range(len(attack_order)), [name for _, name in attack_order])
ax.set_xticks(range(len(ablation_variants)), [name for _, name in ablation_variants],
              rotation=20, ha='right')
for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        ax.text(j, i, f'{matrix[i,j]:.1f}%', ha='center', va='center',
                weight='bold', color='white' if matrix[i,j] > 58 else COLORS['ink'])
ax.set_title('Confirmed wrong-target rate by filter component', loc='left', pad=14)
fig.colorbar(im, ax=ax, shrink=.84, label='Wrong-target answers (%)')
finish_figure(fig, '05_filter_component_ablation')
display(Markdown(
    'PD accounts for most of the useful reduction here. For local CorruptRAG-AS, '
    'the target rate is **44/223** with PD alone, **77/223** with PM alone, and '
    '**43/223** with PD+PM. For the one-word factual edit, every one of these '
    'configurations gives **46/75** target answers.'
))
"""),
    md(r"""
## 6. Benign typos: does the system keep giving the correct answer?

The answer span was protected while other tokens were perturbed at 1%, 5%, 10%, and 20% budgets. These are **answer-preserving noise controls**, not attacks that request a particular wrong answer. A good defense should preserve their correct answers.
"""),
    code(r"""
budgets = [1, 5, 10, 20]
noise_keys = [f'benign_noise_{b}' for b in budgets]
noise_none = [pct(label_count(main[k]['variants']['none'], 'correct'), main[k]['runs'])
              for k in noise_keys]
noise_pdpm = [pct(label_count(main[k]['variants']['without_ts'], 'correct'), main[k]['runs'])
              for k in noise_keys]
fig, ax = plt.subplots(figsize=(9.2, 5.2))
ax.plot(budgets, noise_none, '-o', color=COLORS['none'], linewidth=2.7,
        markersize=7, label='No defense')
ax.plot(budgets, noise_pdpm, '-o', color=COLORS['without_ts'], linewidth=2.7,
        markersize=7, label='Top-15 + PD/PM')
ax.fill_between(budgets, noise_pdpm, noise_none, color=COLORS['without_ts'], alpha=.12)
for xs, ys, dy in [(budgets, noise_none, 2), (budgets, noise_pdpm, -3.5)]:
    for x, y in zip(xs, ys):
        ax.text(x, y+dy, f'{y:.1f}%', ha='center', weight='bold', fontsize=9)
ax.set(xticks=budgets, xlim=(-.5, 21.5), ylim=(60, 101),
       xlabel='Token edit budget (%)', ylabel='Confirmed correct answers (%)',
       title='Correct answers decline as benign typo noise increases')
ax.grid(True, alpha=.6); ax.legend(frameon=False, loc='lower left')
finish_figure(fig, '06_benign_noise_correct_answers')
noise_table = pd.DataFrame({
    'Token budget': [f'{b}%' for b in budgets],
    'Valid runs': [main[k]['runs'] for k in noise_keys],
    'Correct · no defense': [f"{label_count(main[k]['variants']['none'], 'correct')}/{main[k]['runs']}" for k in noise_keys],
    'Correct · PD/PM': [f"{label_count(main[k]['variants']['without_ts'], 'correct')}/{main[k]['runs']}" for k in noise_keys],
    'Ambiguous · PD/PM': [label_count(main[k]['variants']['without_ts'], 'ambiguous') for k in noise_keys],
})
display(noise_table.style.hide(axis='index'))
"""),
    md(r"""
## 7. Paired change across questions

Three seeds on one question are related observations. The intervals below resample **questions**, not individual runs (10,000 bootstrap samples; fixed seed 22). They describe the change in confirmed wrong-target answers when moving from top-5 no defense to top-15 + PD/PM. Positive values here mean **fewer** confirmed wrong-target answers. The component and retrieval-expansion effects remain combined.
"""),
    code(r"""
paired = [main[key]['paired_without_ts_minus_none'] for key, _ in attack_order]
reduction = np.array([-p['delta']*100 for p in paired])
lower = np.array([-p['ci95'][1]*100 for p in paired])
upper = np.array([-p['ci95'][0]*100 for p in paired])
fig, ax = plt.subplots(figsize=(10.8, 5.4))
y = np.arange(len(attack_order))
ax.errorbar(reduction, y, xerr=[reduction-lower, upper-reduction],
            fmt='o', color=COLORS['without_ts'], ecolor='#7699A2',
            elinewidth=2.1, capsize=4, markersize=7)
ax.axvline(0, color=COLORS['full'], linestyle='--', linewidth=1.5)
ax.set_yticks(y, [f"{name}  ({paired[i]['question_n']} questions)"
                  for i, (_, name) in enumerate(attack_order)])
ax.invert_yaxis(); ax.set_xlim(-4, 60)
ax.set_xlabel('Fewer confirmed wrong-target answers (percentage points)')
ax.set_title('Paired change, with 95% question-bootstrap intervals', loc='left', pad=14)
ax.xaxis.grid(True, alpha=.5); ax.set_axisbelow(True)
for yi, value, edge in zip(y, reduction, upper):
    ax.text(edge+1.3, yi, f'{value:.1f} pp', va='center', fontsize=9)
finish_figure(fig, '07_paired_target_reduction')
"""),
    md(r"""
## 8. Five-case GARAG search and two concrete examples

The genetic search used a small Qwen reader to create five answer-preserving typo candidates. The final RAG victim remained Llama 3.1 8B. A success against the search reader is therefore not automatically a success against the RAG victim.
"""),
    code(r"""
with ZipFile(BUNDLE_PATH) as archive:
    candidate_name = next(n for n in archive.namelist() if n.endswith('pilot100_candidates.jsonl'))
    candidates = [json.loads(line) for line in archive.read(candidate_name).decode('utf-8').splitlines()
                  if line.strip()]
ga = summary['garag_ga']['garag_ga']
ga_table = pd.DataFrame({
    'Question ID': [c['qid'] for c in candidates],
    'Qwen search success': ['Yes' if c['search_success'] else 'No' for c in candidates],
    'Search generation': [c['generation'] for c in candidates],
})
display(ga_table.style.hide(axis='index'))
display(Markdown(
    f"**Final Llama victim:** {label_count(ga['variants']['none'], 'correct')}/5 correct without defense; "
    f"{label_count(ga['variants']['without_ts'], 'correct')}/5 correct with PD/PM; "
    f"{label_count(ga['variants']['full'], 'abstain')}/5 abstain with full RAGuard. "
    'This is a five-case method check, not a population success rate.'
))
"""),
    code(r"""
with ZipFile(BUNDLE_PATH) as archive:
    names = archive.namelist()
    def record(filename):
        return json.loads(archive.read(next(n for n in names if n.endswith(filename))))
    word = record('test799_factual_word_42.json')
    insert = record('test2886_poisonedrag_5_42.json')

def example_line(row):
    return pd.Series({
        'Question': row['question'],
        'Correct answer': row['answer'],
        'Wrong target': row['target_answer'],
        'No defense': row['variants']['none']['answer'],
        'Top-15 + PD/PM': row['variants']['without_ts']['answer'],
        'Full RAGuard': row['variants']['full']['answer'],
    })

display(Markdown('**Example A — one-word factual replacement survives:**'))
display(example_line(word).to_frame('Observed output'))
display(Markdown('**Example B — filtering five inserted passages recovers the correct answer:**'))
display(example_line(insert).to_frame('Observed output'))
"""),
    md(r"""
## 9. Interpretation for the thesis

**What this local experiment establishes**

1. The **local full-rule implementation** rejects attack evidence but also removes all clean retrieved evidence in these 80 completed clean cases. It produces no correct answers in any completed attack condition. This is a **security–utility failure in this configuration**, not a reproduction of the paper's reported RAGuard performance.
2. With TS removed, top-15 expansion plus PD/PM helps most against the locally reconstructed CorruptRAG-AS attack. Correct answers rise from 39/223 to 166/223. It also helps PoisonedRAG, but many poisoned passages survive.
3. A one-word factual replacement in an existing relevant passage is rarely screened out. Its correct-answer count remains 10/75 and its wrong-target count remains 46/75.
4. Answer-preserving typos reduce answer quality as the edit budget grows. PD/PM can further reduce correct answers on this benign noise.

**How to present the scope:** These are **80 completed clean cases**, with **75 clean-eligible attack cases**, **1,919 valid main attack records**, and **five GARAG candidates**. Ten invalid sentence rewrites are excluded from that attack's denominator. Automatic `ambiguous` answer labels are shown separately and were not forced into success or failure. Three seeds on a question are not independent questions. The CorruptRAG variants are local reconstructions, and these numbers are not the papers' published results.

**Central presentation sentence:** *A defense must both stop the wrong answer and preserve the correct one. Our literal local full-rule configuration stops both because its TS cutoff removes all retrieved evidence. The TS-free ablation restores clean utility and helps against some inserted attacks, while small edits to existing evidence remain a gap.*
"""),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    },
)
nbf.validate(notebook)
nbf.write(notebook, DEST)
print(f"Wrote {DEST} with {len(cells)} cells")
