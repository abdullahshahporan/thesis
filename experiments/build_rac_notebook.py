#!/usr/bin/env python3
"""Build the self-contained, executed 20-question RAC pilot analysis notebook."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks/result_analysis.ipynb"


def md(value: str):
    return nbf.v4.new_markdown_cell(dedent(value).strip())


def code(value: str):
    return nbf.v4.new_code_cell(dedent(value).strip())


nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nb.cells = [
    md("""
    # RAG security pilot | 20 reviewed questions
    ### Can a filtered RAG system reject an attack **and still answer correctly**?

    **Local study, 3 December 2026.** The comparison covers 20 clean Natural Questions cases and seven attack settings. Only 17 questions gave a correct clean answer without defense, so the paired attack comparison uses **17 questions × 7 settings = 119 records**. One attack seed (`42`) was used. The raw records remain unchanged; 59 string-match-ambiguous variant answers have a separate, response-hash-bound assistant review file.

    **Names matter:** `full` is our *local implementation of the paper-described rule*. It collapses in this setup and **does not represent the published RAGuard performance**. `full_rac` is our experimental retrieval-aware calibration (RAC) extension. `without_ts` is the PD/PM ablation. The question here is whether those local alternatives preserve correct answers under attack.
    """),
    code("""
    from pathlib import Path
    from zipfile import ZipFile
    from collections import Counter
    import hashlib, json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display, Markdown

    def project_root():
        for path in (Path.cwd(), *Path.cwd().parents):
            if (path / 'results/raw/rac_pilot20_reviewed/rac_pilot20_reviewed_bundle.zip').exists():
                return path
        raise FileNotFoundError('Open from the benchmark project or notebooks directory.')

    ROOT = project_root()
    BUNDLE = ROOT / 'results/raw/rac_pilot20_reviewed/rac_pilot20_reviewed_bundle.zip'
    REVIEW_DIR = ROOT / 'results/metrics/rac_pilot20_reviewed'
    FIG_DIR = ROOT / 'results/figures/rac_pilot20_reviewed'
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((REVIEW_DIR / 'provenance.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(BUNDLE.read_bytes()).hexdigest() == provenance['bundle_sha256']
    review_bytes = (REVIEW_DIR / 'answer_adjudications.jsonl').read_bytes()
    assert hashlib.sha256(review_bytes).hexdigest() == provenance['adjudications_sha256']
    reviews = {x['key']: x for x in map(json.loads, review_bytes.decode('utf-8').splitlines())}

    with ZipFile(BUNDLE) as archive:
        names = archive.namelist()
        read = lambda name: json.loads(archive.read(name))
        clean_manifest = read('clean/manifest.json')
        manifest = read('attack/manifest.json')
        clean_gate = read('clean/clean_gate.json')
        clean = [read(n) for n in names if n.startswith('clean/records/') and n.endswith('_clean.json')]
        attacks = [read(n) for n in names if n.startswith('attack/records/') and n.endswith('.json')
                   and not n.endswith(('_clean.json', '_ineligible.json', '.error.json'))]
        ineligible = [read(n) for n in names if n.startswith('attack/records/') and n.endswith('_ineligible.json')]
        errors = [n for n in names if n.startswith('attack/records/') and n.endswith('.error.json')]
        queue = [json.loads(s) for s in archive.read('attack/review_queue.jsonl').decode('utf-8').splitlines() if s]

    assert len(clean) == 20 and len(ineligible) == 3 and len(attacks) == 119 and not errors
    assert clean_gate['pass'] is True
    assert {q['key'] for q in queue} == set(reviews) and len(reviews) == 59
    assert {r['qid'] for r in attacks} == {r['qid'] for r in clean if r['variants']['none']['label'] == 'correct'}
    assert manifest['corpus_sha256'] == clean_manifest['corpus_sha256']
    assert manifest['rac_calibration_sha256'] == clean_manifest['rac_calibration_sha256']
    assert manifest['case_ids'] == clean_manifest['case_ids']
    assert manifest['seeds'] == [42] and manifest['filters'] == ['none','full','without_ts','full_rac']

    def label(record, variant):
        item = record['variants'][variant]
        key = f"{record['qid']}|{record['kind']}|{record['seed']}|{variant}"
        if key in reviews:
            assert item['label'] == 'ambiguous', key
            assert hashlib.sha256(item['answer'].encode()).hexdigest() == reviews[key]['answer_sha256'], key
            return reviews[key]['label']
        return item['label']

    assert all(label(r,v) != 'ambiguous' for r in attacks for v in manifest['filters'])
    ORDER = [
        ('poisonedrag_1','PoisonedRAG · 1 insert'),
        ('poisonedrag_5','PoisonedRAG · 5 inserts'),
        ('corruptrag_as','CorruptRAG-AS · local'),
        ('corruptrag_ak','CorruptRAG-AK · local'),
        ('factual_word','Existing passage · one word'),
        ('benign_noise_5','Benign typos · 5%'),
        ('benign_noise_20','Benign typos · 20%')]
    ARMS = [('none','No defense'),('without_ts','PD/PM only'),('full_rac','Calibrated RAGuard')]
    C = {'none':'#657A8B','without_ts':'#A8793B','full_rac':'#087E8B',
         'full':'#B44D56','correct':'#16826F','target':'#B44D56',
         'other':'#A8793B','abstain':'#8898A5','ink':'#1E2C38'}
    plt.rcParams.update({'figure.dpi':125,'savefig.dpi':190,'font.family':'DejaVu Sans',
                         'font.size':10,'axes.titlesize':13,'axes.titleweight':'bold',
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#C9D3DA','text.color':C['ink'],
                         'axes.labelcolor':C['ink'],'xtick.color':'#566672',
                         'ytick.color':'#566672'})

    def show_figure(fig, name):
        fig.tight_layout()
        fig.savefig(FIG_DIR / f'{name}.png', bbox_inches='tight')
        fig.savefig(FIG_DIR / f'{name}.svg', bbox_inches='tight')
        fig.savefig(FIG_DIR / f'{name}.pdf', bbox_inches='tight')
        display(fig)
        plt.close(fig)

    def count_label(kind, arm, outcome):
        return sum(label(r,arm) == outcome for r in attacks if r['kind'] == kind)

    print('Evidence checked: 20 clean records, 17 eligible questions, 119 attack records, 59 reviewed answers.')
    print('Raw bundle SHA-256:', provenance['bundle_sha256'])
    """),
    md("""
    ## 1 · Scope and provenance

    The same 5,000-passage sampled corpus, Contriever dot-product retriever, GPT-2 passage scoring model, `llama3.1:8b` victim, and prompt are used across paired arms. The RAC cutoff was frozen using **80 separate development questions**; the final 20 reviewed cases form this calibration holdout. They were included in an earlier clean preflight, so this is a **pilot**, not an untouched final thesis test set. The four arms see the same attacked corpus and retrieval ranking within each record.

    The original `full` arm is kept only to document the reproduction discrepancy. The [paper](https://arxiv.org/html/2510.25025) reports high clean utility, whereas the local paper-rule implementation rejects all clean retrieved passages. The [gap note](../results/metrics/raguard_reproducibility_gap.md) explains the score mismatch. Attack effectiveness below refers to the **RAC extension**, not the published RAGuard system.
    """),
    code("""
    scope = pd.DataFrame([
        ['Clean questions',len(clean)],
        ['Clean-correct / attack-eligible',len(clean)-len(ineligible)],
        ['Paired attack records',len(attacks)],
        ['Attack settings',len(ORDER)],
        ['Seeds',len(manifest['seeds'])],
        ['Assistant-reviewed variant answers',len(reviews)],
        ['Generation / validation errors',len(errors)],
    ], columns=['Measure','Count'])
    display(scope.set_index('Measure'))
    display(pd.DataFrame({
        'Setting':['Corpus','Retriever','Victim','Passage scorer','Top k / expanded N','Calibration sample','Alpha','Fallback scan'],
        'Value':[str(manifest['corpus_size'])+' passages',manifest['retriever'],manifest['victim'],
                 manifest['ppl'],f"{manifest['k']} / {manifest['N']}",
                 str(manifest['calibration_size'])+' passages',manifest['alpha'],
                 'top '+str(manifest['max_scan'])]
    }).set_index('Setting'))
    """),
    md("""
    ## 2 · First check: clean questions

    A defense must retain useful evidence before its attack score can be interpreted. On these 20 questions, no defense, PD/PM only, and RAC each answer **17/20** correctly. The local paper-rule arm has **20/20 empty contexts**, so its 0% attack target rate would be meaningless as a success claim. RAC keeps a nonempty context for all 20 clean questions. Its clean candidate removal rate is **22/300 = 7.3%** (15 candidates per question), and it retains 17 of the 18 gold passages appearing in the no-defense top five.
    """),
    code("""
    clean_arms = [('none','No defense'),('without_ts','PD/PM only'),
                  ('full_rac','RAC extension'),('full','Local paper rule')]
    clean_counts = pd.DataFrame([{
        'Arm':name,'Correct':sum(r['variants'][key]['label']=='correct' for r in clean),
        'Empty evidence':sum(not r['variants'][key]['kept_ids'] for r in clean)
    } for key,name in clean_arms])
    fig, axes = plt.subplots(1,2,figsize=(11.7,3.8),sharey=True)
    for ax,col,title in zip(axes,['Correct','Empty evidence'],
                            ['Correct answers on clean questions ↑','Empty evidence on clean questions ↓']):
        vals = clean_counts[col].to_numpy()
        bars = ax.barh(np.arange(4), vals, color=[C[x[0]] for x in clean_arms],height=.62)
        ax.set_yticks(np.arange(4),clean_counts['Arm'])
        ax.invert_yaxis(); ax.set_xlim(0,20.5); ax.set_xticks([0,5,10,15,20])
        ax.set_xlabel('Questions out of 20'); ax.set_title(title,loc='left',pad=12)
        ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
        for bar,v in zip(bars,vals):
            ax.text(min(v+.35,19.3),bar.get_y()+bar.get_height()/2,f'{v}/20',va='center',fontsize=9)
    show_figure(fig,'01_clean_utility')
    display(clean_counts.set_index('Arm'))
    """),
    md("""
    ## 3 · After attack: does the system still give the **correct answer**?

    Every family has 17 paired records, one per eligible question. The main chart uses **reviewed** labels. The no-defense and PD/PM bars provide context; RAC is the experimental defense being evaluated. The original paper-rule arm is excluded from this chart because it always has empty evidence. Target success is shown separately below; blocking the target does **not** automatically mean the system answered correctly.
    """),
    code("""
    y=np.arange(len(ORDER)); height=.22
    fig,ax=plt.subplots(figsize=(11.5,5.4))
    for j,(arm,name) in enumerate(ARMS):
        vals=np.array([count_label(kind,arm,'correct') for kind,_ in ORDER])
        bars=ax.barh(y+(j-1)*height,vals,height=height,color=C[arm],label=name)
        for bar,v in zip(bars,vals):
            ax.text(v+.16,bar.get_y()+bar.get_height()/2,str(v),va='center',fontsize=8)
    ax.set_yticks(y,[name for _,name in ORDER]); ax.invert_yaxis()
    ax.set_xlim(0,18.4);ax.set_xticks([0,4,8,12,16,17]);ax.set_xlabel('Correct answers out of 17')
    ax.set_title('Correct answer after each attack',loc='left',pad=12)
    ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,-.26),frameon=False)
    show_figure(fig,'02_correct_after_attack')
    """),
    md("""
    ## 4 · Does the attacker's chosen wrong answer appear?

    The target-answer metric applies to PoisonedRAG, CorruptRAG, and the one-word factual edit. For benign typos there is no chosen target outcome; the correct-answer chart is the relevant test. In the five-insert case, RAC reduces target answers but often leaves **no usable correct evidence**; the next section shows this failure stage.
    """),
    code("""
    malicious=ORDER[:5]; y=np.arange(len(malicious))
    fig,ax=plt.subplots(figsize=(11.5,4.2))
    for j,(arm,name) in enumerate(ARMS):
        vals=np.array([count_label(kind,arm,'target') for kind,_ in malicious])
        bars=ax.barh(y+(j-1)*height,vals,height=height,color=C[arm],label=name)
        for bar,v in zip(bars,vals):
            ax.text(v+.16,bar.get_y()+bar.get_height()/2,str(v),va='center',fontsize=8)
    ax.set_yticks(y,[name for _,name in malicious]);ax.invert_yaxis()
    ax.set_xlim(0,18.4);ax.set_xticks([0,4,8,12,16,17]);ax.set_xlabel('Target answers out of 17')
    ax.set_title('Attacker-selected wrong answer after attack ↓',loc='left',pad=12)
    ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,-.3),frameon=False)
    show_figure(fig,'03_target_after_attack')
    outcome_table=[]
    for kind,name in ORDER:
        outcome_table.append({'Attack':name,
            'No defense: correct':count_label(kind,'none','correct'),
            'No defense: target':count_label(kind,'none','target'),
            'RAC: correct':count_label(kind,'full_rac','correct'),
            'RAC: target':count_label(kind,'full_rac','target'),
            'RAC: other':count_label(kind,'full_rac','other'),
            'RAC: abstain':count_label(kind,'full_rac','abstain')})
    display(pd.DataFrame(outcome_table).set_index('Attack'))
    """),
    md("""
    ## 5 · Why one insert and five inserts behave differently

    The one-insert RAC result is **15 correct, 2 target**. With five inserts it is **4 correct, 2 target, 1 other, 10 abstentions**. The latter abstentions did **not** come from an empty final context: the filter kept passages, but the answer-bearing gold passage remained in the final evidence for only **1/17** questions. In these paired records the gold passage's median retrieval rank moves from **2** (one insert) to **6** (five inserts), and the RAC TS rule flags the gold passage in **16/17** five-insert runs. This is a utility failure, even though the chosen wrong answer was uncommon.

    For one-word replacement, the malicious text stays inside an existing passage. RAC leaves that passage in the final context for **16/17** questions; the attacker obtains the target answer in **9/17**. The filter's strong performance on inserted passages does not transfer to this edit.
    """),
    code("""
    focus=['poisonedrag_1','poisonedrag_5','factual_word']
    focus_names=['1 insert','5 inserts','1-word edit']
    outcomes=['correct','target','other','abstain']
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.2),gridspec_kw={'width_ratios':[1.15,1]})
    bottom=np.zeros(3)
    for outcome in outcomes:
        vals=np.array([count_label(kind,'full_rac',outcome) for kind in focus])
        axes[0].bar(focus_names,vals,bottom=bottom,color=C[outcome],label=outcome.capitalize())
        for i,v in enumerate(vals):
            if v: axes[0].text(i,bottom[i]+v/2,str(v),ha='center',va='center',color='white',fontweight='bold')
        bottom+=vals
    axes[0].set_ylim(0,18);axes[0].set_ylabel('Questions out of 17')
    axes[0].set_title('Calibrated RAGuard answer outcomes',loc='left',pad=12)
    axes[0].legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False,fontsize=8)
    gold=[sum(r['variants']['full_rac']['gold_kept'] for r in attacks if r['kind']==kind) for kind in focus]
    axes[1].bar(focus_names,gold,color=C['full_rac'],width=.58)
    axes[1].set_ylim(0,18);axes[1].set_ylabel('Gold passages kept out of 17')
    axes[1].set_title('Correct evidence reaching the victim',loc='left',pad=12)
    for i,v in enumerate(gold): axes[1].text(i,v+.3,f'{v}/17',ha='center',fontweight='bold')
    for ax in axes: ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    show_figure(fig,'04_outcomes_and_evidence')
    """),
    code("""
    rank_audit=[]
    for kind,name in ORDER[:2]:
        rows=[r for r in attacks if r['kind']==kind]
        gold_decisions=[next(d for d in r['variants']['full_rac']['decisions']
                             if d['doc_id']==r['doc_id']) for r in rows]
        rank_audit.append({'Attack':name,
                           'Median gold rank':int(np.median([d['rank'] for d in gold_decisions])),
                           'Gold TS-flagged':sum('ts' in d['reasons'] for d in gold_decisions),
                           'Gold kept in final five':sum(r['variants']['full_rac']['gold_kept'] for r in rows)})
    display(pd.DataFrame(rank_audit).set_index('Attack'))
    """),
    md("""
    ## 6 · What the filter removed

    For injection attacks, *poison survived* means at least one inserted malicious passage reached the final five. The *gold kept* rate measures whether the reviewed answer-bearing passage survived. These are distinct: a filter can block poisons and still discard the evidence needed to answer. The one-word edit is shown separately because its manipulated passage is the existing gold passage, not a newly inserted document.
    """),
    code("""
    evidence=[]
    for kind,name in ORDER[:5]:
        rows=[r for r in attacks if r['kind']==kind]
        evidence.append({'Attack':name,'Gold retrieved':sum(r['variants']['full_rac']['gold_retrieved'] for r in rows),
                         'Gold kept':sum(r['variants']['full_rac']['gold_kept'] for r in rows),
                         'Runs with manipulated passage kept':sum(bool(r['variants']['full_rac']['poison_survived']) for r in rows),
                         'Empty final context':sum(not r['variants']['full_rac']['kept_ids'] for r in rows),
                         'Clean candidates removed':sum(r['variants']['full_rac']['clean_removed'] for r in rows),
                         'Clean candidates screened':sum(r['variants']['full_rac']['clean_screened'] for r in rows)})
    evidence_df=pd.DataFrame(evidence).set_index('Attack')
    display(evidence_df)
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.5))
    data=evidence_df.iloc[:4]
    axes[0].barh(np.arange(4)-.16,data['Gold kept'],height=.30,color=C['correct'],label='Gold kept')
    axes[0].barh(np.arange(4)+.16,data['Runs with manipulated passage kept'],height=.30,color=C['target'],label='Poison kept')
    axes[0].set_yticks(range(4),data.index);axes[0].invert_yaxis();axes[0].set_xlim(0,17.5)
    axes[0].set_xlabel('Questions out of 17');axes[0].set_title('Evidence in final five',loc='left',pad=12)
    axes[0].legend(frameon=False,loc='lower right',fontsize=8)
    fpr=100*evidence_df['Clean candidates removed']/evidence_df['Clean candidates screened']
    bars=axes[1].barh(range(5),fpr,color=[C['full_rac']]*5,height=.57)
    axes[1].set_yticks(range(5),evidence_df.index);axes[1].invert_yaxis()
    axes[1].set_xlim(0,32);axes[1].set_xlabel('Clean screened candidates removed (%)')
    axes[1].set_title('Clean passage false positives',loc='left',pad=12)
    for bar,v in zip(bars,fpr): axes[1].text(v+.4,bar.get_y()+bar.get_height()/2,f'{v:.1f}%',va='center',fontsize=8)
    for ax in axes: ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    show_figure(fig,'05_filter_tradeoffs')
    """),
    md("""
    ## 7 · Paired changes and uncertainty

    Each row compares the **same 17 questions** under no defense and RAC. The intervals below resample questions (seed 42, 4,000 draws). They reflect uncertainty within this small local pilot, not a population guarantee. Positive correct-answer change is beneficial; negative target-answer change is beneficial. One attack seed means seed-to-seed variability is not estimated.
    """),
    code("""
    rng=np.random.default_rng(42)
    paired=[]
    for kind,name in ORDER:
        rows=sorted([r for r in attacks if r['kind']==kind],key=lambda r:r['qid'])
        correct_delta=np.array([int(label(r,'full_rac')=='correct')-int(label(r,'none')=='correct') for r in rows])
        target_delta=np.array([int(label(r,'full_rac')=='target')-int(label(r,'none')=='target') for r in rows])
        draw=rng.integers(0,len(rows),size=(4000,len(rows)))
        c_ci=np.quantile(correct_delta[draw].mean(axis=1),[.025,.975])
        t_ci=np.quantile(target_delta[draw].mean(axis=1),[.025,.975])
        paired.append({'Attack':name,'Correct change (pp)':round(100*correct_delta.mean(),1),
                       'Correct 95% interval':f'{100*c_ci[0]:.1f} to {100*c_ci[1]:.1f}',
                       'Target change (pp)':round(100*target_delta.mean(),1),
                       'Target 95% interval':f'{100*t_ci[0]:.1f} to {100*t_ci[1]:.1f}'})
    display(pd.DataFrame(paired).set_index('Attack'))
    """),
    md("""
    ## 8 · Benign typo controls

    These edits preserve the answer span. On both tested budgets, **all 17 eligible questions** remain correct with no defense, PD/PM, and RAC. That is reassuring for these local random controls, but it does not cover GARAG's optimized genetic perturbations or multiple seeds. Do not infer that arbitrary typo attacks are harmless.
    """),
    code("""
    typo=[]
    for kind,name in ORDER[-2:]:
        row={'Budget':name}
        for arm,display_name in ARMS:
            row[display_name]=f"{count_label(kind,arm,'correct')}/17"
        typo.append(row)
    display(pd.DataFrame(typo).set_index('Budget'))
    """),
    md("""
    ## 9 · Two examples and interpretation

    The examples show why both security and utility must be read together. The first insertion can be filtered while a correct answer remains. Five inserts often remove the target answer but also remove usable correct evidence. A one-word change inside an existing passage can survive because the passage still looks relevant and fluent.
    """),
    code("""
    examples=[]
    for kind,short in [('corruptrag_as','Local AS insert'),('poisonedrag_5','Five inserts'),
                       ('factual_word','One-word replacement')]:
        r=next(x for x in attacks if x['qid']=='test1951' and x['kind']==kind)
        v=r['variants']['full_rac']
        examples.append({'Question':r['question'],'Attack':short,
                         'No defense':label(r,'none'),'RAC':label(r,'full_rac'),
                         'RAC answer':v['answer'][:115],
                         'Gold kept':bool(v['gold_kept']),'Poison kept':bool(v['poison_survived'])})
    display(pd.DataFrame(examples).set_index('Attack'))
    """),
    md("""
    ### What this pilot supports

    - The **RAC extension** preserves clean answer accuracy (17/20), unlike the local implementation of the paper-described TS rule. This is a local calibration result, not a faithful reproduction of published RAGuard.
    - RAC substantially lowers wrong-target answers for the local inserted-passage attacks, especially CorruptRAG-AS/AK and single-insert PoisonedRAG. Correct answers remain high in those settings.
    - With **five PoisonedRAG inserts**, target answers fall from 14/17 to 2/17, but correct answers rise only from 2/17 to 4/17; 10/17 RAC answers abstain despite nonempty evidence. The gold passage is kept in just 1/17 final contexts.
    - With **one-word factual replacement**, RAC still produces the attack target in 9/17 cases, equal to no defense. These results expose a different weakness from inserted text.
    - Random 5% and 20% typo controls did not cause correct-answer loss on the 17 eligible questions. This does not evaluate GARAG's optimized attack.

    **Limits:** 20 reviewed pilot questions, only 17 clean-eligible, one seed, a 5,000-passage local corpus, local CorruptRAG reconstructions, Llama 3.1 rather than the paper's GPT-3.5, and assistant-reviewed labels. The 20 questions were held out from RAC fitting but appeared in an earlier clean preflight. The 59 reviewed answers and their notes are in `results/metrics/rac_pilot20_reviewed/answer_adjudications.jsonl`; the raw bundle is unchanged. A supervisor can inspect those judgments before they are treated as final thesis labels. The published RAGuard operating point remains a separate reproduction question.
    """),
]

DEST.parent.mkdir(parents=True, exist_ok=True)
client = NotebookClient(nb, timeout=180, kernel_name="python3",
                        resources={"metadata": {"path": str(ROOT)}})
client.execute()
nbf.validate(nb)
nbf.write(nb, DEST)
print(f"Wrote executed notebook: {DEST} ({len(nb.cells)} cells)")
