"""Rebuild final tables, paired tests from saved rankings."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from src.runner import score_run
from src.semantic import compare_semantic_study as paired

ROOT = Path(__file__).resolve().parents[2]
METRICS = paired.METRICS
SYSTEMS = ['bm25_title_abstract', 'bm25_full_text', 'qwen_selected', 'semantic_selected', 'semantic_reranked']
LABELS = {'bm25_title_abstract':'BM25 title + abstract','bm25_full_text':'BM25 full text','qwen_selected':'Original-ID Qwen','semantic_selected':'Semantic-ID Qwen','semantic_reranked':'Semantic-ID Qwen + reranker'}

def read(path): return json.loads(path.read_text())
def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def table(rows):
    return '| System | nDCG@10 | MRR@10 | Recall@100 |\n|---|---:|---:|---:|\n'+'\n'.join('| '+LABELS.get(r['system'],r['system'])+' | '+' | '.join(f'{r[k]:.4f}' for k in METRICS)+' |' for r in rows)+'\n'
def tests(arrays, comparisons):
    rows=[]
    for before,after in comparisons:
        if set(arrays[before]) != set(arrays[after]):
            raise ValueError(f"Unmatched queries for {before} and {after}")
        ids=sorted(arrays[before])
        for metric in METRICS:
            a=np.array([arrays[before][q][metric] for q in ids]); b=np.array([arrays[after][q][metric] for q in ids])
            row=paired.paired_test(b-a)
            row.update(before=before,after=after,metric=metric,before_mean=float(a.mean()),after_mean=float(b.mean()))
            rows.append(row)
    paired.holm(rows, key="p_holm")
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/raw')
    args=parser.parse_args(); data=args.data
    out=ROOT/'results/analysis/final'
    arrays={}; rankings={}; sources={}; summary=[]
    qrels=data/'Test_paper_qrels.tsv'; topics=data/'Test.json'
    for system in SYSTEMS:
        folder=ROOT/'results/test'/system
        run=folder/('teacher_run.tsv' if system=='semantic_reranked' else 'run.tsv')
        report=score_run(run,topics,qrels)
        saved=read(folder/('summary.json' if system=='semantic_reranked' else 'metrics.json'))
        expected=saved['teacher_metrics' if system=='semantic_reranked' else 'metrics']
        if report["queries"] != 250 or any(abs(report["metrics"][k] - expected[k]) >= 1e-10 for k in METRICS):
            raise ValueError(f"Test query count or saved scores disagree for {system}")
        arrays[system]={r['query_id']:r for r in report['per_query']}
        rankings[system]={}
        for line in run.read_text().splitlines():
            q,_,paper,rank,score,_=line.split()
            rankings[system].setdefault(q,[]).append((int(rank),paper))
        for q in rankings[system]: rankings[system][q]=[p for _,p in sorted(rankings[system][q])]
        sources[system]={'run':str(run.relative_to(ROOT)),'sha256':sha(run)}
        summary.append({'system':system,**report['metrics'],'source':str(run.relative_to(ROOT/'results'))})
    for q in arrays['semantic_selected']:
        if set(rankings['semantic_selected'][q]) != set(rankings['semantic_reranked'][q]):
            raise ValueError(f"Reranking changed candidates for query {q}")
    comparisons=[('qwen_selected','semantic_selected'),('semantic_selected','semantic_reranked'),('qwen_selected','semantic_reranked'),('semantic_reranked','bm25_title_abstract'),('semantic_reranked','bm25_full_text'),('bm25_title_abstract','bm25_full_text')]
    result=tests(arrays,comparisons)
    context='Exploratory Test analysis after inspecting earlier-model Test results. Semantic pipeline selected using Study. Holm correction covers only these 18 tests, not all past experiments. One training seed; bootstrap intervals describe query sampling, not training variability. Unjudged papers count as nonrelevant.'
    write(out/'test_significance.json',{'split':'Test','queries':250,'seed':42,'permutations':100000,'bootstrap_resamples':10000,'method':'Paired sign-flip randomization, absolute mean difference, Monte Carlo +1 correction; paired percentile bootstrap 95% CI','multiple_testing':'Holm across 18 tests (six system comparisons times three metrics)','context':context,'numpy_version':np.__version__,'inputs':sources,'topics_sha256':sha(topics),'qrels_sha256':sha(qrels),'tests':result})
    write(out/'test_per_query.json',arrays)
    write(ROOT/'results/test/comparison.json',summary)
    # Rebuild every recorded Study row, including exploratory ablations.
    study=[]
    for folder in sorted((ROOT/'results/study').iterdir()):
        if not folder.is_dir():continue
        paths=list(folder.glob('*metrics.json')) or list(folder.glob('summary.json'))
        if not paths:continue
        p=paths[0]; r=read(p); m=r.get('metrics',r.get('teacher_metrics'))
        if not m:continue
        study.append({'system':folder.name,**m,'source':str(p.relative_to(ROOT/'results'))})
    write(ROOT/'results/study/comparison.json',study)
    pilot={}
    for s in ['semantic_selected','semantic_distillation_control','semantic_distillation_teacher']:
        rows=read(ROOT/'results/study'/s/'per_query.json')
        pilot[s]={str(r['query_id']):r['metrics'] for r in rows}
    write(out/'study_pilot_significance.json',{'split':'Study','method':'Same paired method as Test; separate Holm family of six tests','context':'Exploratory development-set pilot; no general claim about distillation. Single seed. Two comparisons times three metrics.','tests':tests(pilot,[('semantic_distillation_control','semantic_distillation_teacher'),('semantic_selected','semantic_distillation_teacher')])})
    # Select illustrative cases by explicit metric rules; these are not a representative sample.
    qs={str(r['query_id']):r['query'] for r in read(topics)}
    gold={}
    for line in qrels.read_text().splitlines():
        q,_,p,g=line.split();gold.setdefault(q,{})[p]=max(int(g),gold.get(q,{}).get(p,0))
    ids=sorted(qs); used=set(); cases=[]
    delta=lambda q:arrays['semantic_reranked'][q]['nDCG@10']-arrays['semantic_selected'][q]['nDCG@10']
    rules=[('largest_reranking_gain',ids,lambda q:-delta(q)),('largest_reranking_loss',ids,delta),('candidate_retrieval_failure',[q for q in ids if arrays['semantic_selected'][q]['Recall@100']==0 and arrays['bm25_full_text'][q]['nDCG@10']>0],lambda q:-arrays['bm25_full_text'][q]['nDCG@10']),('semantic_candidate_gain',ids,lambda q:-(arrays['semantic_selected'][q]['Recall@100']-arrays['qwen_selected'][q]['Recall@100'])),('reranked_above_bm25_abstract',[q for q in ids if arrays['semantic_reranked'][q]['nDCG@10']>arrays['bm25_title_abstract'][q]['nDCG@10']],lambda q:-(arrays['semantic_reranked'][q]['nDCG@10']-arrays['bm25_title_abstract'][q]['nDCG@10']))]
    def paper(p):
        f=data/'JSON Files'/f'{p}.json'
        return {'paper_id':p,'grade':gold[q].get(p),'title':read(f).get('title','') if f.exists() else ''}
    for label,pool,key in rules:
        options=sorted([q for q in pool if q not in used],key=lambda q:(key(q),q))
        if not options:continue
        q=options[0];used.add(q)
        cases.append({'selection_rule':label,'query_id':q,'query':qs[q],'metrics':{s:arrays[s][q] for s in SYSTEMS},'judged_papers':[paper(p) for p in sorted(gold[q])],'top_5':{s:[paper(p) for p in rankings[s][q][:5]] for s in SYSTEMS}})
    write(out/'examples.json',{'selection':'Deterministic extreme-case illustrations using Test judgments; not representative and not independent validation. Null grade means unjudged, not explicitly irrelevant. Titles provide context, not new human relevance labels.','cases':cases})
    text='# Final analysis\n\nReproduce from the repository root with `./run.sh analysis --data /path/to/IR26`. Requires NumPy and the course topics, paper qrels and collection JSON files; no GPU or checkpoints. Outputs are deterministically rebuilt in this folder and the two comparison.json files.\n\n## Test: all 250 queries\n\n'+table(summary)+'\n'+context+'\n\n## Paired Test comparisons\n\nPositive change means the second system scored higher. Significance uses adjusted p < 0.05.\n\n| Second minus first | Metric | Mean change | 95% paired bootstrap CI | Holm p |\n|---|---|---:|---|---:|\n'
    for r in result:
        ci=r['bootstrap_95_percent_ci'];text+=f"| {LABELS[r['after']]} minus {LABELS[r['before']]} | {r['metric']} | {r['mean_change']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {r['p_holm']:.6f} |\n"
    text+='\n## Main findings\n\n- Semantic IDs improve Recall@100 over original-ID Qwen after the 18-test Holm correction. Their nDCG and MRR improvements alone do not pass this correction.\n- Reranking improves nDCG@10 and MRR@10 over semantic Qwen; Recall@100 is identical because the candidate set is unchanged.\n- Both BM25 variants outperform the reranked neural pipeline on all three metrics after correction. Full-text BM25 also outperforms title/abstract BM25.\n- The separate six-test Study pilot analysis finds no corrected significant differences for teacher guidance versus its control or starting checkpoint. This short pilot cannot establish that teacher guidance is generally ineffective.\n\n## Study: development and ablations\n\n'+table(study)+'\nThe original-ID and semantic-ID pilots are different experiments. Semantic identifiers also introduce an embedding model and different target lengths; improvements cannot be attributed only to identifier structure. BM25 and neural systems use different text budgets. Separate reranking uses document text at inference.\n\n## Illustrative Test cases\n\nSelected by the explicit rules in examples.json; not representative examples. Full top-five titles, paper IDs, grades and metrics are in that file.\n'
    for c in cases:
        text+=f"\n### {c['selection_rule']} — query {c['query_id']}\n\n{c['query']}\n\n"+table([{'system':s,**c['metrics'][s]} for s in SYSTEMS])
        for s in ['semantic_selected','semantic_reranked','bm25_full_text']:
            p=c['top_5'][s][0];text+=f"\n- {LABELS[s]} first result: {p['paper_id']} — {p['title']} (grade: {p['grade'] if p['grade'] is not None else 'unjudged'})."
        text+='\n'
        explanations={'largest_reranking_gain':'The reranker promoted judged relevant candidates toward the top. It did not add any candidates.', 'largest_reranking_loss':'The reranker demoted a judged relevant result, illustrating that reranking can harm individual queries.', 'candidate_retrieval_failure':'No judged relevant paper entered the semantic top 100. Reordering these candidates cannot recover it; full-text BM25 provides a contrasting success.', 'semantic_candidate_gain':'Semantic IDs retrieved more judged relevant papers than the original-ID model. This case illustrates a candidate-coverage gain, rather than proving its cause.', 'reranked_above_bm25_abstract':'The reranked pipeline beats title/abstract BM25 on this selected query despite trailing BM25 in aggregate.'}
        text+='\n'+explanations[c['selection_rule']]+'\n'
    (out/'report.md').write_text(text)
    print('Validated all five Test runs against saved scores. Wrote tables, 18 Test tests, six Study pilot tests and',len(cases),'examples to',out)
    for r in result:
        print(r['before'],'->',r['after'],r['metric'],'delta',round(r['mean_change'],6),'Holm p',round(r['p_holm'],6))

