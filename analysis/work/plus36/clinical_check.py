"""Cross-check local aggregate inputs, external cohorts and editable Word tables, then bind SHA256 into qc.py."""
from clinical import *
from docx import Document
from docx.oxml.ns import qn
import zipfile
from clinical_word import L
def run():
    Q.mkdir(parents=True,exist_ok=True)
    num=[];flow=[]
    def n(name,raw,shown):
        assert pd.notna(raw) and pd.notna(shown) and raw==int(raw) and raw==shown,name
        num.append((name,int(raw),int(shown),0,1))
    def close(a,b):
        np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=2e-9,rtol=1e-9,equal_nan=True)
    f=pd.read_csv(FILE('flow'))
    roll=pd.read_csv(W/'v331/tables/funnel.csv').query("branch=='S9c'").iloc[0]
    ref=[89851,88266]+[roll[k] for k in 'paired organ_timing after_esrd after_krt after_ref after_prior after_severe clinical_first known n'.split()]
    for k,r in enumerate(f.itertuples()):
        assert r.incoming==(94458 if not k else ref[k-1])
        n(r.rule,ref[k],r.remaining)
        flow.append((r.rule,r.incoming,r.excluded,r.remaining))
    assert (f.unique_people<=f.remaining).all() and f.unique_people.iloc[3]==roll.unique_candidates
    assert (f.independent_fail_15424.dropna()>=f.excluded[f.independent_fail_15424.notna()]).all()
    t=pd.read_csv(FILE('baseline')).set_index(['panel','feature']).sort_index()
    old=pd.read_csv(W/'v35/tables/s7_baseline.csv').set_index(['panel','feature']).sort_index()
    assert old.index.is_unique and len(old)==184 and t.index.is_unique
    close(t.loc[old.index,old.columns],old)
    smd=pd.read_csv(FILE('smd')).set_index(['group','feature']).sort_index()
    z=pd.read_csv(W/'v35/tables/s7_smd.csv').set_index('feature')
    for g,c in zip(['late','old30_excluded','noTx37_excluded'],z.columns):
        close(smd.loc[g,'smd'].reindex(z.index),z[c])
    for a,i,j in [('all','dev late uncertain',3),('all','event no_event',2),('all','dated uncertain',2),('all','death24 alive24',2),
                  ('all','transfer no_transfer',2),('all','old30_excluded old30_retained',2),('all','noTx37_excluded noTx37_retained',2),
                  ('all','actual_only verified_order ed_only',3),('no_event','limited complete_survivor competing',3),('death24','death_event competing',2)]:
        groups=i.split()
        assert len(groups)==j
        aggregate=t.loc[a]
        parts=[t.loc[k] for k in groups]
        for c in ['total','missing','nonmissing']:
            close(aggregate[c],sum(x[c] for x in parts))
        close((aggregate['mean']*aggregate.nonmissing).fillna(0),sum((p['mean']*p.nonmissing).fillna(0) for p in parts))
    for a,r in t.iterrows():
        assert r.total==r.nonmissing+r.missing
        if pd.notna(r.count_one):
            n('_'.join(a),round(r['mean']*r.nonmissing),r.count_one)
    assert pd.isna(t.at[('unknown','y'),'mean'])
    for r in pd.read_csv(W/'v35/tables/s7_missing30.csv').itertuples():
        g=r.panel+'_'+r.group.replace('would_exclude','excluded')
        n(g+'N',r.n,t.loc[(g,'y'),'total'])
        n(g+'E',r.events,t.loc[(g,'y'),'count_one'])
        close([r.risk,r.median_age,r.male,r.ckd,r.no_visible_cr,r.transfer,r.death24,r.mean_missing],
              [t.loc[(g,c),'median' if c=='age' else 'mean'] for c in ['y','age','male','ckd','no_visible_cr','transfer24','death24','miss30' if r.panel=='old30' else 'miss37']])
    for r in pd.read_csv(W/'s9c/v33/tables/observability.csv').itertuples():
        g={'observed':'all','unobserved':'unknown','separated':'dated','uncertain':'uncertain'}[r.group]
        close([r.n,r.age_median,r.male,r.dm,r.ckd,r.actual,r.stage1,r.transfer,r.icu_days_median,r.hospital_death,r.base_first],
              [t.loc[(g,c),k] for c,k in [('age','total'),('age','median'),('male','mean'),('dm','mean'),('ckd','mean'),('actual','mean'),('early','mean'),('transfer24','mean'),('icu_days','median'),('hosp_death','mean'),('first','mean')]])
    groups=pd.read_csv(FILE('groups')).set_index(['panel','criterion'])
    for r in pd.read_csv(W/'v35/tables/s7_clinical_audit.csv').itertuples():
        c=dict(index_before_ICU='index_before_icu',simultaneous='aki_index_tie',before_ready='aki_before_ready',late_stage1='delayed1',transfer24='transfer',KRT='krt').get(r.criterion,r.criterion)
        if (r.sample,c) in groups.index:
            g=groups.loc[r.sample,c]
            n('n_'+r.sample+c,r.n_group,g.n)
            n('e_'+r.sample+c,r.group_events,g.events)
        elif c in ['icu_death','hospital_death']:
            n('n_'+r.sample+c,r.n_group,t.loc[(r.sample,c.replace('hospital','hosp')),'count_one'])
        elif c=='prior':assert r.n_group==0
        else:raise ValueError((r.sample,c))
    for gp in ['all','dated','dev','late','uncertain']:
        g=groups.loc[gp]
        ev=t.loc[(gp,'y'),'count_one']
        for a,b in [('stage2','stage3'),('cr_only','krt'),('krt_only','both')]:
            flow.append((gp+a,int(g.loc['krt','n'] if a=='krt_only' else ev),int(g.loc[a,'n']),int(g.loc[b,'n'])))
        assert g.loc['event_by_hour_18','n']==ev and g.loc['event_by_hour_18','events']==ev
        assert g.loc['death_no_event','n']+g.loc['death_after_event','n']==g.loc['death24','n']
    for name in ['urine','baseline']:
        d=pd.read_csv(FILE('renal_'+name)).set_index('pop')
        old=pd.read_csv(W/f's9c_renal/renal_{name}.csv').set_index('pop')
        for c in d.columns.intersection(old.columns):
            for i in d.index[d[c].notna()]:n(name+i+c,old.at[i,c],d.at[i,c])
        if name=='urine':
            for r in d.drop(index='unknown').itertuples():
                assert r.both_pos+r.uo_only==r.low12 and r.assessable_legacy+r.uo_only==r.union_pos<=r.assessable
                assert r.post6_both+r.post6_only==r.post6_low and r.post6_known_event+r.post6_only==r.post6_union<=r.post6_assessable
    c=pd.read_csv(FILE('competing')).set_index(['panel','rule','afterT']).sort_index()
    old=pd.read_csv(W/'s9c/v33/tables/competing.csv').rename(columns={'sample':'panel','live_exit':'exit_no_death_in_window'}).replace({'panel':{'full':'all'}}).set_index(['panel','rule','afterT']).sort_index()
    close(c.loc[old.index,old.columns],old)
    for gp in ['all','dated','dev','late','uncertain']:
        for k in ['recorded','death_flag']:
            r=c.loc[gp,k,18]
            n(gp+k+'AJ',t.loc[(gp,'y'),'count_one'],round(r.aki*r.initial))
            n(gp+k+'death',groups.at[(gp,'death_no_event'),'n']+(groups.at[(gp,'death_flag_exit'),'n'] if k=='death_flag' else 0),round(r.death*r.initial))
    doc=Document(R/'report/临床研究表.docx')
    assert len(doc.tables)==13
    assert len([p for p in doc.paragraphs if p.text.startswith('注　')])==13
    assert len([p for p in doc.paragraphs if p.text.startswith('表')])==13
    for ind,tbl in enumerate(doc.tables):
        assert sum(c.width.twips for c in tbl.columns)==8306
        assert tbl.rows[0]._tr.find('.//'+qn('w:tblHeader')) is not None
        for ridx,row in enumerate(tbl.rows):
            for cell in row.cells:
                bd=cell._tc.find('.//'+qn('w:tcBorders'))
                for edge,sz in [('top',12 if ridx==0 else 0),('bottom',6 if not ridx else 12 if ridx==len(tbl.rows)-1 else 0)]:
                    assert int(bd.find(qn('w:'+edge)).get(qn('w:sz')))==sz
                assert cell.paragraphs[0].runs[0].font.size.pt==9
    # Parse rendered table cells independently. Do not regenerate them during QC.
    def get(tb,field,col):
        return next(row.cells[col].text for row in doc.tables[tb].rows if row.cells[0].text==field)
    for ti,panels in enumerate(['all dev late','all no_event event','all dated uncertain','all dev late uncertain',
                              'all old30_retained old30_excluded','all noTx37_retained noTx37_excluded','all unknown',
                              'death24 transfer limited complete_survivor','actual_only verified_order ed_only']):
        for col,gp in enumerate(panels.split(),1):
            txt=doc.tables[ti].rows[0].cells[col].text.split('＝')[1].split('）')[0]
            n('header'+str(ti)+gp,t.loc[(gp,'age'),'total'],int(txt.replace('\u00a0','')))
            for row in doc.tables[ti].rows[1:]:
                label=row.cells[0].text
                k=next((key for key,l in L.items() if l==label),None)
                if not k:continue
                z=t.loc[gp,k]
                if ti==3 or k in BIN:
                    txt=row.cells[col].text.replace('\u00a0','').strip('）')
                    if txt=='—':assert z.nonmissing==0;continue
                    cnt,p=txt.split('（')
                    n(f't{ti}_{gp}_{k}',z.missing if ti==3 else z.count_one,int(cnt))
                    assert abs(float(p)-100*int(cnt)/(z.total if ti==3 else z.nonmissing))<.050001
                elif k=='age':assert row.cells[col].text==f"{z['mean']:.1f}±{z.sd:.1f}"
                elif z.nonmissing:
                    vals=row.cells[col].text.replace('（','，').strip('）').split('，')
                    assert len(vals)==3
                    for value,raw in zip(vals,[z['median'],z.q25,z.q75]):
                        dp=len(value.split('.')[1]) if '.' in value else 0
                        assert abs(float(value)-raw)<=.5000001*10**(-dp)
                else:assert row.cells[col].text=='—'
    for ind,r in enumerate(f.itertuples(),1):
        row=doc.tables[9].rows[ind]
        for k,c0 in enumerate(['incoming','excluded','remaining','unique_people'],1):
            n('flow'+str(ind)+c0,getattr(r,c0),int(row.cells[k].text.replace('\u00a0','')))
    assert get(10,'主规则',2)=='525（7.84）' and get(10,'0～6 h最低值',2)=='432（6.45）'
    assert get(11,'全窗位于T后',5)=='70' and get(11,'终点位于T后',5)=='95'
    for j,r in enumerate(pd.read_csv(FILE('competing')).query("panel=='all'").itertuples(),1):
        for h,key in enumerate(['aki','death','exit_no_death_in_window'],3):
            value=doc.tables[12].rows[j].cells[h].text
            if value=='—':assert h==5 and r.rule=='last_lab'
            else:assert abs(float(value)-getattr(r,key)*100)<.0050001
    for name,rows,cols in [('numbers',num,['ref','raw','shown','places','scale']),('flow',flow,['ref','incoming','excluded','remaining'])]:
        df=pd.DataFrame(rows,columns=cols)
        assert df.ref.is_unique
        df.to_csv(Q/(name+'.csv'),index=False)
    paths=sorted([*T.glob('clinical*.csv'),*R.glob('clinical*.py'),R/'report/临床研究表.docx',*list((R/'report').glob('临床*.md'))])
    hashes={str(p.relative_to(R).as_posix()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (Q/'evidence.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf-8')
    spec=Q.parent/'clinical.json'
    spec.write_text(json.dumps(dict(run='V36-clinical',checks=[dict(profile='numbers',csv='clinical/numbers.csv',expected=len(num)),dict(profile='flow',csv='clinical/flow.csv',expected=len(flow))],evidence=['clinical/evidence.json'])),encoding='utf-8')
    print('Summary cross-checks OK',len(num),len(flow),len(paths))
    subprocess.run([sys.executable,'-I',str(Path(__file__).resolve().parents[2]/'workflow/qc.py'),'check',str(spec)],check=True)
    assert all(hashlib.sha256((R/n).read_bytes()).hexdigest()==v for n,v in hashes.items())
if __name__=='__main__':run()
