"""离线核对本目录的两批逐窗误差与重要结论。仅用 Python 标准库，不访问缓存、网络或模型。"""
import csv
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    """相对资料根目录读 CSV，保留字符串键、排名与样本划分。"""
    with (ROOT / path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def total(rows, field):
    return math.fsum(float(r[field]) for r in rows)

def close(actual, expected, label, rel=2e-10):
    """汇总表有十进制舍入，逐点回放另按历史 float32 给出允许误差。"""
    if not math.isclose(actual, float(expected), rel_tol=rel, abs_tol=1e-9):
        raise ValueError((label, actual, expected))

def batch(tag,n):
    """验证每个键一次、两套完整排名、均值及误差集中度，返回 MSE 降序表。"""
    paths=sorted((ROOT/'windows').glob(tag+'_*.csv'))
    w=[r for p in paths for r in read(p)]
    assert n==len(w)==len({r['sample_key'] for r in w})
    for metric in ('mae','mse'):
        ranked=sorted(w,key=lambda r:int(r[metric+'_rank']))
        values=[float(r['ViERA_'+metric]) for r in ranked]
        assert all(math.isfinite(v) and v>=0 for v in values)
        assert [int(r[metric+'_rank']) for r in ranked]==list(range(1,n+1))
        assert all(x>=y for x,y in zip(values,values[1:]))
        for model in ('ViERA','TimeFuse'):
            v=total(w,model+'_'+metric)/n
            ref=next(r for r in read('quantiles.csv') if (r['method'],r['sample_set'],r['metric'])==(model,tag,metric))
            close(v,ref['mean'],(tag,model,metric))
    assert all(int(r['mse_rank'])==i for i,r in enumerate(w,1))
    for r in read('thesis/data/contributions.csv'):
        if int(r['n'])==n:
            k=int(r['k'])
            for m,f in [('mae','ae_share'),('mse','se_share')]:
                close(total(w[:k],'ViERA_'+m)/total(w,'ViERA_'+m),r[f],(tag,k,f))
    for r in read('thesis/data/descriptive.csv'):
        if int(r['n'])!=n: continue
        col='ViERA_'+r['metric'].lower()
        values=sorted(float(row[col]) for row in w[int(r['exclude']):])
        close(math.fsum(values)/len(values),r['mean'],(tag,col,'mean'))
        for field,p in [('p50',.50),('p90',.90),('p95',.95),('p99',.99),('p999',.999),('maximum',1.)]:
            q=p*(len(values)-1)
            lo=int(q)
            close(values[lo]+(q-lo)*(values[math.ceil(q)]-values[lo]),r[field],(tag,col,field))
    for ref in read('error_contribution_by_group.csv'):
        if ref['sample_set']!=tag: continue
        g=[r for r in w if r['group_name']==ref['group_name']]
        assert len(g)==int(ref['n'])
        close(total(g,'ViERA_mse')/total(w,'ViERA_mse'),ref['se_share'],ref['group_name'])
    print(tag,n,'MAE / MSE',total(w,'ViERA_mae')/n,total(w,'ViERA_mse')/n)
    return w

def contrast(w):
    """同一掩码内比较，按差值之和验证净贡献，避免误把单方法平方占比当作方法间差额。"""
    by_t=sorted(w,key=lambda r:float(r['TimeFuse_mse']),reverse=True)
    assert float(by_t[749]['TimeFuse_mse'])>float(by_t[750]['TimeFuse_mse'])
    masks={'all':w,'tf_two':by_t[:2],'without_tf_two':by_t[2:],'viera_three':w[:3],
           'without_both_tails':[r for r in by_t[750:] if int(r['mse_rank'])>750],
           'without_one_channel':[r for r in w if '__TEST_DATA_MIN__item4308__ch4__' not in r['sample_key']]}
    assert len({r['sample_key'] for r in w[:3]+by_t[:2]})==5
    def diff(rows):
        return math.fsum(float(r['TimeFuse_mse'])-float(r['ViERA_mse']) for r in rows)
    for ref in read('thesis/data/same_mask.csv'):
        rows=masks[ref['mask']]
        assert len(rows)==int(ref['n'])
        close(diff(rows)/diff(w),ref['net_gap_share'],ref['mask'])
        for m in ('mae','mse'):
            v,t=total(rows,'ViERA_'+m),total(rows,'TimeFuse_'+m)
            close(v/len(rows),ref['v_'+m],m)
            close(t/len(rows),ref['t_'+m],m)
            close(1-v/t,ref[m+'_gain'],m)
    mae_top=[r for r in w if int(r['mae_rank'])<=750]
    assert sum(int(r['mse_rank'])<=750 for r in mae_top)==529
    for ref in read('method_comparison.csv'):
        if ref['sample_set']!='pilot_test' or ref['method'] not in ('ViERA','TimeFuse'): continue
        if ref['mask'] not in ('top_MAE','top_MSE'): continue
        rows=mae_top if ref['mask']=='top_MAE' else w[:750]
        for m in ('mae','mse'): close(total(rows,ref['method']+'_'+m)/750,ref[m],m)
    print('前三窗绝对与平方占比',*[total(w[:3],m)/total(w,m) for m in ('ViERA_mae','ViERA_mse')])
    print('TimeFuse 最差两窗的净差额占比',diff(by_t[:2])/diff(w))

def cases():
    """用七个案例的四条路由曲线复算指标，并对照同一时刻的两条匿名序列。"""
    points=read('thesis/data/series.csv')
    rows=read('thesis/data/windows.csv')
    assert len(rows)==7 and len(points)==7*144
    for r in rows:
        z=[p for p in points if p['sample_key']==r['sample_key'] and int(p['step'])>0]
        assert len(z)==48
        for model in ['ViERA16','ViERA17','ViERA18','TimeFuse','DLinear','PatchTST','CrossFormer','ES','SNaive']:
            errors=[abs(float(p[model+'_z'])-float(p['cache_true'])) for p in z]
            for m,power in [('mae',1),('mse',2)]:
                close(math.fsum(x**power for x in errors)/48,r[model+'_'+m],model,rel=3e-6)
    at=[r for r in points if r['utc']=='2023-07-28 08:20:00' and r['sample_key'].endswith(('__item10059__ch4__win23','__item4308__ch4__win33'))]
    assert len(at)==2 and all(float(r['actual_raw'])==1e-5 for r in at)
    vals=sorted(float(r['ViERA_step_se']) for r in at)
    close(vals[1]/vals[0],1837.040937703584,'08:20')
    ev=read('main_event_overlap.csv')
    assert len(ev)==6 and all(float(r['future_pilot_test'])==1 and float(r['future_round2_test_expanded'])==0 for r in ev)
    print('7 个案例、6 个目标点、同一时刻的平方误差比通过核验')

def main():
    """按独立样本集复核，并确认文档所有相对链接在本地可解析。"""
    if not __debug__: raise RuntimeError('请勿使用 -O 跳过断言')
    m=batch('round2_test_expanded',15000)
    w=batch('pilot_test',75000)
    assert len({r['sample_key'] for r in w}&{r['sample_key'] for r in m})==79
    contrast(w)
    cases()
    for file in ROOT.rglob('*.md'):
        for href in re.findall(r'\]\(([^)]+)\)',file.read_text(encoding='utf-8')):
            if not href.startswith(('https://','http://','#')):
                assert (file.parent/href).exists(),(file,href)
    print('资料表与相对链接核验通过')

if __name__=='__main__':
    main()
