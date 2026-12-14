"""把两份本地复核产物整理为纯文本证据表。只读取源目录，输出到指定的新目录。"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil

import pandas as pd

SETS={'pilot_test':75000,'round2_test_expanded':15000}

def main():
    """按实际样本键连接两种方法。保留全部误差，用小块 CSV 支持独立重排与网页阅读。"""
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ['diagnosis','chapter','out']:
        parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    d,a,out=args.diagnosis,args.chapter,args.out
    out.mkdir(parents=True,exist_ok=False)
    sources={}
    def source(base,name):
        path=base/name
        tag='diagnosis/' if base==d else 'chapter/'
        sources[tag+name]=hashlib.sha256(path.read_bytes()).hexdigest()
        return path
    def copy(base,name,dst=None):
        dest=out/(dst or name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source(base,name),dest)
    def frame(base,name):
        return pd.read_csv(source(base,name),float_precision='round_trip')
    def save(df,name):
        path=out/name
        path.parent.mkdir(parents=True,exist_ok=True)
        df.to_csv(path,index=False,lineterminator='\n')

    for name in ['array_checks.csv','composition.csv','sampling_check.csv','method_comparison.csv',
                 'gap_decomposition.csv','cumulative.csv','quantiles.csv','main_event_overlap.csv',
                 'historical_checks.csv','error_contribution_by_group.csv','error_contribution_by_item.csv',
                 'error_contribution_by_dataset.csv','error_contribution_by_channel_id.csv','common_windows.csv',
                 'timepoint_summary.csv','history_patterns.csv','largest_mse_losses.csv','largest_mse_gains.csv',
                 'cross/summary.csv','cross/decomposition.csv','cross/by_seed.csv','cross/case_weights.csv',
                 'cross/gate_4308.csv','cross/gate_saturation.csv','cross/case_attribution.csv',
                 'timefuse/gate_check.csv','timefuse/gate_top_features.csv','timefuse/summary_check.csv',
                 'timefuse/gate_inputs_check.csv','replay/differences.csv','raw/4308_event_coverage.csv',
                 'raw/4308_sample_windows.csv','raw/evaluation_exposure.csv','cache/checks.json']:
        copy(d,name)
    # 仅保留本地环境的版本散列及统计量，去掉本地绝对路径。
    raw=json.loads(source(d,'raw/checks.json').read_text())
    del raw['config']
    for info in raw['inputs']:
        del info['parquet'],info['source']
    (out/'raw/checks.json').write_text(json.dumps(raw,indent=2,ensure_ascii=False)+'\n')
    for name in ['descriptive','same_mask','contributions','matched_clock','series','windows']:
        copy(a,f'data/{name}.csv',f'thesis/data/{name}.csv')
    for base,sub in [(d,''),(a,'thesis/')]:
        for fig in sorted((base/'figures').glob('*.png')):
            copy(base,'figures/'+fig.name,sub+'figures/'+fig.name)
    # 排行表适当裁列，完整权重与逐种子值见 cases/。比例、排名、标识和时刻均保留。
    cols='sample_key dataset_name item_id channel_id window_index group_name forecast_time mse_rank mae_rank TimeFuse_mse_rank ViERA_mae ViERA_mse TimeFuse_mae TimeFuse_mse delta_mse ae_share se_share gap_share center scale hist_std max_abs_error max_abs_step max_abs_time future_points_in_other'.split()
    for name in ['top_error_windows','top_mae_windows','top_timefuse_windows','top_medium_windows']:
        save(frame(d,name+'.csv')[cols],name+'.csv')
    listings=['# 两批测试集的逐窗误差','',
              '每个文件有 2,500 个不同起报窗口。分别按 ViERA 跨种子平均 MSE 降序排列，文件名数字为该批 MSE 名次（两端均计）。先合并同一批文件再按 mae_rank 排序，才能取得完整 MAE 尾部。sample_key 中依次为配置、划分、数据集、item、通道和零基窗口号。两个样本集的交集为 79 个键，不能合成一个测试集计算指标。','']
    for tag,n in SETS.items():
        for prefix in ['top_points_','top_tf_points_','coverage_']:
            copy(d,prefix+tag+'.csv')
        for suffix in ['windows','by_model','cross_effects']:
            copy(d,f'cases/{tag}_{suffix}.csv')
        # 保留两系统各自前 20 个窗口及代表性案例的原始曲线。每个样本的 144 行均写在同一文件中。
        s=frame(d,f'cases/{tag}_series.csv')
        keys=s.sample_key.unique()
        for j in range(0,len(keys),10):
            batch=s[s.sample_key.isin(keys[j:j+10])]
            assert batch.groupby('sample_key').size().eq(144).all()
            save(batch,f'cases/{tag}_series_{j//10+1:02d}.csv')
        df=frame(d,f'cache/{tag}_metrics.csv.gz')
        fields=['sample_key','group_name','mse_rank','mae_rank','ViERA_mae','ViERA_mse','TimeFuse_mae','TimeFuse_mse']
        w=df[fields].sort_values('mse_rank')
        assert w.sample_key.nunique()==len(w)==n
        listings += ['## '+tag,'']
        for j in range(0,n,2500):
            filename=f'{tag}_{j+1:05d}_{j+2500:05d}.csv'
            save(w.iloc[j:j+2500],'windows/'+filename)
            listings.append(f'- [第 {j+1:,} 至 {j+2500:,} 窗]({filename})')
        listings.append('')
    (out/'windows/README.md').write_text('\n'.join(listings))
    # 通道明细保持 dataset、item、channel 联合键，按贡献降序截取每批前 100。完整汇总可由逐窗文件恢复。
    channels=frame(d,'error_contribution_by_channel.csv')
    save(channels.sort_values('se_share',ascending=False).groupby('sample_set').head(100),'top_channels.csv')
    (out/'sources.json').write_text(json.dumps(sources,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    main()
