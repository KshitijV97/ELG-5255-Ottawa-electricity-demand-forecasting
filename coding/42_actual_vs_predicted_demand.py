from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def main():
    parser = argparse.ArgumentParser(description='Plot frozen 2025 forecasts without retraining.')
    parser.add_argument('--input-dir', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    candidates = [here, here/'data/processed/final_model_evaluation', here.parent/'data/processed/final_model_evaluation']
    source = args.input_dir or next((p for p in candidates if (p/'hourly_test_2025_predictions.csv').exists() and (p/'daily_test_2025_predictions.csv').exists()), None)
    if source is None: raise FileNotFoundError('Supply --input-dir containing both prediction CSV files.')
    out = args.output_dir or source/'actual_vs_predicted_demand'
    out.mkdir(parents=True, exist_ok=True)
    styles = [('Persistence_MW','Persistence','#d62728',':',1),('Linear_Regression_MW','Linear Regression','#2563eb','--',1.2),('Random_Forest_MW','Random Forest','#16803c','-',1.4),('Actual_MW','Actual demand','black','-',1.6)]
    def plot(d, name, title, freq):
        if d.empty: return
        # Reindex so missing observations appear as gaps rather than interpolated values.
        d = d.set_index('Target_Timestamp').asfreq(freq)
        fig, ax = plt.subplots(figsize=(13,5))
        for col,label,color,ls,lw in styles:
            ax.plot(d.index,d[col],label=label,color=color,linestyle=ls,linewidth=lw,alpha=.9)
        ax.set(title=title,xlabel='Target time (fixed EST)' if freq=='h' else 'Target date',ylabel='Electricity demand (MW)')
        loc=mdates.AutoDateLocator(minticks=4,maxticks=10); ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.grid(alpha=.2); ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False)
        fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=200,bbox_inches='tight'); plt.close(fig)
    for horizon,freq,label in [('hourly','h','Hourly electricity demand'),('daily','D','Next-day baseload')]:
        d=pd.read_csv(source/f'{horizon}_test_2025_predictions.csv',parse_dates=['Target_Timestamp']).sort_values('Target_Timestamp')
        if d.Target_Timestamp.duplicated().any(): raise ValueError('Duplicate timestamps')
        plot(d,f'{horizon}_2025',f'{label}: actual vs predicted — 2025',freq)
        for month,part in d.groupby(d.Target_Timestamp.dt.to_period('M')):
            plot(part,f'{horizon}_{month}',f'{label}: actual vs predicted — {month}',freq)
        if horizon=='hourly':
            # Fixed illustrative window, chosen by calendar rather than model performance.
            for days in [1,7]:
                start=pd.Timestamp('2025-07-01'); end=start+pd.Timedelta(days=days)
                plot(d[(d.Target_Timestamp>=start)&(d.Target_Timestamp<end)],f'hourly_{days}_day',f'Hourly electricity demand: July 1–{days}, 2025' if days>1 else 'Hourly electricity demand: July 1, 2025',freq)
    print(f'Graphs saved to {out}')
if __name__=='__main__': main()
