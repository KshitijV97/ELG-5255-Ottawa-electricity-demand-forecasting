# FILE PURPOSE (plots): draws actual versus predicted demand for the frozen 2025 forecasts. It makes no new predictions
# and does no training. It produces a whole-year chart, one chart per month, and two fixed-window hourly charts for
# 1 and 7 days in July 2025.
# Standard library path handling.
from pathlib import Path
# Command-line argument parser, so the input and output folders can be set when the script is run.
import argparse
import pandas as pd
# Plotting library.
import matplotlib.pyplot as plt
# Date-axis tools: locators and formatters for readable date labels.
import matplotlib.dates as mdates

# Entry point. Keeping the work inside main() avoids running it on import.
def main():
    # Define the command-line interface.
    parser = argparse.ArgumentParser(description='Plot frozen 2025 forecasts without retraining.')
    # Optional folder that contains the two prediction CSV files.
    parser.add_argument('--input-dir', type=Path, default=None)
    # Optional output folder for the figures.
    parser.add_argument('--output-dir', type=Path, default=None)
    # Read the command-line values.
    args = parser.parse_args()
    # Folder of this script.
    here = Path(__file__).resolve().parent
    # Folders to search for the prediction files, in order, if no input folder was given.
    candidates = [here, here/'data/processed/final_model_evaluation', here.parent/'data/processed/final_model_evaluation']
    # Use the input folder given on the command line, or else the first candidate folder that contains both files. next()
    # returns None if none is found.
    source = args.input_dir or next((p for p in candidates if (p/'hourly_test_2025_predictions.csv').exists() and (p/'daily_test_2025_predictions.csv').exists()), None)
    # Stop with a clear message if the prediction files cannot be found.
    if source is None: raise FileNotFoundError('Supply --input-dir containing both prediction CSV files.')
    # Output folder: the one given, or a subfolder of the input folder.
    out = args.output_dir or source/'actual_vs_predicted_demand'
    # Create the output folder if needed.
    out.mkdir(parents=True, exist_ok=True)
    # Style of each line: column name, legend label, colour, line style and width. The actual values are drawn last and
    # thickest, so they stand out.
    styles = [('Persistence_MW','Persistence','#d62728',':',1),('Linear_Regression_MW','Linear Regression','#2563eb','--',1.2),('Random_Forest_MW','Random Forest','#16803c','-',1.4),('Actual_MW','Actual demand','black','-',1.6)]
    # Helper: draw one chart for the rows in d, saved under the name given.
    def plot(d, name, title, freq):
        # Skip empty subsets (for example, a month with no rows).
        if d.empty: return
        # Reindex so missing observations appear as gaps rather than interpolated values.
        # Index by timestamp and regularise the frequency: asfreq inserts a row for any missing timestamp. The line plot then
        # shows a gap there, instead of drawing a straight line across the missing hour.
        d = d.set_index('Target_Timestamp').asfreq(freq)
        fig, ax = plt.subplots(figsize=(13,5))
        # Draw each series as a line with its style.
        for col,label,color,ls,lw in styles:
            ax.plot(d.index,d[col],label=label,color=color,linestyle=ls,linewidth=lw,alpha=.9)
        # Axis labels: fixed EST for the hourly chart and the target date for the daily chart.
        ax.set(title=title,xlabel='Target time (fixed EST)' if freq=='h' else 'Target date',ylabel='Electricity demand (MW)')
        # Automatically chooses sensible date tick positions (between 4 and 10 ticks).
        # The same line sets the locator and a formatter (ConciseDateFormatter) that writes compact labels such as "Jul" or "15".
        loc=mdates.AutoDateLocator(minticks=4,maxticks=10); ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        # Light grid, and a legend below the plot with four columns.
        ax.grid(alpha=.2); ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False)
        # Adjust the layout, save the PNG at 200 dpi (the bounding box keeps the legend), and close the figure to free memory.
        fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=200,bbox_inches='tight'); plt.close(fig)
    # Process the hourly and daily predictions. 'h' is the pandas frequency code for hours and 'D' for days.
    for horizon,freq,label in [('hourly','h','Hourly electricity demand'),('daily','D','Next-day baseload')]:
        # Load the saved predictions (the test-year rows with the timestamps parsed as dates), sorted by time.
        d=pd.read_csv(source/f'{horizon}_test_2025_predictions.csv',parse_dates=['Target_Timestamp']).sort_values('Target_Timestamp')
        # Stop if any timestamp is repeated, because a repeat would break the time index.
        if d.Target_Timestamp.duplicated().any(): raise ValueError('Duplicate timestamps')
        # Whole-year chart.
        plot(d,f'{horizon}_2025',f'{label}: actual vs predicted — 2025',freq)
        # Group the rows by calendar month (to_period('M') gives a month label).
        for month,part in d.groupby(d.Target_Timestamp.dt.to_period('M')):
            # One chart per month.
            plot(part,f'{horizon}_{month}',f'{label}: actual vs predicted — {month}',freq)
        # The fixed-window charts are only made for the hourly series.
        if horizon=='hourly':
            # The window is fixed by the calendar, so the chart is not chosen because the model did well or badly there.
            # Fixed illustrative window, chosen by calendar rather than model performance.
            # Two windows: one day and seven days.
            for days in [1,7]:
                # Window from 1 July 2025 to start + days (the end is excluded).
                start=pd.Timestamp('2025-07-01'); end=start+pd.Timedelta(days=days)
                # Keep the rows in the window and plot them.
                plot(d[(d.Target_Timestamp>=start)&(d.Target_Timestamp<end)],f'hourly_{days}_day',f'Hourly electricity demand: July 1–{days}, 2025' if days>1 else 'Hourly electricity demand: July 1, 2025',freq)
    # Report where the figures are saved.
    print(f'Graphs saved to {out}')
# Run main() only when the script is executed directly, not when it is imported.
if __name__=='__main__': main()
