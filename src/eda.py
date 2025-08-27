import pandas as pd
import matplotlib.pyplot as plt
from src.config import fig_dir, table_dir

def descriptive_analysis(red, white):
    # Descriptive analysis of both datasets
    ## mean, mode, min, max, and count of continuous variables.
    white.describe().to_csv(table_dir + '/WhiteData.csv')
    red.describe().to_csv(table_dir + '/RedData.csv')
    
    # Exploratory analysis of data
    # ## visualizing histograms of continuous variables.
    for col in red.columns: 
        if col!='chlorides':
            plt.figure()
            white[col][white.quality=='GOOD'].hist(grid=False, bins=40, alpha=0.7,color='#efd6ac')
            white[col][white.quality=='POOR'].hist(grid=False, bins=40, alpha=0.7,color='#687351')
            red[col][red.quality=='GOOD'].hist(grid=False, bins=50, alpha=0.7, color='#c44900')
            red[col][red.quality=='POOR'].hist(grid=False, bins=50, alpha=0.7, color='#0d3b66')
            plt.legend(['White Wine - GOOD', 'White Wine - POOR','Red Wine - GOOD','Red Wine - POOR'])
            plt.xlabel(col)
            plt.ylabel('Count')
            plt.savefig(fig_dir+'/histogram_'+col)
        else:
            plt.figure()
            red[col][red.quality=='GOOD'].hist(grid=False, bins=50, alpha=0.7, color='#c44900')
            red[col][red.quality=='POOR'].hist(grid=False, bins=50, alpha=0.7, color='#0d3b66')
            plt.legend(['Red Wine - GOOD','Red Wine - POOR'])
            plt.xlabel('chlorides')
            plt.savefig(fig_dir+'/histogram_'+col)
    plt.close('all')
    return