import pandas as pd
from src.config import ensure_dirs, Data_Files


def load_data():
    # Make a directory for saving graphical and text ouputs.
    ensure_dirs()
    # import data from CSV file into "red" and "white" dataframes
    [red,white] = [pd.read_csv(Data_Files[0],index_col=[0]),pd.read_csv(Data_Files[1],index_col=[0])]
    return red, white
