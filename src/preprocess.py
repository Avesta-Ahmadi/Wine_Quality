import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from src.config import Target_variable, test_size, random_state, fig_dir

def preprocess_data(red, white):
    # Removing missing values in the dataset:
    red = red.dropna()
    white = white.dropna()

    ## train/test split on white dataset
    features = white.columns.to_list()
    features.remove(Target_variable)
    white_Y = white[Target_variable]
    white_X = white.loc[:,features]
    white_x_train, white_x_test, white_y_train, white_y_test = train_test_split(white_X, white_Y, test_size=test_size, random_state=random_state)
    ## train/test split on red dataset
    features.append('chlorides')
    red_Y = red[Target_variable]
    red_X = red.loc[:,features]
    red_x_train, red_x_test, red_y_train, red_y_test = train_test_split(red_X, red_Y, test_size=test_size, random_state=random_state)

    ## Standardize data sets - train the standard scaler on the train set only!
    white_scaler = StandardScaler()
    white_x_train = white_scaler.fit_transform(white_x_train)
    white_x_test = white_scaler.transform(white_x_test)
    red_scaler= StandardScaler()
    red_x_train = red_scaler.fit_transform(red_x_train)
    red_x_test = red_scaler.transform(red_x_test)

    ## label encoding the target variables
    le = LabelEncoder()
    white_y_train = le.fit_transform(white_y_train)
    white_y_test = le.fit_transform(white_y_test)
    red_y_train = le.fit_transform(red_y_train)
    red_y_test = le.fit_transform(red_y_test)

    ## Correlations
    plt.figure(figsize=(12,12))
    sns.heatmap(white_X.corr())
    plt.savefig(fig_dir+'/Correlation_White')
    plt.figure(figsize=(12,12))
    sns.heatmap(red_X.corr())
    plt.savefig(fig_dir+'/Correlation_red')
    plt.close('all')
    return white_x_train, white_x_test, white_y_train, white_y_test, red_x_train, red_x_test, red_y_train, red_y_test
