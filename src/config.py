import os

Data_Files = ['Data/winequality-red-modified.csv', 'Data/winequality-white-modified.csv']
random_state = 1000
Target_variable = 'quality'
test_size = 0.2
fig_dir = 'Figures'
table_dir = 'Tables'
model_dir = 'Models'

def ensure_dirs():
    for dir in [fig_dir, table_dir, model_dir]:
        os.makedirs(dir, exist_ok=True)
    return