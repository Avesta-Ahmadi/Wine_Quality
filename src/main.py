from src.data_io import load_data
from src.eda import descriptive_analysis
from src.preprocess import preprocess_data
from src.model import modeling


def main():
    red, white = load_data()
    descriptive_analysis(red, white)
    white_x_train, white_x_test, white_y_train, white_y_test, red_x_train, red_x_test, red_y_train, red_y_test = preprocess_data(red, white)
    modeling(white_x_train, white_x_test, white_y_train, white_y_test, 'white')
    modeling(red_x_train, red_x_test, red_y_train, red_y_test, 'red')
    return

if __name__ == '__main__':
    main()



