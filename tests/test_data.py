from preprocess import load_and_preprocess_data
from beras.core import Tensor
from beras.onehot import OneHotEncoder
import random
import numpy as np

def test_preprocess_shapes():
    """Test the shape of the preprocessed data"""
    X_train, Y_train, X_test, Y_test = load_and_preprocess_data()

    # Check the shape of the preprocessed data
    assert X_train.shape == (60000, 784)
    assert X_test.shape == (10000, 784)
    assert Y_train.shape == (60000,)
    assert Y_test.shape == (10000,)
    print("Preprocess shapes test passed!")

def test_preprocess_values():
    """Test the values of the preprocessed data"""
    X_train, _, X_test, _ = load_and_preprocess_data()

    # Check the values of the preprocessed data
    are_all_between_0_and_1 = ((X_train >= 0) & (X_train <= 1)).all()
    assert are_all_between_0_and_1, "X_train is not between 0 and 1"
    are_all_between_0_and_1 = ((X_test >= 0) & (X_test <= 1)).all()
    assert are_all_between_0_and_1, "X_test is not between 0 and 1"

    print("Preprocess values test passed!")

def test_ohe_validity():
    """Test the validity of the OneHotEncoder"""

    # Generate random data
    length = random.randint(2, 500)
    data = np.random.randint(50, size=length)
    stud_one_hot = OneHotEncoder()

    # Fit the OneHotEncoder
    stud_one_hot.fit(data)

    encoded = stud_one_hot.forward(data)        
    
    # check shape
    num_classes = len(np.unique(data))
    assert encoded.shape == (length, num_classes)
    
    row_sums = encoded.sum(axis=1)
    assert np.all(row_sums == 1)
    assert np.all(np.isin(encoded, [0, 1]))

    print("OHE encoding is valid!")


if __name__ == '__main__':
    '''
    Uncomment the tests you would like to run for sanity checks throughout the assignment
    '''

    # ------Preprocess Tests------

    ### Preprocess shapes ###
    # test_preprocess_shapes()

    ### Preprocess values ###
    # test_preprocess_values()

    # ------OHE Tests------

    ### OHE validity ###
    # test_ohe_validity()
