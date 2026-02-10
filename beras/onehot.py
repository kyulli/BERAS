import numpy as np

from beras.core import Callable


class OneHotEncoder(Callable):
    """
    One-Hot Encodes labels. First takes in a candidate set to figure out what elements it
    needs to consider, and then one-hot encodes subsequent input datasets in the
    forward pass.

    SIMPLIFICATIONS:
     - Implementation assumes that entries are individual elements.
     - Forward will call fit if it hasn't been done yet; most implementations will just error.
     - keras does not have OneHotEncoder; has LabelEncoder, CategoricalEncoder, and to_categorical()
    """

    def fit(self, data):
        """
        Fits the one-hot encoder to a candidate dataset. Said dataset should contain
        all encounterable elements.

        :param data: 1D array containing labels.
            For example, data = [0, 1, 3, 3, 1, 9, ...]
        """
        unique_data = np.unique(data)
        base_matrix = np.eye(len(unique_data))
        self.onehot_dict = {}

        for i, label in enumerate(unique_data):
            self.onehot_dict[label] = base_matrix[i]
        return self

    def forward(self, data):
        if not hasattr(self, "onehot_dict"):
            self.fit(data)

        encoded_matrix = np.zeros((data.shape[0], len(self.onehot_dict)))

        for i in range(data.shape[0]):
            encoded_matrix[i] = self.onehot_dict[data[i]]

        return encoded_matrix

    def inverse(self, data):
        index_to_label = list(self.onehot_dict.keys())
        reversed_data = np.zeros(data.shape[0], dtype=int)

        for i in range(data.shape[0]):
            reversed_data[i] = index_to_label[np.argmax(data[i])]
        return reversed_data
