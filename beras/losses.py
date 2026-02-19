import numpy as np
from typing import List

from beras.core import Diffable, Tensor

class Loss(Diffable):
    @property
    def parameters(self) -> list[Tensor]:
        return []

    def get_weight_gradients(self) -> list[Tensor]:
        return []


class MeanSquaredError(Loss):
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        sq_diff = (y_pred - y_true) ** 2
        return Tensor(np.mean(sq_diff))
    
    def get_input_gradients(self) -> list[Tensor]:
        y_pred, y_true = self.inputs
        # B * D is the total number of elements being averaged
        n_elements = np.prod(y_pred.shape) 
        
        grad_y_pred = (2.0 / n_elements) * (y_pred - y_true)
        grad_y_true = (-2.0 / n_elements) * (y_pred - y_true)
        return [Tensor(grad_y_pred), Tensor(grad_y_true)]

class CategoricalCrossEntropy(Loss):
    def __init__(self, epsilon: float = 1e-12, **kwargs) -> None:
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def forward(self, y_pred, y_true) -> Tensor:
        """
        Categorical cross entropy forward pass!
        Ensure we don't get log calculation errors by 
        clipping the values of y_pred to be between eps, 1-eps 
        (see np.clip)
        """
        self.y_pred_clipped = np.clip(y_pred, self.epsilon, 1-self.epsilon)
        loss = -np.sum(y_true * np.log(self.y_pred_clipped) , axis=1)
        return Tensor(np.mean(loss))

    def get_input_gradients(self) -> List[Tensor]:
        """Categorical cross entropy input gradient method!"""
    
        y_pred, y_true = self.inputs
        B = y_pred.shape[0]

        clipped_pred = self.y_pred_clipped

        grad_y_pred = -(y_true / clipped_pred) / B
        grad_y_true = np.zeros_like(y_true)

        return [Tensor(grad_y_pred), Tensor(grad_y_true)]

