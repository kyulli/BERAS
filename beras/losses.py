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
        sq = (y_pred - y_true)**2
        per_sample_mse = np.mean(sq, axis=1)
        mse = np.mean(per_sample_mse)
        return Tensor(mse)


    def get_input_gradients(self) -> list[Tensor]:
        y_pred, y_true = self.inputs
        B, D = y_pred.shape

        grad_y_pred = (2.0 / (B*D)) * (y_pred - y_true)
        grad_y_true = (-2.0 / (B*D)) * (y_pred - y_true)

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

        grad_y_pred = -(y_true / y_pred) / B
        grad_y_true = -np.log(y_pred) / B
        
        return [Tensor(grad_y_pred), Tensor(grad_y_true)]
