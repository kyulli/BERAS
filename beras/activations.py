import numpy as np

from beras.core import Diffable, Tensor

class Activation(Diffable):
    @property
    def weights(self): return []

    def get_weight_gradients(self): return []


################################################################################
## Intermediate Activations To Put Between Layers

class LeakyReLU(Activation):

    ## TODO: Implement for default intermediate activation.

    def __init__(self, alpha: float = 0.3, **kwargs) -> None:
        super().__init__(**kwargs)
        self.alpha = alpha

    def forward(self, x) -> Tensor:
        """Leaky ReLu forward propagation!"""
        # x > 0 --> x; x<=0, alpha*x
        return Tensor(np.where(x>0, x, self.alpha*x))

    def get_input_gradients(self) -> list[Tensor]:
        """
        Leaky ReLu backpropagation!
        To see what methods/variables you have access to, refer to the cheat sheet.
        Hint: Make sure not to mutate any instance variables. Return a new list[tensor(s)]
        """
        x = self.inputs[0]
        grad = np.where(x>0, 1.0, self.alpha)
        return [Tensor(grad)]

    def compose_input_gradients(self, J):
        return self.get_input_gradients()[0] * J

class ReLU(LeakyReLU):
    ## GIVEN: Just shows that relu is a degenerate case of the LeakyReLU
    def __init__(self, **kwargs) -> None:
        super().__init__(alpha=0, **kwargs)


################################################################################
## Output Activations For Probability-Space Outputs

class Sigmoid(Activation):
    
    ## TODO: Implement for default output activation to bind output to 0-1
    
    def forward(self, x) -> Tensor:
        return Tensor(1.0 / (1.0 + np.exp(-x)))

    def get_input_gradients(self) -> list[Tensor]:
        """
        To see what methods/variables you have access to, refer to the cheat sheet.
        Hint: Make sure not to mutate any instance variables. Return a new list[tensor(s)]
        """
        y = self.outputs[0]
        grad = y * (1-y)
        return [Tensor(grad)]


    def compose_input_gradients(self, J):
        return self.get_input_gradients()[0] * J


class Softmax(Activation):
    # https://eli.thegreenplace.net/2016/the-softmax-function-and-its-derivative/

    ## TODO [2470]: Implement for default output activation to bind output to 0-1

    def forward(self, x):
        """Softmax forward propagation!"""
        ## Not stable version
        ## exps = np.exp(inputs)
        ## outs = exps / np.sum(exps, axis=-1, keepdims=True)

        ## HINT: Use stable softmax, which subtracts maximum from
        ## all entries to prevent overflow/underflow issues
        shiftx = x - np.max(x, axis=1,keepdims=True)
        exps = np.exp(shiftx)
        outs = exps / np.sum(exps, axis=1, keepdims=True)
        return Tensor(outs)

    def get_input_gradients(self):
        """Softmax input gradients!"""
        s = self.outputs[0]          # (B, C)
        B, C = s.shape

        grad = np.zeros((B, C, C))

        for b in range(B):
            outer = np.outer(s[b], s[b])
            jac = -outer
            np.fill_diagonal(jac, s[b] * (1 - s[b]))
            grad[b] = jac

        return [Tensor(grad)]