import dspy
from agent.dspy_signatures import NL2SQLSignature

class NL2SQLModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predictor = dspy.Predict(NL2SQLSignature)

    def forward(self, question, constraints):
        out = self.predictor(question=question, constraints=constraints)
        return out.sql
