import unittest

import torch

from rf_signal_classification.model import RaCoMAdvanced, TFDACALite


class ModelTest(unittest.TestCase):
    def test_parameter_counts_match_reference_architecture(self) -> None:
        self.assertEqual(RaCoMAdvanced(activation="relu").num_parameters, 94_716)
        self.assertEqual(RaCoMAdvanced(activation="aconc").num_parameters, 98_460)

    def test_output_shape(self) -> None:
        model = RaCoMAdvanced().eval()
        with torch.inference_mode():
            output = model(torch.randn(2, 3, 224, 224))
        self.assertEqual(tuple(output.shape), (2, 12))

    def test_attention_preserves_shape(self) -> None:
        attention = TFDACALite(24)
        sample = torch.randn(2, 24, 19, 23)
        self.assertEqual(tuple(attention(sample).shape), tuple(sample.shape))


if __name__ == "__main__":
    unittest.main()

