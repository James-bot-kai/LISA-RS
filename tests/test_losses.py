import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from model.segmentation_losses import dice_loss, sigmoid_ce_loss
else:
    dice_loss = sigmoid_ce_loss = None


@unittest.skipIf(torch is None, "PyTorch is not installed in the lightweight test environment")
class SegmentationLossTest(unittest.TestCase):
    def test_ignored_pixel_does_not_change_bce(self):
        targets = torch.tensor([[[1.0, -1.0]]])
        first = sigmoid_ce_loss(torch.tensor([[[0.0, -20.0]]]), targets, 1)
        second = sigmoid_ce_loss(torch.tensor([[[0.0, 20.0]]]), targets, 1)
        self.assertTrue(torch.allclose(first, second))

    def test_ignored_pixel_does_not_change_dice(self):
        targets = torch.tensor([[[1.0, -1.0]]])
        first = dice_loss(torch.tensor([[[0.0, -20.0]]]), targets, 1)
        second = dice_loss(torch.tensor([[[0.0, 20.0]]]), targets, 1)
        self.assertTrue(torch.allclose(first, second))

    def test_fully_ignored_mask_has_zero_loss(self):
        targets = torch.full((1, 2, 2), -1.0)
        logits = torch.randn_like(targets)
        self.assertEqual(sigmoid_ce_loss(logits, targets, 1).item(), 0.0)
        self.assertEqual(dice_loss(logits, targets, 1).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
