"""Model Neural Network (MLP) sederhana untuk prediksi probabilitas gagal bayar."""
import torch.nn as nn


class CreditMLP(nn.Module):
    """MLP polos: 23 fitur terstandardisasi -> 64 -> 32 -> 1 (logit).

    Semua fitur (termasuk jenis_kelamin, pendidikan, status_pernikahan)
    diolah sebagai angka lalu distandarisasi (Z-score).
    """

    def __init__(self, jumlah_fitur):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(jumlah_fitur, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)
