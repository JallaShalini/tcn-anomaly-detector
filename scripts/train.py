"""Train the TCN autoencoder model (core requirement 4).

This script loads preprocessed training windows from
``data/processed/train.npy``, builds a Temporal Convolutional Network
autoencoder in PyTorch, and trains it to reconstruct its input
sequences. The resulting model weights are saved to
``models/tcn_autoencoder.pth``.
"""

from __future__ import annotations

import argparse
import logging
import logging.config
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results"


def configure_logging() -> None:
    """Configure logging from YAML config if available.

    Falls back to a basic configuration when the file is missing.
    """

    config_path = CONFIG_DIR / "logging_config.yaml"
    if config_path.exists():
        import yaml

        with config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        logging.config.dictConfig(cfg)  # type: ignore[arg-type]
    else:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] [%(levelname)s] %(name)s - %(message)s",
        )


logger = logging.getLogger("tcn_anomaly_detector.train")


class CausalConv1d(nn.Module):
    """1D convolution with causal (left) padding.

    Ensures that the output at time step ``t`` depends only on
    inputs from ``<= t``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        import torch.nn.functional as F

        pad = (self.kernel_size - 1) * self.dilation
        x = F.pad(x, (pad, 0))
        return self.conv(x)


class TCNBlock(nn.Module):
    """Temporal Convolutional Network residual block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual_conv(x)
        out = self.relu(self.conv1(x))
        out = self.dropout(out)
        out = self.relu(self.conv2(out))
        out = self.dropout(out)
        return out + residual


class TCNEncoder(nn.Module):
    """Stack of TCN blocks mapping input channels to latent channels."""

    def __init__(
        self,
        in_channels: int,
        latent_channels: int,
        num_layers: int,
        kernel_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        channels = in_channels
        dilations = [2**i for i in range(num_layers)]

        # First stack maps to an intermediate hidden size equal to latent_channels.
        for dilation in dilations:
            layers.append(
                TCNBlock(
                    in_channels=channels,
                    out_channels=latent_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            channels = latent_channels

        # Optional 1x1 conv to obtain the final latent channels.
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TCNDecoder(nn.Module):
    """Mirror of the encoder that reconstructs the original channels."""

    def __init__(
        self,
        latent_channels: int,
        out_channels: int,
        num_layers: int,
        kernel_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        channels = latent_channels
        dilations = [2**i for i in reversed(range(num_layers))]

        for i, dilation in enumerate(dilations):
            # Last block maps back to out_channels; others keep latent_channels.
            next_channels = out_channels if i == len(dilations) - 1 else latent_channels
            layers.append(
                TCNBlock(
                    in_channels=channels,
                    out_channels=next_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            channels = next_channels

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TCNAutoencoder(nn.Module):
    """Full TCN autoencoder composed of encoder and decoder."""

    def __init__(
        self,
        in_channels: int,
        latent_channels: int,
        num_layers: int,
        kernel_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = TCNEncoder(
            in_channels=in_channels,
            latent_channels=latent_channels,
            num_layers=num_layers,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.decoder = TCNDecoder(
            latent_channels=latent_channels,
            out_channels=in_channels,
            num_layers=num_layers,
            kernel_size=kernel_size,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        return self.decoder(latent)


class WindowDataset(Dataset[torch.Tensor]):
    """Simple Dataset wrapper around windowed NumPy arrays."""

    def __init__(self, windows: np.ndarray) -> None:
        # Expect shape (N, C, T).
        self.windows = torch.from_numpy(windows.astype("float32"))

    def __len__(self) -> int:  # type: ignore[override]
        return self.windows.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:  # type: ignore[override]
        return self.windows[idx]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with environment-backed defaults."""

    env = os.getenv
    parser = argparse.ArgumentParser(
        description="Train the TCN autoencoder on preprocessed windows.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=int(env("WINDOW_SIZE", "100")),
        help="Window size used during preprocessing (for sanity checks).",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=int(env("LATENT_DIM", "64")),
        help="Number of channels in the TCN latent representation.",
    )
    parser.add_argument(
        "--tcn-layers",
        type=int,
        default=int(env("TCN_LAYERS", "4")),
        help="Number of residual TCN layers in encoder/decoder.",
    )
    parser.add_argument(
        "--tcn-kernel-size",
        type=int,
        default=int(env("TCN_KERNEL_SIZE", "3")),
        help="Kernel size for causal convolutions.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(env("BATCH_SIZE", "64")),
        help="Training batch size.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=float(env("LEARNING_RATE", "1e-3")),
        help="Learning rate for Adam optimizer.",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=int(env("NUM_EPOCHS", "20")),
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=float(env("DROPOUT", "0.1")),
        help="Dropout rate inside TCN blocks.",
    )

    return parser.parse_args()


def load_training_data() -> np.ndarray:
    """Load training windows from the processed data directory."""

    train_path = DATA_DIR / "train.npy"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {train_path}. Run scripts/preprocess_data.py first."
        )

    windows = np.load(train_path)
    if windows.ndim != 3:
        raise ValueError(
            f"Expected training windows with 3 dimensions (N, C, T), got shape {windows.shape}."
        )

    logger.info("Loaded training data from %s with shape %s", train_path, windows.shape)
    return windows


def train_model(args: argparse.Namespace) -> None:
    """Main training routine for the TCN autoencoder."""

    windows = load_training_data()
    num_windows, num_channels, window_size = windows.shape

    if window_size != args.window_size:
        logger.warning(
            "Window size from data (%d) does not match CLI/env value (%d).",
            window_size,
            args.window_size,
        )

    dataset = WindowDataset(windows)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    model = TCNAutoencoder(
        in_channels=num_channels,
        latent_channels=args.latent_dim,
        num_layers=args.tcn_layers,
        kernel_size=args.tcn_kernel_size,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    training_log_path = RESULTS_DIR / "training_log.csv"

    start_time = perf_counter()
    with training_log_path.open("w", encoding="utf-8") as log_f:
        log_f.write("epoch,loss\n")

        for epoch in range(1, args.num_epochs + 1):
            model.train()
            running_loss = 0.0
            num_batches = 0

            for batch in dataloader:
                batch = batch.to(device)
                optimizer.zero_grad()
                recon = model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                num_batches += 1

            epoch_loss = running_loss / max(1, num_batches)
            log_f.write(f"{epoch},{epoch_loss:.6f}\n")
            log_f.flush()
            logger.info("Epoch %d/%d - loss: %.6f", epoch, args.num_epochs, epoch_loss)

    elapsed = perf_counter() - start_time
    logger.info("Training completed in %.2f seconds", elapsed)

    model_path = MODELS_DIR / "tcn_autoencoder.pth"
    torch.save(model.state_dict(), model_path)
    logger.info("Saved trained model to %s", model_path)


def main() -> None:
    """Entry point for model training."""

    configure_logging()
    args = parse_args()
    logger.info("Starting training with args: %s", vars(args))
    train_model(args)


if __name__ == "__main__":
    main()
