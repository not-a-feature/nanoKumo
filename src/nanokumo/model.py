import hashlib
from math import log
from pathlib import Path
import shutil
import tempfile
from typing import Literal, Self
import urllib.request

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_SDPA_MAX_BATCH = 65_535


def _zero_init(linear: nn.Linear) -> None:
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)


def _rotary_table(
    length: int, head_width: int, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    frequency = 100_000 ** (-torch.arange(0, head_width, 2, device=device) / head_width)
    angles = torch.arange(length, device=device)[:, None] * frequency
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate(x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
    cosine, sine = (component[: x.size(-2)] for component in rotary)
    left, right = x.chunk(2, dim=-1)
    return torch.cat((left * cosine - right * sine, left * sine + right * cosine), dim=-1)


def _sdpa(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    # Fused SDPA kernels expect one batch axis and cap CUDA grid size at 65,535.
    qb, kb, vb = (x.flatten(0, -4) for x in (q, k, v))
    if qb.shape[0] <= _SDPA_MAX_BATCH:
        update = F.scaled_dot_product_attention(qb, kb, vb)
    else:
        chunks = zip(
            qb.split(_SDPA_MAX_BATCH),
            kb.split(_SDPA_MAX_BATCH),
            vb.split(_SDPA_MAX_BATCH),
            strict=True,
        )
        update = torch.cat(
            [F.scaled_dot_product_attention(qc, kc, vc) for qc, kc, vc in chunks],
            dim=0,
        )
    return update.reshape(q.shape)


class AttentionBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        scaling: Literal["none", "log", "gated"] = "none",
    ) -> None:
        super().__init__()
        self.heads = heads
        self.scaling = scaling
        self.norm = nn.RMSNorm(width)
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.RMSNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        self.source_norm = nn.RMSNorm(width)
        _zero_init(self.output)
        _zero_init(self.ff[-1])
        if scaling != "none":
            self.head_scale = nn.Parameter(torch.full((heads, 1, 1), 0.43))
        if scaling == "gated":
            head_width = width // heads
            self.gate = nn.Sequential(
                nn.Linear(head_width, 64),
                nn.GELU(),
                nn.Linear(64, head_width),
            )
            _zero_init(self.gate[-1])

    def forward(
        self, query: Tensor, source: Tensor, rotary: tuple[Tensor, Tensor] | None = None
    ) -> Tensor:
        q = self.query(self.norm(query))
        k, v = self.key_value(self.source_norm(source)).chunk(2, dim=-1)
        q, k, v = (x.unflatten(-1, (self.heads, -1)).transpose(-2, -3) for x in (q, k, v))
        if rotary:
            q, k = rotate(q, rotary), rotate(k, rotary)
        q = F.rms_norm(q, (q.size(-1),), eps=1e-6)
        k = F.rms_norm(k, (k.size(-1),), eps=1e-6)
        if self.scaling == "gated":
            q = q * (1 + self.gate(q).tanh())
        if self.scaling != "none":
            q = q * (self.head_scale.to(q.dtype) * log(source.size(-2)))
        update = _sdpa(q, k, v)
        query = query + self.output(update.transpose(-2, -3).flatten(-2))
        return query + self.ff(query)


class NanoKumo(nn.Module):
    """Kumo-style classifier on dense batches of numerical tables."""

    @classmethod
    def from_checkpoint(cls, model: str | Path = "m", device: str | torch.device = "cpu") -> Self:
        """Load a training checkpoint from a file path or preset name in evaluation mode."""
        path = resolve_checkpoint(model)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        net = cls(**checkpoint["model_kwargs"])
        net.load_state_dict(checkpoint["model"])
        return net.to(device).eval()

    def __init__(
        self,
        num_classes: int = 3,
        width: int = 32,
        heads: int = 4,
        table_layers: int = 2,
        icl_layers: int = 2,
        inducing_points: int = 16,
        frequencies: int = 32,
        num_readouts: int = 4,
        icl_width: int | None = None,
        icl_heads: int | None = None,
    ) -> None:
        super().__init__()
        assert num_classes >= 2, "At least two output classes are required"
        assert (
            width > 0 and heads > 0 and width % (2 * heads) == 0
        ), "Each encoder head must have a positive even width"
        assert min(table_layers, icl_layers, inducing_points, frequencies, num_readouts) > 0
        row_width = num_readouts * width
        icl_width = row_width if icl_width is None else icl_width
        icl_heads = heads if icl_heads is None else icl_heads
        assert (
            icl_width > 0 and icl_heads > 0 and icl_width % icl_heads == 0
        ), "icl_width must be a positive multiple of icl_heads"
        self.num_classes = num_classes
        self.head_width = width // heads
        self.icl_width = icl_width

        # Stage 1: dual num/cat circular Fourier cell embedding + missingness + support cell labels.
        self.num_frequencies = nn.Parameter(torch.randn(3, frequencies))
        self.cat_frequencies = nn.Parameter(torch.randn(3, frequencies))
        self.num_project = nn.Linear(2 * frequencies, width)
        self.cat_project = nn.Linear(2 * frequencies, width)
        self.missing_project = nn.Linear(3, width, bias=False)
        self.cell_label = nn.Embedding(num_classes, width)

        # Stage 2: interleaved induced column attention and rotary within-row mixing.
        self.inducing = nn.Parameter(torch.randn(table_layers, inducing_points, width) * 0.02)
        self.readouts = nn.Parameter(torch.randn(num_readouts, width) * 0.02)
        self.column_read = nn.ModuleList(
            AttentionBlock(width, heads, "log") for _ in range(table_layers)
        )
        self.column_write = nn.ModuleList(AttentionBlock(width, heads) for _ in range(table_layers))
        self.row_mix = nn.ModuleList(
            AttentionBlock(width, heads, "gated") for _ in range(table_layers)
        )

        # Stage 3: readout projection, support-only row ICL, and prediction head.
        self.row_norm = nn.RMSNorm(width)
        self.row_project: nn.Module = (
            nn.Linear(row_width, icl_width) if icl_width != row_width else nn.Identity()
        )
        self.row_label = nn.Embedding(num_classes, icl_width)
        self.icl = nn.ModuleList(
            AttentionBlock(icl_width, icl_heads, "log") for _ in range(icl_layers)
        )
        self.head = nn.Sequential(
            nn.RMSNorm(icl_width),
            nn.Linear(icl_width, 2 * icl_width),
            nn.GELU(),
            nn.Linear(2 * icl_width, num_classes),
        )

    def _embed_cells(
        self, x: Tensor, y_support: Tensor, categorical: Tensor | None = None
    ) -> Tensor:
        batch, rows, columns = x.shape
        support = y_support.shape[1]
        missing = x.isnan()
        observed = (~missing[:, :support]).sum(dim=1, keepdim=True)
        total = (
            x[:, :support]
            .masked_fill(missing[:, :support], 0)
            .sum(dim=1, keepdim=True, dtype=torch.float32)
        )
        mean = total / observed.clamp_min(1)
        values = torch.where(missing, mean, x.float())

        indices = (
            torch.arange(columns, device=x.device)[:, None]
            + x.new_tensor([0, 1, 3], dtype=torch.long)
        ) % columns
        if categorical is None:
            is_cat = torch.zeros((batch, 1, columns, 3), dtype=torch.bool, device=x.device)
        elif categorical.ndim == 1:
            is_cat = categorical[indices][None, None].expand(batch, 1, columns, 3)
        else:
            is_cat = categorical[:, indices][:, None]

        freq = torch.where(
            is_cat[..., None], self.cat_frequencies.float(), self.num_frequencies.float()
        )
        angles = values[..., indices, None] * freq
        fourier = torch.cat((angles.sin(), angles.cos()), dim=-1).to(x.dtype)
        num_sum = fourier.masked_fill(is_cat[..., None], 0).sum(dim=-2)
        cat_sum = fourier.masked_fill(~is_cat[..., None], 0).sum(dim=-2)
        cells = F.linear(num_sum, self.num_project.weight) + F.linear(
            cat_sum, self.cat_project.weight
        )
        cat_count = is_cat.sum(dim=-1, keepdim=True).to(cells.dtype)
        cells = (
            cells
            + (3.0 - cat_count) * self.num_project.bias.to(cells.dtype)
            + cat_count * self.cat_project.bias.to(cells.dtype)
        )
        cells = cells + self.missing_project(missing[..., indices].to(cells.dtype))
        cell_labels = F.pad(self.cell_label(y_support).to(cells.dtype), (0, 0, 0, rows - support))
        return cells + cell_labels.unsqueeze(-2)

    def _encode_table(self, cells: Tensor, support: int) -> Tensor:
        batch, rows, columns, _ = cells.shape
        num_readouts = self.readouts.size(0)
        readouts = self.readouts.to(cells.dtype).expand(batch, rows, -1, -1)
        rotary = _rotary_table(columns + num_readouts, self.head_width, cells.device, cells.dtype)
        for inducing, read, write, row in zip(
            self.inducing,
            self.column_read,
            self.column_write,
            self.row_mix,
            strict=True,
        ):
            by_column = cells.transpose(1, 2)
            summary = read(
                inducing.to(cells.dtype).expand(batch, columns, -1, -1),
                by_column[:, :, :support],
            )
            cells = write(by_column, summary).transpose(1, 2)
            tokens = torch.cat((readouts, cells), dim=-2)
            if row is self.row_mix[-1]:
                readouts = row(readouts, tokens, rotary)
            else:
                readouts, cells = row(tokens, tokens, rotary).split((num_readouts, columns), dim=-2)
        return readouts

    def _run_icl(self, readouts: Tensor, y_support: Tensor) -> Tensor:
        rows, support = readouts.shape[1], y_support.shape[1]
        encoded = self.row_project(self.row_norm(readouts).to(readouts.dtype).flatten(-2))
        encoded = encoded + F.pad(
            self.row_label(y_support).to(encoded.dtype), (0, 0, 0, rows - support)
        )
        for index, block in enumerate(self.icl):
            context = encoded[:, :support]
            query = encoded[:, support:] if index == len(self.icl) - 1 else encoded
            encoded = block(query, context)

        present = F.one_hot(y_support, num_classes=self.num_classes).any(dim=1)
        return self.head(encoded).masked_fill(~present[:, None, :], -torch.inf)

    def forward(
        self, x: Tensor, y_support: Tensor, categorical: Tensor | None = None
    ) -> Tensor:
        """Map features [B, S+Q, C] and support labels [B, S] to logits [B, Q, K].

        `x` must be a floating-point tensor matching the model dtype (or active autocast dtype, such as `bfloat16`).
        `categorical` is an optional boolean mask of shape [C] or [B, C] marking categorical columns.
        """
        assert x.ndim == 3 and x.is_floating_point(), "Expected floating [B, S+Q, C] features"
        batch, rows, columns = x.shape
        assert x.device == self.num_frequencies.device, "Features must be on the same device as the model"
        assert y_support.ndim == 2 and y_support.shape[0] == batch
        assert y_support.device == x.device, "Support labels must be on the same device as x"
        assert y_support.dtype == torch.long, "Expected integer support labels of dtype long"
        support = y_support.shape[1]
        assert batch > 0 and columns > 0 and 0 < support < rows
        assert (
            (0 <= y_support) & (y_support < self.num_classes)
        ).all(), "Support labels out of range"
        assert not torch.isinf(x).any(), "Features may contain NaNs but must not contain infinities"
        if categorical is not None:
            assert categorical.dtype == torch.bool, "categorical mask must have dtype bool"
            assert categorical.device == x.device, "categorical mask must be on the same device as x"
            assert categorical.shape in ((columns,), (batch, columns)), (
                f"Expected categorical mask of shape ({columns},) or ({batch}, {columns}), got {tuple(categorical.shape)}"
            )

        cells = self._embed_cells(x, y_support, categorical)
        readouts = self._encode_table(cells, support)
        return self._run_icl(readouts, y_support)


# --------------------------------------------------


CHECKPOINT_RELEASE = "v0.1.0"
CHECKPOINT_URL = (
    "https://github.com/not-a-feature/nanoKumo/releases/download/"
    f"{CHECKPOINT_RELEASE}/{{filename}}"
)
CACHE_DIR = Path.home() / ".nanokumo" / "models"
CHECKPOINTS = {
    "s": (
        "nanokumo-s.pt",
        "bb17ab1949d21620b78747b18c342c60e2f02031ce062ba1351efa85be67a6cc",
    ),
    "m": (
        "nanokumo-m.pt",
        "15f7ed403d0198ce307cbac802e5ca613b020477bbea9a1d96141e2d40a095f5",
    ),
}


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_checkpoint(model: str | Path, cache_dir: Path = CACHE_DIR) -> Path:
    """Resolve a local path or named release preset ('s', 'm') with SHA-256 verification."""
    if not (isinstance(model, str) and model in CHECKPOINTS):
        path = Path(model)
        assert path.is_file(), f"Unknown model or missing checkpoint: {model}"
        return path
    filename, expected_sha256 = CHECKPOINTS[model]
    cached = cache_dir / CHECKPOINT_RELEASE / filename
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        with (
            urllib.request.urlopen(CHECKPOINT_URL.format(filename=filename), timeout=60) as src,
            tempfile.NamedTemporaryFile(
                dir=cached.parent, prefix=f"{filename}.", suffix=".tmp", delete=False
            ) as dst,
        ):
            shutil.copyfileobj(src, dst)
            tmp_path = Path(dst.name)
        digest = _sha256(tmp_path)
        if digest != expected_sha256:
            tmp_path.unlink()
            raise ValueError(
                f"Downloaded {filename} SHA-256 mismatch: expected {expected_sha256}, got {digest}"
            )
        tmp_path.replace(cached)
        return cached
    digest = _sha256(cached)
    if digest != expected_sha256:
        raise ValueError(
            f"Cached checkpoint {cached} SHA-256 mismatch: expected {expected_sha256}, got {digest}"
        )
    return cached
