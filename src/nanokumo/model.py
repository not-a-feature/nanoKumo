import hashlib
from math import log
from pathlib import Path
from typing import Literal, Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_SDPA_MAX_BATCH = 65_535


def _zero_init(linear: nn.Linear) -> None:
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)


def _mlp(width: int, hidden: int, out: int, norm: bool = True, zero: bool = False) -> nn.Sequential:
    """GELU MLP behind an optional RMSNorm; `zero` starts its output at zero."""
    mlp = nn.Sequential(
        *([nn.RMSNorm(width)] if norm else []),
        nn.Linear(width, hidden),
        nn.GELU(),
        nn.Linear(hidden, out),
    )
    if zero:
        _zero_init(mlp[-1])
    return mlp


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


def _group(x: Tensor) -> Tensor:
    """Stack each column with the columns 1 and 3 to its right, wrapping around: [..., C, 3]."""
    return torch.stack([x.roll(-shift, dims=-1) for shift in (0, 1, 3)], dim=-1)


def _sdpa(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    # Fused SDPA kernels expect one batch axis and cap CUDA grid size at 65,535.
    chunks = zip(*(x.flatten(0, -4).split(_SDPA_MAX_BATCH) for x in (q, k, v)), strict=True)
    updates = [F.scaled_dot_product_attention(*chunk) for chunk in chunks]
    update = updates[0] if len(updates) == 1 else torch.cat(updates)  # cat copies even one chunk
    return update.reshape(q.shape)


class AttentionBlock(nn.Module):
    def __init__(
        self,
        width: int,
        num_heads: int,
        scaling: Literal["none", "log", "gated"] = "none",
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scaling = scaling
        self.norm = nn.RMSNorm(width)
        self.query_proj = nn.Linear(width, width)
        self.kv_proj = nn.Linear(width, 2 * width)
        self.out_proj = nn.Linear(width, width)
        self.ff = _mlp(width, 2 * width, width, zero=True)
        self.source_norm = nn.RMSNorm(width)
        _zero_init(self.out_proj)
        if scaling != "none":
            self.head_scale = nn.Parameter(torch.full((num_heads, 1, 1), 0.43))
        if scaling == "gated":
            head_width = width // num_heads
            self.gate = _mlp(head_width, 64, head_width, norm=False, zero=True)

    def forward(
        self, query: Tensor, source: Tensor, rotary: tuple[Tensor, Tensor] | None = None
    ) -> Tensor:
        q = self.query_proj(self.norm(query))
        k, v = self.kv_proj(self.source_norm(source)).chunk(2, dim=-1)
        q, k, v = (x.unflatten(-1, (self.num_heads, -1)).transpose(-2, -3) for x in (q, k, v))
        if rotary:
            q, k = rotate(q, rotary), rotate(k, rotary)
        q, k = (F.rms_norm(x, x.shape[-1:], eps=1e-6) for x in (q, k))
        if self.scaling == "gated":
            q = q * (1 + self.gate(q).tanh())
        if self.scaling != "none":
            q = q * (self.head_scale.to(q.dtype) * log(source.size(-2)))
        update = _sdpa(q, k, v)
        query = query + self.out_proj(update.transpose(-2, -3).flatten(-2))
        return query + self.ff(query)


class NanoKumo(nn.Module):
    """Kumo-style classifier on dense batches of numerical tables."""

    @classmethod
    def from_checkpoint(cls, model: str | Path = "m", device: str | torch.device = "cpu") -> Self:
        """Load a training checkpoint from a file path or preset name in evaluation mode."""
        path = resolve_checkpoint(model)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model_kwargs = dict(checkpoint["model_kwargs"])
        if "heads" in model_kwargs:
            model_kwargs["num_heads"] = model_kwargs.pop("heads")
        state = checkpoint["model"]
        legacy_cells = "cell_project.weight" in state
        if legacy_cells:
            model_kwargs["frequencies"] = state["frequencies"].size(-1)
        net = cls(**model_kwargs, _legacy_cell_embedding=legacy_cells)
        # Older checkpoints use these names for the attention projections.
        legacy = {".query.": ".query_proj.", ".key_value.": ".kv_proj.", ".output.": ".out_proj."}
        for old, new in legacy.items():
            state = {name.replace(old, new): value for name, value in state.items()}
        net.load_state_dict(state)
        return net.to(device).eval()

    def __init__(
        self,
        num_classes: int = 3,
        width: int = 32,
        num_heads: int = 4,
        table_layers: int = 2,
        icl_layers: int = 2,
        inducing_points: int = 16,
        frequencies: int = 32,
        num_readouts: int = 4,
        icl_width: int | None = None,
        icl_heads: int | None = None,
        *,
        _legacy_cell_embedding: bool = False,
    ) -> None:
        super().__init__()
        assert num_classes >= 2, "At least two output classes are required"
        assert (
            width > 0 and num_heads > 0 and width % (2 * num_heads) == 0
        ), "Each encoder head must have a positive even width"
        assert min(table_layers, icl_layers, inducing_points, frequencies, num_readouts) > 0
        row_width = num_readouts * width
        icl_width = row_width if icl_width is None else icl_width
        icl_heads = num_heads if icl_heads is None else icl_heads
        assert (
            icl_width > 0 and icl_heads > 0 and icl_width % icl_heads == 0
        ), "icl_width must be a positive multiple of icl_heads"
        self.num_classes = num_classes
        self.head_width = width // num_heads
        self.icl_width = icl_width

        # Cell embedding: circular Fourier features, missingness, and support labels.
        self._legacy_cell_embedding = _legacy_cell_embedding
        if _legacy_cell_embedding:
            self.frequencies = nn.Parameter(torch.randn(3, frequencies))
            self.cell_project = nn.Linear(2 * frequencies, width)
        else:
            self.num_frequencies = nn.Parameter(torch.randn(3, frequencies))
            self.cat_frequencies = nn.Parameter(torch.randn(3, frequencies))
            self.num_project = nn.Linear(2 * frequencies, width)
            self.cat_project = nn.Linear(2 * frequencies, width)
        self.missing_project = nn.Linear(3, width, bias=False)
        self.cell_label = nn.Embedding(num_classes, width)

        # Table encoder: interleaved induced column attention and rotary within-row mixing.
        self.inducing = nn.Parameter(torch.randn(table_layers, inducing_points, width) * 0.02)
        self.readouts = nn.Parameter(torch.randn(num_readouts, width) * 0.02)
        self.column_read = nn.ModuleList(
            AttentionBlock(width, num_heads, "log") for _ in range(table_layers)
        )
        self.column_write = nn.ModuleList(
            AttentionBlock(width, num_heads) for _ in range(table_layers)
        )
        self.row_mix = nn.ModuleList(
            AttentionBlock(width, num_heads, "gated") for _ in range(table_layers)
        )

        # In-context learning: readout projection, support-only attention, and prediction head.
        self.row_norm = nn.RMSNorm(width)
        self.row_project: nn.Module = (
            nn.Linear(row_width, icl_width) if icl_width != row_width else nn.Identity()
        )
        self.row_label = nn.Embedding(num_classes, icl_width)
        self.icl = nn.ModuleList(
            AttentionBlock(icl_width, icl_heads, "log") for _ in range(icl_layers)
        )
        self.head = _mlp(icl_width, 2 * icl_width, num_classes)

    def _embed_cells(
        self, x: Tensor, y_support: Tensor, categorical: Tensor | None = None
    ) -> Tensor:
        support = y_support.size(1)
        missing = x.isnan()
        mean = x[:, :support].float().nanmean(dim=1, keepdim=True).nan_to_num(0.0)
        if self._legacy_cell_embedding:
            values = torch.where(missing, mean.to(x.dtype), x)
            angles = _group(values)[..., None].float() * self.frequencies.float()
            fourier = torch.cat((angles.sin(), angles.cos()), dim=-1).to(x.dtype)
            cells = self.cell_project(fourier).sum(dim=-2)
        else:
            columns = x.size(-1)
            if categorical is None:
                categorical = torch.zeros((1, columns), dtype=torch.bool, device=x.device)
            is_cat = _group(categorical.reshape(-1, columns))[:, None]
            values = torch.where(missing, mean, x.float())
            freq = torch.where(
                is_cat[..., None], self.cat_frequencies.float(), self.num_frequencies.float()
            )
            angles = _group(values)[..., None] * freq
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
        cells = cells + self.missing_project(_group(missing).to(cells.dtype))
        cells[:, :support] += self.cell_label(y_support).to(cells.dtype).unsqueeze(-2)
        return cells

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
        support = y_support.shape[1]
        encoded = self.row_project(self.row_norm(readouts).to(readouts.dtype).flatten(-2))
        encoded[:, :support] += self.row_label(y_support).to(encoded.dtype)
        for block in self.icl[:-1]:
            encoded = block(encoded, encoded[:, :support])
        encoded = self.icl[-1](encoded[:, support:], encoded[:, :support])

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
        assert x.device == self.cell_label.weight.device, "Features must be on the same device as the model"
        assert y_support.ndim == 2 and y_support.shape[0] == batch
        assert y_support.device == x.device, "Support labels must be on the same device as x"
        assert y_support.dtype == torch.long, "Expected integer support labels of dtype long"
        support = y_support.shape[1]
        assert batch > 0 and columns > 0 and 0 < support < rows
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
        # Downloads to a temporary file and moves it into place only if its hash matches.
        # Unlike urlopen(timeout=60), it sets no timeout: a stalled connection hangs.
        url = CHECKPOINT_URL.format(filename=filename)
        torch.hub.download_url_to_file(url, str(cached), hash_prefix=expected_sha256)
    digest = _sha256(cached)
    if digest != expected_sha256:
        raise ValueError(
            f"Cached checkpoint {cached} SHA-256 mismatch: expected {expected_sha256}, got {digest}"
        )
    return cached
