"""MENO: Global Legendre coefficients coupled to a pointwise Local network."""

import math
from prepare import ModelScaling
from mfe import MFE
import numpy as np
import torch
from torch import nn


class AdditivePositionBias(nn.Module):
    """Additive Position Bias: MLP of the fixed spectral position features."""

    def __init__(self, mode, width, frequencies, dimension):
        super().__init__()
        indices = np.indices((mode,) * dimension).reshape(dimension, -1).T.astype(np.float32)
        normalized = indices / max(mode - 1, 1)
        features = [normalized]
        for level in range(frequencies):
            omega = math.pi * 2**level
            features.extend([np.sin(omega * normalized), np.cos(omega * normalized)])
        features = np.concatenate(features, axis=1).astype(np.float32)
        self.register_buffer("fixed_features", torch.from_numpy(features))
        self.mlp = nn.Sequential(
            nn.Linear(features.shape[1], width), nn.GELU(), nn.Linear(width, width)
        )

    def forward(self):
        return self.mlp(self.fixed_features)


class MENO(nn.Module):
    """Global Transformer + Local MLP, coupled at every layer by h + W grad(h)."""

    def __init__(
        self,
        mode,
        input_channels,
        output_channels,
        dimension,
        function_channels,
        scaling: ModelScaling,
        global_width=128,
        local_width=None,
        heads=8,
        layers=4,
        feedforward=256,
        global_position_frequencies=4,
        local_fourier_frequencies=4,
        normalize_global_moments=True,
        normalize_inputs=True,
        normalize_outputs=True,
    ):
        super().__init__()
        if dimension not in (2, 3):
            raise ValueError("dimension must be 2 or 3")
        local_width = global_width if local_width is None else local_width
        self.mode, self.dimension = mode, dimension
        self.input_channels, self.output_channels = input_channels, output_channels
        self.function_channels = function_channels
        self.global_width, self.local_width = global_width, local_width
        self.layers = layers
        self.tokens = mode**dimension
        self.coefficient_scale = 1 / math.sqrt(self.tokens)
        self.local_fourier_frequencies = local_fourier_frequencies
        self.normalize_global_moments = normalize_global_moments
        self.normalize_inputs, self.normalize_outputs = normalize_inputs, normalize_outputs
        self.register_buffer(
            "_normalized_legendre_derivative",
            MFE.derivative_matrix(mode, like=torch.empty(0)),
            persistent=False,
        )
        self.scale = scaling

        self.global_lifting = nn.Linear(input_channels, global_width)
        self.additive_position_bias = AdditivePositionBias(
            mode, global_width, global_position_frequencies, dimension
        )
        self.global_blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    global_width,
                    heads,
                    feedforward,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.injection_norms = nn.ModuleList(
            [nn.LayerNorm(global_width) for _ in range(layers)]
        )
        self.injection_linears = nn.ModuleList(
            [nn.Linear(global_width, local_width) for _ in range(layers)]
        )
        self.global_projection_norm = nn.LayerNorm(global_width)
        self.global_projection = nn.Linear(global_width, output_channels)
        local_channels = (
            dimension + function_channels + 2 * dimension * local_fourier_frequencies
        )
        self.local_lifting = nn.Linear(local_channels, local_width)
        self.local_linears = nn.ModuleList(
            [nn.Linear(local_width, local_width) for _ in range(layers)]
        )
        self.local_norms = nn.ModuleList([nn.LayerNorm(local_width) for _ in range(layers)])
        self.local_projection_norm = nn.LayerNorm(local_width)
        self.local_projection = nn.Linear(local_width, output_channels)
        self.activation = nn.GELU()
        self.gradient_linear = nn.Linear(dimension * local_width, local_width, bias=False)
        nn.init.zeros_(self.gradient_linear.weight)
        for projection in (self.global_projection, self.local_projection):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def encode_global(self, moments):
        moments = moments.float()
        if self.normalize_global_moments:
            moments = (moments - self.scale.input_mean) / self.scale.input_std
        global_state = self.global_lifting(moments) + self.additive_position_bias()[None]
        hidden_moments = []
        for block, norm, head in zip(
            self.global_blocks, self.injection_norms, self.injection_linears
        ):
            global_state = block(global_state)
            hidden_moments.append(self.coefficient_scale * head(norm(global_state)))
        output_coefficients = self.coefficient_scale * self.global_projection(
            self.global_projection_norm(global_state)
        )
        return tuple(hidden_moments), output_coefficients

    def _position_concatenation(self, coordinates, functions):
        features = []
        for level in range(self.local_fourier_frequencies):
            omega = math.pi * 2**level
            features.extend([torch.sin(omega * coordinates), torch.cos(omega * coordinates)])
        position_features = torch.cat(features, -1) if features else coordinates[..., :0]
        return torch.cat([coordinates, functions, position_features], -1)

    def _injection_block(self, hidden_moments, coordinates, basis):
        """MFE Value Decode + shared Linear(MFE Derivatives Decode)."""
        coefficients = hidden_moments.float()
        derivatives = MFE.derivative_coefficients(
            coefficients, self.mode, self.dimension, self.scale.coordinate_scale,
            matrix=self._normalized_legendre_derivative.float(),
        )
        coefficients = coefficients + self.gradient_linear(derivatives)
        return MFE.decode(coordinates, coefficients.float(), self.mode, basis=basis)

    def decode_local(self, state, coordinates, functions):
        """Decode one query chunk from a Global state computed once per case."""
        hidden_moments, output_coefficients = state
        coordinates, functions = coordinates.float(), functions.float()
        basis = MFE.basis(coordinates, self.mode)
        if self.normalize_inputs:
            functions = (functions - self.scale.function_mean) / self.scale.function_std
        local_state = self.local_lifting(self._position_concatenation(coordinates, functions))
        for linear, norm, coefficients in zip(
            self.local_linears, self.local_norms, hidden_moments
        ):
            injection = self._injection_block(coefficients, coordinates, basis)
            local_state = self.activation(linear(norm(local_state)) + injection)
        global_prediction = MFE.decode(coordinates, output_coefficients.float(), self.mode, basis=basis)
        local_prediction = self.local_projection(self.local_projection_norm(local_state))
        return global_prediction + local_prediction, global_prediction, local_prediction

    def forward(self, moments, coordinates, functions, chunk_size=16384):
        state = self.encode_global(moments)
        chunk_size = chunk_size or coordinates.shape[1]
        chunks = [
            self.decode_local(
                state,
                coordinates[:, start : start + chunk_size],
                functions[:, start : start + chunk_size],
            )
            for start in range(0, coordinates.shape[1], chunk_size)
        ]
        return tuple(torch.cat(values, dim=1) for values in zip(*chunks))

    def denormalize_targets(self, target):
        return (
            target * self.scale.target_std + self.scale.target_mean
            if self.normalize_outputs
            else target
        )
