"""Legendre projection, synthesis and physical derivatives for NumPy and Torch."""

from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor

from prepare import CaseStore
import numpy as np
import torch


class MFE:
    """Shared MFE math; quadrature and dataset preparation use NumPy."""

    @classmethod
    def legendre(cls, values, mode):
        """Evaluate orthonormal Legendre polynomials on reference coordinates."""
        if isinstance(values, np.ndarray):
            return np.polynomial.legendre.legvander(np.asarray(values, np.float64), mode - 1) * np.sqrt((2 * np.arange(mode) + 1) / 2)
        else:
            polynomials = [torch.ones_like(values)]
            if mode > 1:
                polynomials.append(values)
            for n in range(2, mode):
                polynomials.append(((2 * n - 1) * values * polynomials[-1] - (n - 1) * polynomials[-2]) / n)
            degrees = torch.arange(mode, device=values.device, dtype=values.dtype)
            return torch.stack(polynomials, -1) * torch.sqrt((2 * degrees + 1) / 2)

    @classmethod
    def basis(cls, coordinates, mode):
        """Map normalized [..., Q, D] points to [..., Q, mode**D] C-order tokens."""
        if isinstance(coordinates, np.ndarray):
            dimension = coordinates.shape[-1]
            values = [cls.legendre(coordinates[..., axis], mode) for axis in range(dimension)]
            if dimension == 2:
                equation = "...i,...j->...ij"
            else:
                equation = "...i,...j,...k->...ijk"
            return np.einsum(equation, *values).reshape(*coordinates.shape[:-1], mode**dimension)
        else:
            dimension = coordinates.shape[-1]
            values = [cls.legendre(coordinates[..., axis], mode) for axis in range(dimension)]
            if dimension == 2:
                equation = "...i,...j->...ij"
            else:
                equation = "...i,...j,...k->...ijk"
            return torch.einsum(equation, *values).reshape(*coordinates.shape[:-1], mode**dimension)

    @classmethod
    def encode(cls, coordinates, weights, values, mode, transform, chunk_size=8192):
        """Integrate point fields with physical weights; return C-order token channels."""
        dimension = coordinates.shape[1]
        moments = np.zeros((*((mode,) * dimension), values.shape[1]), np.float64)
        if dimension == 2:
            equation = "qi,qj,qc->ijc"
        else:
            equation = "qi,qj,qk,qc->ijkc"
        for start in range(0, len(coordinates), chunk_size):
            stop = start + chunk_size
            points = transform.normalize(coordinates[start:stop])
            basis = [cls.legendre(points[:, axis], mode) for axis in range(dimension)]
            weighted = np.asarray(values[start:stop], np.float64) * np.asarray(weights[start:stop], np.float64)[:, None]
            moments += np.einsum(equation, *basis, weighted, optimize=True)
        return moments.reshape(mode**dimension, -1).astype(np.float32)

    @classmethod
    def decode(cls, coordinates, coefficients, mode, chunk_size=8192, *, basis=None):
        """Decode [..., K, C] on normalized points; optionally reuse MFE.basis().

        NumPy accumulates in float64 and returns float32. Torch keeps its dtype,
        device and autograd graph. Without a supplied basis, queries are chunked.
        """
        if isinstance(coordinates, np.ndarray):
            dimension = coordinates.shape[-1]
            coefficients = np.asarray(coefficients, np.float64)
            if basis is not None:
                return np.matmul(basis, coefficients).astype(np.float32)
            grid = coefficients.reshape(*coefficients.shape[:-2], *((mode,) * dimension), coefficients.shape[-1])
            if dimension == 2:
                equation = "...qi,...qj,...ijc->...qc"
            else:
                equation = "...qi,...qj,...qk,...ijkc->...qc"
            shape = (*np.broadcast_shapes(coordinates.shape[:-2], coefficients.shape[:-2]), coordinates.shape[-2], coefficients.shape[-1])
            result = np.empty(shape, np.float32)
            for start in range(0, coordinates.shape[-2], chunk_size):
                stop = start + chunk_size
                values = [cls.legendre(coordinates[..., start:stop, axis], mode) for axis in range(dimension)]
                result[..., start:stop, :] = np.einsum(equation, *values, grid, optimize=True)
            return result
        else:
            dimension = coordinates.shape[-1]
            if basis is not None:
                return torch.matmul(basis, coefficients)
            grid = coefficients.reshape(*coefficients.shape[:-2], *((mode,) * dimension), coefficients.shape[-1])
            if dimension == 2:
                equation = "...qi,...qj,...ijc->...qc"
            else:
                equation = "...qi,...qj,...qk,...ijkc->...qc"
            shape = (*torch.broadcast_shapes(coordinates.shape[:-2], coefficients.shape[:-2]), coordinates.shape[-2], coefficients.shape[-1])
            result = []
            for start in range(0, coordinates.shape[-2], chunk_size):
                stop = start + chunk_size
                values = [cls.legendre(coordinates[..., start:stop, axis], mode) for axis in range(dimension)]
                result.append(torch.einsum(equation, *values, grid))
            if result:
                return torch.cat(result, dim=-2)
            else:
                return coefficients.new_empty(shape)

    @classmethod
    def derivative_matrix(cls, mode, like=None):
        """Exact Legendre derivative: rows are output modes, columns source modes."""
        if like is None or isinstance(like, np.ndarray):
            degrees = np.arange(mode, dtype=np.float64)
            row, column = degrees[:, None], degrees[None, :]
            values = np.sqrt((2 * row + 1) * (2 * column + 1))
            return np.where((column > row) & ((column - row) % 2 == 1), values, 0)
        else:
            degrees = torch.arange(mode, device=like.device, dtype=like.dtype)
            row, column = degrees[:, None], degrees[None, :]
            values = torch.sqrt((2 * row + 1) * (2 * column + 1))
            return torch.where((column > row) & ((column - row) % 2 == 1), values, 0)

    @classmethod
    def derivative_coefficients(cls, coefficients, mode, dimension, coordinate_scale=None, *, matrix=None):
        """Return [..., K, D*C] coefficients, ordered [dx channels, dy, (dz)].

        coordinate_scale is the physical half-span [..., D]; omit it for reference
        derivatives. A cached derivative matrix can be supplied by the model.
        """
        if isinstance(coefficients, np.ndarray):
            coefficients = np.asarray(coefficients, np.float64)
            if coordinate_scale is None:
                scales = np.ones(dimension)
            else:
                scales = np.asarray(coordinate_scale, np.float64)
            if matrix is None:
                matrix = cls.derivative_matrix(mode, like=coefficients)
            shape = coefficients.shape
            grid = coefficients.reshape(*shape[:-2], *((mode,) * dimension), shape[-1])
            gradients = []
            for axis in range(dimension):
                grid_axis = coefficients.ndim - 2 + axis
                moved = np.moveaxis(grid, grid_axis, -2)
                derivative = np.einsum("ks,...sw->...kw", matrix, moved)
                derivative = np.moveaxis(derivative, -2, grid_axis)
                gradients.append(derivative.reshape(shape) / scales[..., axis, None, None])
            return np.concatenate(gradients, axis=-1)
        else:
            if coordinate_scale is None:
                scales = coefficients.new_ones(dimension)
            else:
                scales = torch.as_tensor(coordinate_scale, dtype=coefficients.dtype, device=coefficients.device)
            if matrix is None:
                matrix = cls.derivative_matrix(mode, like=coefficients)
            shape = coefficients.shape
            grid = coefficients.reshape(*shape[:-2], *((mode,) * dimension), shape[-1])
            gradients = []
            for axis in range(dimension):
                grid_axis = coefficients.ndim - 2 + axis
                moved = grid.movedim(grid_axis, -2)
                derivative = torch.einsum("ks,...sw->...kw", matrix, moved)
                derivative = derivative.movedim(-2, grid_axis)
                gradients.append(derivative.reshape(shape) / scales[..., axis, None, None])
            return torch.cat(gradients, dim=-1)

    @classmethod
    def gradient(cls, coordinates, coefficients, mode, coordinate_scale=None, chunk_size=8192):
        """Decode physical gradients as [..., Q, D*C], with axis-major channels."""
        if isinstance(coordinates, np.ndarray):
            dimension = coordinates.shape[-1]
            derivatives = cls.derivative_coefficients(coefficients, mode, dimension, coordinate_scale)
            return cls.decode(coordinates, derivatives, mode, chunk_size)
        else:
            dimension = coordinates.shape[-1]
            derivatives = cls.derivative_coefficients(coefficients, mode, dimension, coordinate_scale)
            return cls.decode(coordinates, derivatives, mode, chunk_size)

    @staticmethod
    def triangles(coordinates, triangle, nodal_values):
        """Build the existing three-point rule and linearly interpolated node fields."""
        coordinates = np.asarray(coordinates, np.float64)
        vertices = coordinates[np.asarray(triangle, np.int64)]
        barycentric = np.asarray(((1/6, 1/6, 2/3), (1/6, 2/3, 1/6), (2/3, 1/6, 1/6)))
        edge1, edge2 = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
        if coordinates.shape[1] == 2:
            areas = 0.5 * np.abs(edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0])
        else:
            areas = 0.5 * np.linalg.norm(np.cross(edge1, edge2), axis=1)
        points = np.einsum("qa,tad->tqd", barycentric, vertices)
        values = np.einsum("qa,tac->tqc", barycentric, np.asarray(nodal_values, np.float64)[triangle])
        return points.reshape(-1, coordinates.shape[1]), np.repeat(areas / 3, 3), values.reshape(-1, values.shape[-1])

    @staticmethod
    def lines(coordinates, line, endpoint_values):
        """Build the existing five-point Gauss rule on physical boundary edges."""
        vertices = np.asarray(coordinates, np.float64)[line]
        gauss, weights = np.polynomial.legendre.leggauss(5)
        parameter = 0.5 * (gauss + 1)
        points = (1 - parameter)[None, :, None] * vertices[:, :1] + parameter[None, :, None] * vertices[:, 1:2]
        lengths = np.linalg.norm(vertices[:, 1] - vertices[:, 0], axis=1)
        values = (1 - parameter)[None, :, None] * endpoint_values[:, :1] + parameter[None, :, None] * endpoint_values[:, 1:2]
        physical_weights = 0.5 * lengths[:, None] * weights[None]
        return points.reshape(-1, coordinates.shape[1]), physical_weights.ravel(), values.reshape(-1, values.shape[-1])

    @staticmethod
    def append_conditions(geometry, conditions):
        """Append the projection of spatially constant per-case conditions."""
        return np.concatenate((geometry, geometry[:, :1] * np.asarray(conditions, np.float32)[None]), axis=1)

    @classmethod
    def surface(cls, case, mode, transform):
        """Project surface measure and normals, then append constant conditions."""
        values = np.column_stack((np.ones(len(case["coordinates"])), case["normals"]))
        geometry = cls.encode(case["coordinates"], case["weights"], values, mode, transform)
        return cls.append_conditions(geometry, case["conditions"])

    @staticmethod
    def _encode_job(job):
        """Read one case in its worker and return only its small coefficient array."""
        filename, case_id, mode, transform, encoder = job
        case = CaseStore.read_case(filename, case_id)
        return case_id, {"moments": encoder(case, mode, transform)}

    @classmethod
    def build(cls, data_dir, mode, transform, encoder, workers=4):
        """Encode split-referenced cases and publish the shared prepared-data metadata."""
        data_dir = Path(data_dir)
        index = CaseStore.read_index(data_dir / "raw")
        locations = {entry["id"]: entry["file"] for entry in index["cases"]}
        ids = list(dict.fromkeys(case_id for split in index["splits"].values() for case_id in split))
        jobs = [(data_dir / "raw" / locations[case_id], case_id, mode, transform, encoder) for case_id in ids]
        if workers == 1:
            CaseStore.write(data_dir / "moment", map(cls._encode_job, jobs), index["splits"])
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                CaseStore.write(data_dir / "moment", executor.map(cls._encode_job, jobs), index["splits"])
        metadata = {"mode": mode, "coordinate_transform": transform.metadata()}
        (data_dir / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return data_dir
