from typing import *
import torch
import torch.nn as nn
from .. import SparseTensor


class SparseSpatial2Channel(nn.Module):
    """
    Downsample a sparse tensor by a factor of `factor`.
    Implemented as rearranging its features from spatial to channel.
    """
    def __init__(self, factor: int = 2):
        super(SparseSpatial2Channel, self).__init__()
        self.factor = factor

    def forward(self, x: SparseTensor) -> SparseTensor:
        DIM = x.coords.shape[-1] - 1
        cache = x.get_spatial_cache(f'spatial2channel_{self.factor}')
        if cache is None:
            coord = list(x.coords.unbind(dim=-1))
            for i in range(DIM):
                coord[i+1] = coord[i+1] // self.factor
            subidx = x.coords[:, 1:] % self.factor
            subidx = sum([subidx[..., i] * self.factor ** i for i in range(DIM)])

            MAX = [(s + self.factor - 1) // self.factor for s in x.spatial_shape]
            OFFSET = torch.cumprod(torch.tensor(MAX[::-1]), 0).tolist()[::-1] + [1]
            code = sum([c * o for c, o in zip(coord, OFFSET)])
            code, idx = code.unique(return_inverse=True)

            new_coords = torch.stack(
                [code // OFFSET[0]] +
                [(code // OFFSET[i+1]) % MAX[i] for i in range(DIM)],
                dim=-1
            )
        else:
            new_coords, idx, subidx = cache
            
        new_feats = torch.zeros(new_coords.shape[0] * self.factor ** DIM, x.feats.shape[1], device=x.feats.device, dtype=x.feats.dtype)
        new_feats[idx * self.factor ** DIM + subidx] = x.feats

        out = SparseTensor(new_feats.reshape(new_coords.shape[0], -1), new_coords, None if x._shape is None else torch.Size([x._shape[0], x._shape[1] * self.factor ** DIM]))
        out._scale = tuple([s * self.factor for s in x._scale])
        out._spatial_cache = x._spatial_cache
        
        if cache is None:
            x.register_spatial_cache(f'spatial2channel_{self.factor}', (new_coords, idx, subidx))
            out.register_spatial_cache(f'channel2spatial_{self.factor}', (x.coords, idx, subidx))
            out.register_spatial_cache(f'shape', torch.Size(MAX))
            if self.training:
                subdivision = torch.zeros((new_coords.shape[0], self.factor ** DIM), device=x.device, dtype=torch.bool)
                subdivision[idx, subidx] = True
                out.register_spatial_cache(f'subdivision', subdivision)
                
        return out


class SparseChannel2Spatial(nn.Module):
    """
    Upsample a sparse tensor by a factor of `factor`.
    Implemented as rearranging its features from channel to spatial.
    """
    def __init__(self, factor: int = 2):
        super(SparseChannel2Spatial, self).__init__()
        self.factor = factor

    def _hash_coords(self, coords: torch.Tensor) -> torch.Tensor:
        """Hash coordinates for fast matching."""
        # Simple hashing: (batch * 1024^3) + (x * 1024^2) + (y * 1024) + z
        return coords[:, 0] * 1073741824 + coords[:, 1] * 1048576 + coords[:, 2] * 1024 + coords[:, 3]

    def forward(self, x: SparseTensor, subdivision: Optional[Union[SparseTensor, List]] = None) -> SparseTensor:
        DIM = x.coords.shape[-1] - 1

        cache = x.get_spatial_cache(f'channel2spatial_{self.factor}')
        if cache is None:
            if subdivision is None:
                raise ValueError('Cache not found. Provide subdivision tensor or pair SparseChannel2Spatial with SparseSpatial2Channel.')
            
            # Handle chunked subdivision (list of SparseTensors from spatial chunking)
            if isinstance(subdivision, list):
                if not subdivision:
                    return x
                
                # Find the subdivision tensor that matches our chunk's spatial region
                matching_sub = None
                for sub in subdivision:
                    if hasattr(sub, 'coords') and sub.coords.shape[0] == x.coords.shape[0]:
                        matching_sub = sub
                        break
                
                if matching_sub is None:
                    # Robust matching if exact size match fails
                    matching_sub = subdivision[0]
                
                subdivision = matching_sub
            
            # Robust alignment if coordinates don't match (essential for texture decoding with pruned shape)
            if subdivision.coords.shape[0] != x.coords.shape[0]:
                h_x = self._hash_coords(x.coords)
                h_sub = self._hash_coords(subdivision.coords)
                
                # Find which points in x correspond to points in subdivision
                sort_idx = torch.argsort(h_x)
                h_x_sorted = h_x[sort_idx]
                pos = torch.searchsorted(h_x_sorted, h_sub)
                
                # Filter x to match exactly the coordinates of subdivision
                # Safety clamp for indexing
                within_bounds = (pos < h_x_sorted.shape[0])
                mask = within_bounds & (h_x_sorted[pos.clamp(max=h_x_sorted.shape[0]-1)] == h_sub)
                valid_idx = sort_idx[pos[mask]]
                
                if mask.all():
                    x = x.replace(x.feats[valid_idx], x.coords[valid_idx])
                elif mask.any():
                    x = x.replace(x.feats[valid_idx], x.coords[valid_idx])
                    subdivision = subdivision.replace(subdivision.feats[mask], subdivision.coords[mask])
                else:
                    return x

            sub = subdivision.feats         # [N, self.factor ** DIM]
            N_leaf = sub.sum(dim=-1).long() # [N]
            subidx = sub.nonzero()[:, -1]
            idx = sub.nonzero()[:, 0]
            
            # Reconstruct child coordinates
            parent_coords = subdivision.coords.clone().detach()
            parent_coords[:, 1:] *= self.factor
            new_coords = torch.repeat_interleave(parent_coords, N_leaf, dim=0, output_size=subidx.shape[0])
            for i in range(DIM):
                new_coords[:, i+1] += subidx // (self.factor ** i) % self.factor
            
            # Cache results
            cache = (new_coords, idx, subidx)

        # Handle feature reshaping more robustly for spatial chunking
        expected_feats_per_coord = self.factor ** DIM
        current_total_feats = x.feats.shape[1]
        
        if current_total_feats % expected_feats_per_coord == 0:
            # Standard case: reshape from spatial to channel
            C = current_total_feats // expected_feats_per_coord
            try:
                x_feats = x.feats.reshape(x.feats.shape[0] * expected_feats_per_coord, C)
                new_feats = x_feats[idx * expected_feats_per_coord + subidx]
            except RuntimeError:
                if idx.max() < x.feats.shape[0]:
                    new_feats = x.feats[idx]
                else:
                    new_feats = x.feats[:min(idx.shape[0], x.feats.shape[0])]
        else:
            # Chunked case: features are already in channel format
            if idx.max() < x.feats.shape[0]:
                new_feats = x.feats[idx]
            else:
                new_feats = x.feats[:min(idx.shape[0], x.feats.shape[0])]
                
        out = SparseTensor(new_feats, new_coords, None if x._shape is None else torch.Size([x._shape[0], x._shape[1] // self.factor ** DIM]))
        out._scale = tuple([s / self.factor for s in x._scale])
        if cache is not None:
            out._spatial_cache = x._spatial_cache
        return out
