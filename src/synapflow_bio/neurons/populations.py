"""Population indexing helpers for SynapFlow Bio 0.1."""

from __future__ import annotations

from dataclasses import dataclass

from synapflow_bio.core.config import BioConfig


@dataclass(frozen=True)
class PopulationLayout:
    """Contiguous global neuron ID layout: IN -> E -> I -> OUT."""

    in_start: int
    in_end: int
    e_start: int
    e_end: int
    i_start: int
    i_end: int
    out_start: int
    out_end: int

    @property
    def n_total(self) -> int:
        return self.out_end

    @property
    def n_in(self) -> int:
        return self.in_end - self.in_start

    @property
    def n_e(self) -> int:
        return self.e_end - self.e_start

    @property
    def n_i(self) -> int:
        return self.i_end - self.i_start

    @property
    def n_out(self) -> int:
        return self.out_end - self.out_start

    def is_input(self, nid: int) -> bool:
        return self.in_start <= nid < self.in_end

    def is_e(self, nid: int) -> bool:
        return self.e_start <= nid < self.e_end

    def is_i(self, nid: int) -> bool:
        return self.i_start <= nid < self.i_end

    def is_out(self, nid: int) -> bool:
        return self.out_start <= nid < self.out_end

    def population_name(self, nid: int) -> str:
        if self.is_input(nid):
            return "IN"
        if self.is_e(nid):
            return "E"
        if self.is_i(nid):
            return "I"
        if self.is_out(nid):
            return "OUT"
        raise ValueError(f"Neuron ID out of range: {nid}")

    def out_id_to_global(self, out_id: int) -> int:
        if not (0 <= out_id < self.n_out):
            raise ValueError(f"out_id out of range: {out_id}")
        return self.out_start + out_id

    def global_to_out_id(self, nid: int) -> int:
        if not self.is_out(nid):
            raise ValueError(f"Not an output neuron: {nid}")
        return nid - self.out_start

    @classmethod
    def from_config(cls, cfg: BioConfig) -> PopulationLayout:
        in_start = 0
        in_end = in_start + cfg.n_in
        e_start = in_end
        e_end = e_start + cfg.n_e
        i_start = e_end
        i_end = i_start + cfg.n_i
        out_start = i_end
        out_end = out_start + cfg.n_out
        return cls(
            in_start=in_start,
            in_end=in_end,
            e_start=e_start,
            e_end=e_end,
            i_start=i_start,
            i_end=i_end,
            out_start=out_start,
            out_end=out_end,
        )
