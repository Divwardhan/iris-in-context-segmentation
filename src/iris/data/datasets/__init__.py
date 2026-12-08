from ..factory import register_dataset

# Import dataset adapters so they register themselves
from .acdc import ACDCDataset
from .amos import AMOSDataset
from .msd_pancreas import MSDPancreasDataset
from .segthor import SegTHORDataset
from .msd_brain_tumor import MSDBrainTumorDataset
from .msd_spleen import MSDSpleenDataset

__all__ = [
    "ACDCDataset",
    "AMOSDataset",
    "MSDPancreasDataset",
    "SegTHORDataset",
    "MSDBrainTumorDataset",
    "MSDSpleenDataset"
]
