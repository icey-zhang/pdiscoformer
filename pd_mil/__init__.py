"""PD-MIL: Part-Discovery Multiple Instance Learning for computational pathology.

Adapts the part-discovery mechanism of PDiscoFormer (spatial part attention over a
ViT patch grid) to Multiple Instance Learning over bags of pre-extracted WSI patch
features. Supports multi-class, multi-label and binary (tumour present/absent) tasks.
"""

from pd_mil.models.pd_mil import PDMIL, build_pd_mil

__all__ = ["PDMIL", "build_pd_mil"]
