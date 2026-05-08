from .local_fcnn import LocalFCNN, Conv2DLayer
from .correction_models import EffectiveViscosityModel, ResidualForceModel, CombinedCorrectionModel
from .data_driven_disc import (BurgersHighRes, DataDrivenDiscretization1D,
                                KuramotoSivashinskyHighRes, generate_burgers_dataset)
from .dnn_mg import GRUCell, DNNMGCorrectionNet, DNNMGSolver, restrict_2d, prolongate_2d
__all__ = [
    "LocalFCNN", "Conv2DLayer",
    "EffectiveViscosityModel", "ResidualForceModel", "CombinedCorrectionModel",
    "BurgersHighRes", "DataDrivenDiscretization1D",
    "KuramotoSivashinskyHighRes", "generate_burgers_dataset",
    "GRUCell", "DNNMGCorrectionNet", "DNNMGSolver", "restrict_2d", "prolongate_2d",
]
