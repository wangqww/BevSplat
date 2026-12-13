from dataclasses import dataclass
from typing import Literal

from jaxtyping import Float
from torch import Tensor

from models.public_pretrained import load_hub_model

from .backbone import Backbone
from .backbone_resnet import BackboneResnet


@dataclass
class BackboneDinoCfg:
    name: Literal["dino"]
    model: Literal["dino_vits16", "dino_vits8", "dino_vitb16", "dino_vitb8"]
    d_out: int


class BackboneDino(Backbone[BackboneDinoCfg]):
    def __init__(self, d_in: int = 3) -> None:
        super().__init__()
        assert d_in == 3
        self.dino = load_hub_model(
            "facebookresearch/dino:main",
            "dino_vitb8",
            trust_repo=True,
            env_var="BEVSPLAT_DINO_REPO",
        )
        self.resnet_backbone = BackboneResnet(
            d_in,
        )

    def forward(
        self,
        img,
    ) -> Float[Tensor, "batch view d_out height width"]:
        # Compute features from the DINO-pretrained resnet50.
        resnet_features = self.resnet_backbone(img)
        return resnet_features

    @property
    def patch_size(self) -> int:
        return int(8)

    @property
    def d_out(self) -> int:
        return 512
