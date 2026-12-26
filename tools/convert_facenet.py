# One-time conversion: FaceNet (InceptionResnetV1, VGGFace2) -> Core ML
#
# Usage:
#   tools/.venv/bin/python tools/convert_facenet.py
#
# Output: FaceRecogMLX/FaceNet512.mlpackage
#   input  "image"     : 160x160 RGB image (pixel values standardized as (x-127.5)/128)
#   output "embedding" : 512-d float vector (L2-normalized by the model)

import pathlib
import torch
import coremltools as ct
from facenet_pytorch import InceptionResnetV1

OUT = pathlib.Path(__file__).resolve().parent.parent / "FaceRecogMLX" / "FaceNet512.mlpackage"

model = InceptionResnetV1(pretrained="vggface2").eval()
example = torch.rand(1, 3, 160, 160)
traced = torch.jit.trace(model, example)

mlmodel = ct.convert(
    traced,
    inputs=[
        ct.ImageType(
            name="image",
            shape=(1, 3, 160, 160),
            scale=1 / 128.0,
            bias=[-127.5 / 128.0] * 3,  # fixed_image_standardization: (x - 127.5) / 128
        )
    ],
    outputs=[ct.TensorType(name="embedding")],
    minimum_deployment_target=ct.target.macOS13,
)
mlmodel.short_description = "FaceNet (InceptionResnetV1, VGGFace2) 512-d face embedding"
mlmodel.save(str(OUT))
print(f"Saved {OUT}")
