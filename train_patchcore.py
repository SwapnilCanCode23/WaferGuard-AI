from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine

# Dataset
datamodule = MVTecAD(
    root="./datasets/mvtec",
    category="capsule",
    train_batch_size=32,
    eval_batch_size=32,
    val_split_mode="none",
)

# Model
model = Patchcore()

# Engine
engine = Engine()

# Train
engine.fit(
    model=model,
    datamodule=datamodule,
)

# Test
results = engine.test(
    model=model,
    datamodule=datamodule,
)

print(results)
