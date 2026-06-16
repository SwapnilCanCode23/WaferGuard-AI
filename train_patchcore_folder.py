from anomalib.data import Folder
from anomalib.models import Patchcore
from anomalib.engine import Engine

datamodule = Folder(
    name="capsule",
    root="./datasets/mvtec/capsule",
    normal_dir="train/good",
    abnormal_dir=[
        "test/crack",
        "test/faulty_imprint",
        "test/poke",
        "test/scratch",
        "test/squeeze",
    ],
    normal_test_dir="test/good",
    mask_dir="ground_truth",
    train_batch_size=32,
    eval_batch_size=32,
    val_split_mode="from_test",
    val_split_ratio=0.2,
)

model = Patchcore()

engine = Engine()

engine.fit(
    model=model,
    datamodule=datamodule,
)

results = engine.test(
    model=model,
    datamodule=datamodule,
)

print(results)
