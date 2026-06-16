from anomalib.data import MVTecAD

dm = MVTecAD(
    root="./datasets/mvtec",
    category="capsule",
)

print("Root:", dm.root)
print("Category:", dm.category)

dm.prepare_data()
dm.setup()

print("Train:", len(dm.train_data))
print("Val:", len(dm.val_data))
print("Test:", len(dm.test_data))
