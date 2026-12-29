
import os
import numpy as np
from  SVM.svm_from_scratch_hardmargin_no_gradient import SVM_hard_margin

def main():
    filePath = os.path.join(
        "datasets",
        "extracted_hog_features.npz"
    )
    if not os.path.exists(filePath):
        raise FileExistsError("HOG features not found")
    data = np.load(filePath)
    x_train = data["features"]
    y_train = data["labels"]

    model = SVM_hard_margin()
    model.fit(x_train,y_train)
    model_dir = "trained_model"
    model_dir = "trained_model"
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(
        model_dir,
        "model_config.npz"
    )
    np.savez_compressed(model_path,weights=model.w.tolist(),bias=float(model.b),labels=np.unique(y_train))


    print("model parameters SAVED!")
    return True


if __name__=="__main__":
    main()

