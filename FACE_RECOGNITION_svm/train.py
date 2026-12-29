import sys
import os
import numpy as np
from FACE_RECOGNITION_svm.paths import FEATURE_PATH
from SVM.svm_from_scratch_hardmargin_no_gradient import SVM_hard_margin


def progress_bar(task, done=False):
    bar = ("\u2588" if done else "\u2591") * 30
    line = f"{task:<20} {bar} {100 if done else 0:3d}%"
    if sys.stdout.isatty():
        print("\r" + line, end="\n" if done else "", flush=True)
    elif done:
        print(line, flush=True)


MODEL_PATH = os.path.join("trained_model", "model_config.npz")


def main():
    if not os.path.exists(FEATURE_PATH):
        print("Register two people before scanning.")
        return False

    progress_bar("Loading dataset")
    with np.load(FEATURE_PATH) as data:
        x_train = data["features"]
        names, indices = np.unique(data["labels"], return_inverse=True)

    progress_bar("Loading dataset", done=True)
    if len(names) < 2:
        print("Samples saved. Register a second person under a different name to train.")
        return False
    if len(names) > 2:
        print("This binary SVM requires exactly two distinct names.")
        return False

    y_train = 2 * indices - 1
    model = SVM_hard_margin()
    progress_bar("Training binary SVM")
    model.fit(x_train, y_train)
    progress_bar("Training binary SVM", done=True)

    progress_bar("Saving model")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    np.savez_compressed(MODEL_PATH, weights=model.w, bias=model.b, labels=names)
    progress_bar("Saving model", done=True)
    return True


if __name__ == "__main__":
    main()
